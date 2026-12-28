"""Compare two or more systems' dev predictions on one DiCo-NLI track.

Author: 彭逸廷 B1328015 (Group 14)

Each prediction file is an official-format CSV (instance_id,label) covering every dev instance.
Example (TF-IDF + LR vs the group's DeBERTa model):

  python src/compare_models.py --official_repo REPO --track 1 \
      --pred "TF-IDF+LR=results/track1/dev_predictions.csv" \
      --pred "DeBERTa-v3=path/to/deberta_track1_dev.csv"

Writes a Markdown report and a merged per-instance CSV:
  1. official scores (weighted F1 / SoftCons / HardCons), plus language pairs on Track 4
  2. per-label F1 and recall
  3. direction errors (FWD predicted as BWD and vice versa)
  4. accuracy by word-overlap band (whitespace tokens, as defined on the group's CP2 EDA slide)
  5. head-to-head vs the first system: who is right where, with an exact McNemar test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import LABELS, SHORT  # noqa: E402

BANDS = [(0.0, 1 / 3, "低 (<1/3)"), (1 / 3, 2 / 3, "中 (1/3–2/3)"), (2 / 3, 1.0001, "高 (≥2/3)")]


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official_repo", type=Path, required=True)
    ap.add_argument("--track", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--pred", action="append", required=True, metavar="NAME=CSV",
                    help="system name and its dev prediction file; give at least two")
    ap.add_argument("--out", type=Path, default=None, help="report path (default results/comparison_trackN.md)")
    args = ap.parse_args()
    systems = [tuple(p.split("=", 1)) for p in args.pred]
    if len(systems) < 2:
        ap.error("give at least two --pred NAME=CSV")
    out = args.out or Path(__file__).resolve().parent.parent / "results" / f"comparison_track{args.track}.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    common.add_scorer_to_path(args.official_repo.resolve())
    import scoring  # noqa: E402

    ref_path = common.data_path(args.official_repo.resolve(), "dev", args.track, "reference")
    gold = scoring.load_gold(ref_path)
    ref = common.read_pairs(ref_path).set_index("instance_id")
    preds = {name: scoring.load_predictions(Path(path), gold) for name, path in systems}
    ids = list(ref.index)

    merged = pd.DataFrame({"instance_id": ids, "text1": ref.text1.values, "text2": ref.text2.values,
                           "gold": ref.label.values})
    merged["word_overlap"] = [round(common.word_overlap(a, b), 4) for a, b in zip(merged.text1, merged.text2)]
    for name, p in preds.items():
        merged[f"pred[{name}]"] = [p[i] for i in ids]
        merged[f"correct[{name}]"] = (merged[f"pred[{name}]"] == merged.gold).astype(int)

    report = [f"# Track {args.track} 模型比較（dev，{len(ids)} 筆）", ""]

    # 1. official scores
    rows = []
    for name, p in preds.items():
        r = scoring.evaluate(gold, p)
        rows.append({"系統": name, "WF1": r["weighted_f1"], "SoftCons": r["soft_cons"], "HardCons": r["hard_cons"],
                     "Macro-F1": r["classification"]["macro_f1"], "Accuracy": r["classification"]["accuracy"]})
    report += ["## 1. 官方分數", "", md_table(pd.DataFrame(rows)), ""]
    if args.track == 4:
        rows = []
        for name, p in preds.items():
            for g, r in scoring.evaluate_by_language_pair(gold, p).items():
                rows.append({"系統": name, "語言組合": g, "WF1": r["weighted_f1"], "SoftCons": r["soft_cons"],
                             "HardCons": r["hard_cons"]})
        report += ["### Track 4 依語言組合", "", md_table(pd.DataFrame(rows)), ""]

    # 2. per-label
    rows = []
    for name, p in preds.items():
        per = scoring.evaluate(gold, p)["classification"]["per_label"]
        for lab in LABELS:
            rows.append({"系統": name, "標籤": SHORT[lab], "F1": per[lab]["f1"], "Recall": per[lab]["recall"],
                         "Precision": per[lab]["precision"], "Support": per[lab]["support"]})
    report += ["## 2. 各標籤表現", "", md_table(pd.DataFrame(rows)), ""]

    # 3. direction errors
    rows = []
    for name in preds:
        col = merged[f"pred[{name}]"]
        f2b = int(((merged.gold == "FORWARD_ENTAILMENT") & (col == "BACKWARD_ENTAILMENT")).sum())
        b2f = int(((merged.gold == "BACKWARD_ENTAILMENT") & (col == "FORWARD_ENTAILMENT")).sum())
        n_dir = int(merged.gold.isin(["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"]).sum())
        rows.append({"系統": name, "FWD→BWD": f2b, "BWD→FWD": b2f, "方向錯誤率": (f2b + b2f) / n_dir})
    report += ["## 3. 方向判斷錯誤", "", "在真實標籤為 FWD 或 BWD 的樣本中，被判成相反方向的筆數。", "",
               md_table(pd.DataFrame(rows)), ""]

    # 4. word-overlap bands
    rows = []
    for lo, hi, label in BANDS:
        band = merged[(merged.word_overlap >= lo) & (merged.word_overlap < hi)]
        row = {"共同詞比例": label, "筆數": len(band)}
        for name in preds:
            row[f"{name} 錯誤率"] = 1 - band[f"correct[{name}]"].mean() if len(band) else float("nan")
        rows.append(row)
    report += ["## 4. 依共同詞比例分組的錯誤率", "", "共同詞比例 = 兩段共有的相異詞數 ÷ 合併後的相異詞數（轉小寫、依空白切詞）。", "",
               md_table(pd.DataFrame(rows)), ""]

    # 5. head-to-head vs the first system
    base = systems[0][0]
    rows = []
    for name in list(preds)[1:]:
        a, b = merged[f"correct[{base}]"], merged[f"correct[{name}]"]
        only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        rows.append({"比較": f"{base} vs {name}", "兩者皆對": int(((a == 1) & (b == 1)).sum()),
                     f"只有 {base} 對": only_a, f"只有 {name} 對": only_b,
                     "兩者皆錯": int(((a == 0) & (b == 0)).sum()), "McNemar p": p})
    report += [f"## 5. 逐筆對照（以 {base} 為基準）", "", "McNemar 檢定只看兩系統答案不同的樣本；p < 0.05 代表差異不太可能是偶然。", "",
               md_table(pd.DataFrame(rows)), ""]

    out.write_text("\n".join(report), encoding="utf-8")
    csv_path = out.with_suffix(".csv")
    merged.to_csv(csv_path, index=False)
    print("\n".join(report))
    print(f"\nreport -> {out}\nper-instance -> {csv_path}")


if __name__ == "__main__":
    main()
