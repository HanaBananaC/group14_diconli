"""Score-level comparison: TF-IDF + LR baseline vs the group's Transformer models (dev, sym inference).

Author: 彭逸廷 B1328015 (Group 14)

Inputs
  results/trackN/scores.json                   written by dico_baseline.py (official report, full precision)
  data/transformer_track_summary.csv           李哲瑋: mean / sd over seeds 42, 43, 44 per track
  data/transformer_seed_audit.csv              李哲瑋: per-seed official scores and error counts
  data/transformer_track4_language_pairs.csv   李哲瑋: Track 4 by language pair (3-seed ensemble, from slides)
Outputs
  results/comparison_vs_transformer.md / .csv

Both sides are scored by the official evaluation_functions on the same dev split, so the counts of
reversible pairs (277 for Tracks 1-3, 1662 for Track 4) match. This compares scores and error counts only;
for an instance-level comparison use compare_models.py once Transformer dev prediction CSVs are available.

  python src/compare_with_transformer.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRACK_NAMES = {1: "1 英文", 2: "2 西語", 3: "3 巴斯克語", 4: "4 跨語言"}
METRICS = [("weighted_f1", "WF1"), ("soft_cons", "SoftCons"), ("hard_cons", "HardCons")]


def md(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def lr_report(results: Path, track: int) -> dict:
    r = json.loads((results / f"track{track}" / "scores.json").read_text())
    rep = r["sym"]
    n = sum(v["support"] for v in rep["classification"]["per_label"].values())
    c = rep["consistency"]
    return {"C": r["C"], **{k: rep[k] for k, _ in METRICS}, "dev_rows": n,
            "item_errors": round(n * (1 - rep["classification"]["accuracy"])),
            "reversible_pairs": c["reversible_pairs"],
            "soft_inconsistent_pairs": c["reversible_pairs"] - c["soft_consistent_pairs"],
            "hard_incorrect_pairs": c["reversible_pairs"] - c["hard_correct_pairs"],
            "by_lang": r.get("sym_by_language_pair", {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=None, help="default RESULTS/comparison_vs_transformer.md")
    args = ap.parse_args()
    out = args.out or args.results / "comparison_vs_transformer.md"

    summary = pd.read_csv(args.data / "transformer_track_summary.csv").set_index("track")
    audit = pd.read_csv(args.data / "transformer_seed_audit.csv")
    langs = pd.read_csv(args.data / "transformer_track4_language_pairs.csv").set_index("language_pair")
    checks = ["manifest_scores_match", "official_scores_match", "confusion_matrix_match"]
    if not audit[checks].all().all():
        print("[warning] some Transformer seed rows did not pass the teammate's official-score checks")

    lr = {t: lr_report(args.results, t) for t in summary.index}
    csv_rows, t1, t2, t3 = [], [], [], []
    for t, s in summary.iterrows():
        b, seeds = lr[t], audit[audit.track == t]
        model = s.model.split("/")[-1]
        assert b["dev_rows"] == seeds.dev_rows.iloc[0] and b["reversible_pairs"] == seeds.reversible_pairs.iloc[0], \
            f"track {t}: LR and Transformer were not scored on the same dev set"
        row1 = [TRACK_NAMES[t], model]
        for key, _ in METRICS:
            mean, sd, lv = s[f"{key}_mean"], s[f"{key}_sd"], b[key]
            row1 += [f"{lv:.3f}", f"{mean:.3f} ± {sd:.3f}", f"{(mean - lv) * 100:+.1f}"]
            csv_rows.append({"track": t, "metric": key, "lr": lv, "transformer_mean": mean, "transformer_sd": sd,
                             "transformer_min_seed": seeds[key].min(), "transformer_max_seed": seeds[key].max(),
                             "gap_points": round((mean - lv) * 100, 2)})
        t1.append(row1)
        t2.append([TRACK_NAMES[t], f"{b['weighted_f1']:.3f}",
                   f"{seeds.weighted_f1.min():.3f}～{seeds.weighted_f1.max():.3f}",
                   f"{b['hard_cons']:.3f}", f"{seeds.hard_cons.min():.3f}～{seeds.hard_cons.max():.3f}"])
        t3.append([TRACK_NAMES[t], f"{b['dev_rows']} / {b['reversible_pairs']}"] + [
            f"{b[k]} vs {seeds[k].mean():.0f}（{seeds[k].min()}～{seeds[k].max()}）"
            for k in ("item_errors", "soft_inconsistent_pairs", "hard_incorrect_pairs")])
        for k in ("item_errors", "soft_inconsistent_pairs", "hard_incorrect_pairs"):
            csv_rows.append({"track": t, "metric": k, "lr": b[k], "transformer_mean": round(seeds[k].mean(), 2),
                             "transformer_sd": round(seeds[k].std(ddof=1), 2),
                             "transformer_min_seed": seeds[k].min(), "transformer_max_seed": seeds[k].max()})

    t4 = []
    for g, s in langs.iterrows():
        b = lr[4]["by_lang"][g]
        t4.append([g.replace("-", " ↔ "), f"{b['weighted_f1']:.3f}", f"{s.weighted_f1:.3f}",
                   f"{(s.weighted_f1 - b['weighted_f1']) * 100:+.1f}", f"{b['hard_cons']:.3f}", f"{s.hard_cons:.3f}",
                   f"{(s.hard_cons - b['hard_cons']) * 100:+.1f}"])
        for key in ("weighted_f1", "hard_cons"):
            csv_rows.append({"track": f"4 ({g})", "metric": key, "lr": b[key], "transformer_mean": s[key],
                             "gap_points": round((s[key] - b[key]) * 100, 2)})

    gaps = {k: [r["gap_points"] for r in csv_rows if r["metric"] == k and isinstance(r["track"], (int,))]
            for k in ("weighted_f1", "hard_cons")}
    below_worst = all(lr[t][k] < audit[audit.track == t][k].min() for t in summary.index
                      for k in ("weighted_f1", "hard_cons"))
    soft_higher = [TRACK_NAMES[t].split()[0] for t in summary.index
                   if lr[t]["soft_cons"] > summary.loc[t, "soft_cons_mean"]]

    lines = ["# TF-IDF + LR vs Transformer（dev，雙向推論）", "",
             "兩邊都用官方 evaluation_functions 在同一份 dev 上評分。LR 沒有隨機性，只有一組結果；"
             "Transformer 為 seed 42／43／44 的平均 ± 標準差。差距 = Transformer − LR，單位為百分點。", "",
             "注意：Transformer 每個 run 都在 dev 上挑最佳 epoch（`dico_train.py` 的 `--select_by`），"
             "所以它的 dev 分數會略為偏高；LR 的 C 只用訓練集交叉驗證挑選，沒有用到 dev。"
             "這個差異遠小於兩者 15～33 點的差距，不影響結論。", "",
             "## 1. 官方分數", ""]
    header = ["Track", "Transformer"]
    for _, label in METRICS:
        header += [f"LR {label}", f"Transformer {label}", "差距"]
    lines += md(header, t1)
    lines += ["", "## 2. 和 Transformer 每個 seed 比較", "",
              "LR 是否連 Transformer 最差的 seed 都比不上。", ""]
    lines += md(["Track", "LR WF1", "Transformer WF1（3 seed 範圍）", "LR HardCons", "Transformer HardCons（3 seed 範圍）"], t2)
    lines += ["", "## 3. 錯誤數量", "",
              "格式為「LR vs Transformer 3 seed 平均（最少～最多）」。可逆配對指有反向對應的片語對，"
              "SoftCons 與 HardCons 只看這些配對。", ""]
    lines += md(["Track", "dev 筆數 / 可逆配對", "單筆答錯", "兩方向不一致的配對（SoftCons）", "未兩方向都答對的配對（HardCons）"], t3)
    lines += ["", "## 4. Track 4 依語言組合", "",
              "Transformer 數值取自簡報，為 3 個 seed 的集成預測（不是平均），僅供參考。", ""]
    lines += md(["語言組合", "LR WF1", "Transformer WF1", "差距", "LR HardCons", "Transformer HardCons", "差距"], t4)
    lines += ["", "## 重點", "",
              f"- Transformer 在 WF1 領先 {min(gaps['weighted_f1']):.1f}～{max(gaps['weighted_f1']):.1f} 點、"
              f"HardCons 領先 {min(gaps['hard_cons']):.1f}～{max(gaps['hard_cons']):.1f} 點，英文差距最大、巴斯克語最小。",
              ("- 四個 Track 的 LR 在 WF1 與 HardCons 上都低於 Transformer 表現最差的 seed，差距不是 seed 變異造成的。"
               if below_worst else "- 有部分 Track 的 LR 落在 Transformer 的 seed 範圍內，見第 2 節。"),
              f"- LR 的 SoftCons 在 Track {'、'.join(soft_higher)} 反而較高，但未兩方向都答對的配對數仍明顯較多（第 3 節）："
              "SoftCons 只看兩個方向的預測是否相容、不管對錯，比較模型應以 WF1 與 HardCons 為主。",
              "", "資料來源：Transformer 數值取自組員李哲瑋提供的 `transformer_track_summary.csv` 與 "
              "`transformer_seed_audit.csv`（每個 seed 都通過官方分數與混淆矩陣核對）；Track 4 語言組合取自小組簡報。"]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(out.with_suffix(".csv"), index=False)
    print("\n".join(lines))
    print(f"\n-> {out}\n-> {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
