"""analyze_probs.py — 用 dico_train.py 存下的機率做後處理分析（不需重新訓練）

做三件事：
  1. Seed 集成：多個 run 的機率取平均，與各單一 run 比較
  2. NEGATIVE_OTHER 偏移：log p(NEG) 減去 b，掃 b 看 WF1 / SoftCons / HardCons 的取捨
     ※ 在 dev 上挑 b 再報 dev 分數會偏樂觀，所以另外用「依 pair_id 切兩半，
       一半挑 b、另一半評估」重複多次，估計真實增益
  3. 依語言組合拆分數（Track 4 的 en↔es、en↔eu、es↔eu；Track 1 只有 en↔en）

全部指標都直接呼叫官方 evaluation_functions 計算。

用法（Colab）：
  python analyze_probs.py --runs RUN1 RUN2 RUN3 --track 1 --mode sym --epoch best \
      --data_dir data/final_data --repo_dir SemEval-2027-Task-2-DiCo-NLI --out analysis/t1_l03
輸出：summary.json、sweep.csv、by_lang.csv、cv.csv、dev_pred_ens.csv
      （若每個 run 都有 test_probs_best.npz，另輸出 test_predictions_ens.csv）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
NEG = 3


def load_run(run: Path, epoch: str, mode: str, split: str = "dev"):
    if split == "test":
        f = run / "test_probs_best.npz"
        if not f.exists():
            return None
    else:
        ep = json.load(open(run / "metrics.json"))["best"]["best_epoch"] if epoch == "best" else int(epoch)
        f = run / f"dev_probs_ep{ep}.npz"
        if not f.exists():
            sys.exit(f"找不到 {f}：這個 run 是舊版程式跑的，沒有存機率，需用新版 dico_train.py 重跑")
    z = np.load(f, allow_pickle=False)
    return pd.DataFrame(z[mode], index=[str(i) for i in z["ids"]])


def apply_bias(P: np.ndarray, b: float) -> np.ndarray:
    lp = np.log(np.clip(P, 1e-12, 1.0))
    lp[:, NEG] -= b
    return lp.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--track", type=int, required=True)
    ap.add_argument("--mode", default="sym", choices=["sym", "plain"])
    ap.add_argument("--epoch", default="best", help="best 或 epoch 編號")
    ap.add_argument("--data_dir", default="data/final_data")
    ap.add_argument("--repo_dir", default="SemEval-2027-Task-2-DiCo-NLI")
    ap.add_argument("--select", default="wf1", choices=["wf1", "hard", "mean"],
                    help="挑 b 的指標：wf1、hard（HardCons）、mean（WF1 與 HardCons 平均）")
    ap.add_argument("--bmin", type=float, default=-1.0)
    ap.add_argument("--bmax", type=float, default=3.0)
    ap.add_argument("--bstep", type=float, default=0.25)
    ap.add_argument("--cv_repeats", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.repo_dir).resolve()))
    from evaluation_functions.io import read_reference_file
    from evaluation_functions.metrics import compute_evaluation
    from evaluation_functions.validation import validate_reference_records

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dd = Path(a.data_dir) / "dev"
    ref_path = dd / f"dico_nli_dev_track{a.track}_reference.csv"
    gold = validate_reference_records(read_reference_file(ref_path))
    ref = pd.read_csv(ref_path).set_index("instance_id")
    ids = list(ref.index)
    lang_grp = ref.apply(lambda r: "↔".join(sorted([r.text1_lang, r.text2_lang])), axis=1)

    def score(pred_idx, subset=None):
        sel = ids if subset is None else subset
        g = {i: gold[i] for i in sel}
        p = {i: LABELS[pred_idx[pos[i]]] for i in sel}
        r = compute_evaluation(g, p)
        return {"wf1": round(r.weighted_f1, 4), "soft": round(r.soft_cons, 4), "hard": round(r.hard_cons, 4)}

    def false_neg(pred_idx):
        y = ref["label"].values
        return int(((pred_idx == NEG) & (y != "NEGATIVE_OTHER")).sum())

    # ---------- 1. 單一 run 與集成
    runs = [Path(r) for r in a.runs]
    probs = [load_run(r, a.epoch, a.mode).loc[ids] for r in runs]
    pos = {i: k for k, i in enumerate(ids)}
    rows = []
    for r, P in zip(runs, probs):
        pr = P.values.argmax(1)
        rows.append({"system": r.name, **score(pr), "false_NEG": false_neg(pr)})
    P_ens = np.mean([P.values for P in probs], axis=0)
    pr0 = P_ens.argmax(1)
    rows.append({"system": f"ensemble({len(runs)})", **score(pr0), "false_NEG": false_neg(pr0)})
    print("\n== 單一 run vs 集成（b=0）"); print(pd.DataFrame(rows).to_string(index=False))

    # ---------- 2. NEG 偏移掃描（在全部 dev 上，偏樂觀，僅供看趨勢）
    def obj(s):
        return {"wf1": s["wf1"], "hard": s["hard"], "mean": (s["wf1"] + s["hard"]) / 2}[a.select]
    grid = np.round(np.arange(a.bmin, a.bmax + 1e-9, a.bstep), 4)
    sweep = []
    for b in grid:
        pr = apply_bias(P_ens, b)
        sweep.append({"b": b, **score(pr), "false_NEG": false_neg(pr), "n_NEG_pred": int((pr == NEG).sum())})
    sw = pd.DataFrame(sweep); sw.to_csv(out / "sweep.csv", index=False)
    b_best = float(sw.loc[sw.apply(obj, axis=1).idxmax(), "b"])
    print(f"\n== NEG 偏移掃描（集成，依 {a.select} 挑）"); print(sw.to_string(index=False))
    print(f"→ dev 上最佳 b = {b_best}")

    # ---------- 3. 誠實估計：依 pair_id 切半，一半挑 b、另一半評估
    pairs = ref["pair_id"].unique()
    rng = np.random.default_rng(0)
    cv = []
    for rep in range(a.cv_repeats):
        perm = rng.permutation(pairs); half = set(perm[: len(perm) // 2])
        A = [i for i in ids if ref.at[i, "pair_id"] in half]
        B = [i for i in ids if ref.at[i, "pair_id"] not in half]
        for tune, test in ((A, B), (B, A)):
            bt = max(grid, key=lambda b: obj(score(apply_bias(P_ens, b), tune)))
            s0, s1 = score(pr0, test), score(apply_bias(P_ens, bt), test)
            cv.append({"rep": rep, "b": bt, **{f"d_{k}": round(s1[k] - s0[k], 4) for k in s0}})
    cvd = pd.DataFrame(cv); cvd.to_csv(out / "cv.csv", index=False)
    cv_sum = {c: f"{cvd[c].mean():+.4f} ± {cvd[c].std():.4f}" for c in ["d_wf1", "d_soft", "d_hard"]}
    print(f"\n== 交叉驗證增益（{len(cvd)} 次，held-out 半邊，相對 b=0）"); print(cv_sum)
    print(f"   挑到的 b：中位數 {cvd.b.median()}，範圍 {cvd.b.min()}～{cvd.b.max()}")

    # ---------- 4. 依語言組合拆分
    pr_b = apply_bias(P_ens, b_best)
    by = []
    for g in sorted(lang_grp.unique()):
        sub = [i for i in ids if lang_grp[i] == g]
        by.append({"lang": g, "n": len(sub), **score(pr0, sub),
                   **{f"{k}@b": v for k, v in score(pr_b, sub).items()}})
    byd = pd.DataFrame(by); byd.to_csv(out / "by_lang.csv", index=False)
    print("\n== 依語言組合（集成；@b = 套用最佳偏移）"); print(byd.to_string(index=False))

    # ---------- 輸出
    with open(out / "dev_pred_ens.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["instance_id", "label"])
        w.writerows([[i, LABELS[pr_b[pos[i]]]] for i in ids])
    tests = [load_run(r, a.epoch, a.mode, "test") for r in runs]
    if all(t is not None for t in tests):
        tid = list(tests[0].index)
        PT = np.mean([t.loc[tid].values for t in tests], axis=0)
        with open(out / "test_predictions_ens.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["instance_id", "label"])
            w.writerows([[i, LABELS[k]] for i, k in zip(tid, apply_bias(PT, b_best))])
        print(f"\n已輸出 test_predictions_ens.csv（集成 {len(runs)} 個 run，b={b_best}）")
    json.dump({"runs": [r.name for r in runs], "mode": a.mode, "epoch": a.epoch, "select": a.select,
               "single_vs_ensemble": rows, "b_best_dev": b_best,
               "dev_at_b_best": sw[sw.b == b_best].iloc[0].to_dict(), "cv_gain": cv_sum},
              open(out / "summary.json", "w"), indent=2, ensure_ascii=False, default=float)
    print(f"\n結果已存到 {out}/")


if __name__ == "__main__":
    main()
