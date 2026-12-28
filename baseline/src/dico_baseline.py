"""TF-IDF + Logistic Regression baseline for SemEval-2027 Task 2 (DiCo-NLI).

Author: 彭逸廷 B1328015 (Group 14)

Pipeline
  1. Encode text1 and text2 separately with a shared TF-IDF vectorizer
     (word 1-2 grams + char_wb 2-5 grams, sublinear tf).
  2. Directional pair features: [v1, v2, v1 - v2, v1 * v2].
     (Concatenating both texts into one bag of words loses direction: FWD and BWD look the same.)
  3. Multinomial Logistic Regression. C is fixed per track (chosen earlier by 5-fold GroupKFold on
     the train split, grouped by pair_id); use --tune to redo the search.
  4. Bidirectional (sym) inference: p = 1/2 [ p(A,B) + Rev(p(B,A)) ], Rev swaps FWD and BWD.
  5. Score with the official evaluation_functions (weighted F1, SoftCons, HardCons).

Usage
  python src/dico_baseline.py --official_repo ../SemEval-2027-Task-2-DiCo-NLI
  python src/dico_baseline.py --official_repo REPO --tracks 1 --ablation
  python src/dico_baseline.py --official_repo REPO --tracks 1 --predict 1=path/to/test_track1.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allow running from any working directory

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import common
from common import LABELS, REV_IDX, SHORT

# C per track for the main setting, selected by 5-fold GroupKFold on train (see --tune).
# Tracks 1-3 were searched over C_GRID; Track 4 over 0.5-16 (best C=4 was inside that range).
DEFAULT_C = {1: 4.0, 2: 64.0, 3: 16.0, 4: 4.0}
# C for the Track 1 ablation settings, selected the same way.
ABLATION = [  # (name, representation, analyzers, C)
    ("concat_word+char", "concat", ("word", "char"), 8.0),
    ("pair_word+char", "pair", ("word", "char"), 16.0),
    ("pair_int_word", "pair_int", ("word",), 16.0),
    ("pair_int_char", "pair_int", ("char",), 4.0),
    ("pair_int_word+char", "pair_int", ("word", "char"), 4.0),
]
C_GRID = [0.5, 1, 2, 4, 8, 16, 32, 64]
MAIN_REP, MAIN_ANALYZERS = "pair_int", ("word", "char")


# ----------------------------------------------------------------------------- features / model
class PairFeaturizer:
    """rep: 'concat' = one bag of words over 'text1 text2' (direction-blind);
            'pair' = [v1, v2]; 'pair_int' = [v1, v2, v1 - v2, v1 * v2]."""

    def __init__(self, rep: str = MAIN_REP, analyzers=MAIN_ANALYZERS):
        self.rep = rep
        self.vecs = []
        if "word" in analyzers:
            self.vecs.append(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                                             token_pattern=r"(?u)\b\w+\b", sublinear_tf=True))
        if "char" in analyzers:
            self.vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
                                             sublinear_tf=True, min_df=2))

    def _vec(self, texts):
        return sp.hstack([v.transform(texts) for v in self.vecs]).tocsr()

    def fit(self, df: pd.DataFrame):
        corpus = list(df.text1 + " " + df.text2) if self.rep == "concat" else list(df.text1) + list(df.text2)
        for v in self.vecs:
            v.fit(corpus)
        return self

    def transform(self, df: pd.DataFrame):
        if self.rep == "concat":
            return self._vec(list(df.text1 + " " + df.text2))
        a, b = self._vec(list(df.text1)), self._vec(list(df.text2))
        if self.rep == "pair":
            return sp.hstack([a, b]).tocsr()
        return sp.hstack([a, b, a - b, a.multiply(b)]).tocsr()


def swap(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text1"], out["text2"] = df["text2"].values, df["text1"].values
    return out


def fit(train: pd.DataFrame, C: float, rep=MAIN_REP, analyzers=MAIN_ANALYZERS):
    fz = PairFeaturizer(rep, analyzers).fit(train)
    y = train["label"].map(common.LABEL2ID).values
    clf = LogisticRegression(C=C, max_iter=5000, solver="lbfgs")
    clf.fit(fz.transform(train), y)
    assert list(clf.classes_) == [0, 1, 2, 3], "all four labels must appear in training data"
    return fz, clf


def predict_proba(model, df: pd.DataFrame, sym: bool) -> np.ndarray:
    fz, clf = model
    p = clf.predict_proba(fz.transform(df))
    if sym:
        p_rev = clf.predict_proba(fz.transform(swap(df)))
        p = 0.5 * (p + p_rev[:, REV_IDX])
    return p


def tune_C(train: pd.DataFrame, rep=MAIN_REP, analyzers=MAIN_ANALYZERS) -> tuple[float, dict]:
    """5-fold GroupKFold on train, grouped by pair_id so both directions of a pair stay in one fold."""
    y = train["label"].map(common.LABEL2ID).values
    folds = list(GroupKFold(n_splits=5).split(train, y, groups=train["pair_id"]))
    scores = {}
    for C in C_GRID:
        pred = np.zeros(len(train), dtype=int)
        for tr_idx, va_idx in folds:
            model = fit(train.iloc[tr_idx], C, rep, analyzers)
            pred[va_idx] = predict_proba(model, train.iloc[va_idx], sym=False).argmax(1)
        scores[C] = f1_score(y, pred, average="weighted")
        print(f"    C={C:<5} cv weighted F1={scores[C]:.4f}", flush=True)
    best = max(scores, key=scores.get)
    return best, scores


# ----------------------------------------------------------------------------- outputs
def write_submission(ids, probs, path: Path) -> None:
    pd.DataFrame({"instance_id": ids, "label": [LABELS[i] for i in probs.argmax(1)]}).to_csv(path, index=False)


def write_details(dev: pd.DataFrame, probs: np.ndarray, path: Path) -> None:
    """Per-instance file for error analysis (e.g. the group's word-overlap EDA)."""
    pred = probs.argmax(1)
    d = pd.DataFrame({
        "instance_id": dev.instance_id, "pair_id": dev.pair_id,
        "text1_lang": dev.get("text1_lang", ""), "text2_lang": dev.get("text2_lang", ""),
        "text1": dev.text1, "text2": dev.text2,
        "gold": dev.label, "gold_id": dev.label.map(common.LABEL2ID),
        "pred": [LABELS[i] for i in pred], "pred_id": pred,
    })
    d["correct"] = (d.gold_id == d.pred_id).astype(int)
    for j, lab in enumerate(LABELS):
        d[f"p_{SHORT[lab]}"] = probs[:, j].round(4)
    d["word_overlap"] = [round(common.word_overlap(a, b), 4) for a, b in zip(dev.text1, dev.text2)]
    d.to_csv(path, index=False)


# ----------------------------------------------------------------------------- main
def run_track(track: int, args, scoring) -> dict:
    t0 = time.time()
    repo, out = args.official_repo, args.out_dir / f"track{track}"
    out.mkdir(parents=True, exist_ok=True)
    train = common.read_pairs(common.data_path(repo, "train", track, "participant_labeled"))
    dev = common.read_pairs(common.data_path(repo, "dev", track, "participant_labeled"))
    ref = common.data_path(repo, "dev", track, "reference")
    gold = scoring.load_gold(ref)
    print(f"\n=== Track {track}: train {len(train)}, dev {len(dev)}", flush=True)

    if args.tune:
        C, cv = tune_C(train)
        print(f"  tuned C = {C}", flush=True)
    else:
        C, cv = DEFAULT_C[track], None
    model = fit(train, C)

    result = {"track": track, "C": C, "cv_weighted_f1": cv, "features": "pair_int word(1-2)+char_wb(2-5)"}
    for mode, sym in (("plain", False), ("sym", True)):
        probs = predict_proba(model, dev, sym)
        name = "dev_predictions.csv" if sym else "dev_predictions_plain.csv"
        write_submission(dev.instance_id, probs, out / name)
        predicted = scoring.load_predictions(out / name, gold)  # re-read through the official validator
        report = scoring.evaluate(gold, predicted)
        result[mode] = report
        if sym:
            write_details(dev, probs, out / "dev_details.csv")
            scoring.write_official_outputs(ref, out / name, out / "official_scorer")
            if track == 4:
                result["sym_by_language_pair"] = scoring.evaluate_by_language_pair(gold, predicted)
        print(f"  {mode:5s} {scoring.headline(report)}", flush=True)

    if track in args.predict:
        # Final test predictions: refit on train + dev with the same C.
        test = common.read_pairs(args.predict[track])
        final = fit(pd.concat([train, dev], ignore_index=True), C)
        dst = out / "test_predictions.csv"
        write_submission(test.instance_id, predict_proba(final, test, sym=True), dst)
        print(f"  test predictions ({len(test)}) -> {dst}", flush=True)

    result["seconds"] = round(time.time() - t0, 1)
    (out / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def run_ablation(args, scoring) -> list[dict]:
    """Track 1 feature ablation (all with sym inference reported alongside plain)."""
    repo = args.official_repo
    train = common.read_pairs(common.data_path(repo, "train", 1, "participant_labeled"))
    dev = common.read_pairs(common.data_path(repo, "dev", 1, "participant_labeled"))
    gold = scoring.load_gold(common.data_path(repo, "dev", 1, "reference"))
    rows = []
    print("\n=== Track 1 ablation", flush=True)
    for name, rep, analyzers, C in ABLATION:
        if args.tune:
            C, _ = tune_C(train, rep, analyzers)
        model = fit(train, C, rep, analyzers)
        row = {"setting": name, "C": C}
        for mode, sym in (("plain", False), ("sym", True)):
            probs = predict_proba(model, dev, sym)
            pred = {i: LABELS[k] for i, k in zip(dev.instance_id, probs.argmax(1))}
            for k, v in scoring.headline(scoring.evaluate(gold, pred)).items():
                row[f"{mode}_{k}"] = v
        print(f"  {row}", flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out_dir / "ablation_track1.csv", index=False)
    return rows


def write_settings(results: list[dict], args, out_dir: Path) -> None:
    """Experiment settings per track, one row each (the baseline's counterpart of a training config)."""
    import platform
    import sklearn
    rows = []
    for r in results:
        rows.append({
            "track": r["track"], "model": "TF-IDF + LogisticRegression",
            "representation": "text1/text2 encoded separately; features [v1, v2, v1-v2, v1*v2]",
            "word_ngrams": "1-2 (lowercase, sublinear tf)", "char_wb_ngrams": "2-5 (lowercase, sublinear tf, min_df=2)",
            "C": r["C"],
            "C_selection": "5-fold GroupKFold on train by pair_id, weighted F1"
                           + ("" if args.tune else " (fixed value from that search)"),
            "C_grid": "0.5-16" if r["track"] == 4 and not args.tune else "0.5-64",
            "solver": "lbfgs", "max_iter": 5000, "train_data": "official train split only",
            "inference": "sym: 1/2 [p(A,B) + Rev p(B,A)]",
            "dev_rows": len(pd.read_csv(out_dir / f"track{r['track']}" / "dev_predictions.csv")),
            "dev_selection": "none (dev not used for any choice)",
            "random_seed": "n/a (deterministic)",
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        })
    pd.DataFrame(rows).to_csv(out_dir / "baseline_settings.csv", index=False)


def write_summary(results: list[dict], out_dir: Path) -> None:
    rows = []
    for r in results:
        for mode in ("plain", "sym"):
            rows.append({"track": r["track"], "inference": mode, "C": r["C"],
                         "weighted_f1": round(r[mode]["weighted_f1"], 6),
                         "soft_cons": round(r[mode]["soft_cons"], 6),
                         "hard_cons": round(r[mode]["hard_cons"], 6)})
        for g, rep in r.get("sym_by_language_pair", {}).items():
            rows.append({"track": f"4 ({g})", "inference": "sym", "C": r["C"],
                         "weighted_f1": round(rep["weighted_f1"], 6),
                         "soft_cons": round(rep["soft_cons"], 6),
                         "hard_cons": round(rep["hard_cons"], 6)})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary.csv", index=False)
    print("\n" + df.to_string(index=False))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official_repo", type=Path, required=True,
                    help="path to a clone of github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI")
    ap.add_argument("--tracks", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    ap.add_argument("--tune", action="store_true", help="re-select C by 5-fold GroupKFold (slow on Track 4)")
    ap.add_argument("--ablation", action="store_true", help="also run the Track 1 feature ablation")
    ap.add_argument("--predict", nargs="*", default=[], metavar="TRACK=CSV",
                    help="unlabeled CSV(s) with instance_id,text1,text2 to predict, e.g. 1=test_track1.csv")
    args = ap.parse_args()
    args.official_repo = args.official_repo.resolve()
    args.predict = {int(k): Path(v) for k, v in (item.split("=", 1) for item in args.predict)}
    for t in args.predict:
        if t not in args.tracks:
            ap.error(f"--predict for track {t}, but track {t} is not in --tracks")
    return args


def main():
    args = parse_args()
    common.add_scorer_to_path(args.official_repo)
    import scoring  # noqa: E402  (needs the official package on sys.path)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [run_track(t, args, scoring) for t in args.tracks]
    write_summary(results, args.out_dir)
    write_settings(results, args, args.out_dir)
    if args.ablation:
        run_ablation(args, scoring)


if __name__ == "__main__":
    main()
