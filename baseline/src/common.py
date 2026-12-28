"""Shared helpers: label mapping, data loading, official scorer access.

Baseline-internal label IDs (same order as the label table on the group's CP2 preprocessing slide).
Other modules may number labels differently; across modules, join on instance_id and the text label:
    0 FORWARD_ENTAILMENT, 1 BACKWARD_ENTAILMENT, 2 EQUIVALENCE, 3 NEGATIVE_OTHER
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

LABELS = ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "EQUIVALENCE", "NEGATIVE_OTHER"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SHORT = {"FORWARD_ENTAILMENT": "FWD", "BACKWARD_ENTAILMENT": "BWD", "EQUIVALENCE": "EQ", "NEGATIVE_OTHER": "NEG"}
# Reversal operator on label IDs: FWD <-> BWD, EQ and NEG unchanged.
REV_IDX = [1, 0, 2, 3]


def add_scorer_to_path(official_repo: Path) -> None:
    """Make the official `evaluation_functions` package importable (it is not bundled; see README)."""
    if not (official_repo / "evaluation_functions").is_dir():
        sys.exit(f"[error] {official_repo} has no evaluation_functions/ folder. "
                 "Clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI and pass its path.")
    sys.path.insert(0, str(official_repo))


def data_path(official_repo: Path, split: str, track: int, kind: str) -> Path:
    """kind: participant_labeled | reference | submission_template"""
    return official_repo / "final_data" / split / f"dico_nli_{split}_track{track}_{kind}.csv"


def read_pairs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    missing = {"instance_id", "text1", "text2"} - set(df.columns)
    if missing:
        sys.exit(f"[error] {path} is missing columns: {sorted(missing)}")
    df["text1"] = df["text1"].str.strip()
    df["text2"] = df["text2"].str.strip()
    return df


def lang_group(instance_id: str) -> str:
    """'dico_phrasis_0000002__en-es__flipped' -> 'en-es' (unordered, so en-es and es-en share a group)."""
    a, b = instance_id.split("__")[1].split("-")
    return "-".join(sorted((a, b)))


def word_overlap(t1: str, t2: str) -> float:
    """CP2 EDA slide definition: |A∩B| / |A∪B| over lowercase whitespace tokens (eda.py tokenizes with a regex)."""
    a, b = set(t1.lower().split()), set(t2.lower().split())
    return len(a & b) / len(a | b) if (a | b) else 0.0
