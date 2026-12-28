"""Thin wrappers around the official DiCo-NLI scorer (evaluation_functions).

Call common.add_scorer_to_path() before importing this module.
"""
from __future__ import annotations

from pathlib import Path

from evaluation_functions.io import read_prediction_file, read_reference_file
from evaluation_functions.metrics import compute_evaluation
from evaluation_functions.scorer import score_files
from evaluation_functions.validation import validate_prediction_records, validate_reference_records

from common import lang_group


def load_gold(reference_csv: Path) -> dict:
    return validate_reference_records(read_reference_file(reference_csv))


def load_predictions(pred_csv: Path, gold_by_id: dict) -> dict[str, str]:
    """Reads an `instance_id,label` file and validates it exactly as the official scorer does."""
    return validate_prediction_records(read_prediction_file(pred_csv), gold_by_id)


def write_official_outputs(reference_csv: Path, pred_csv: Path, out_dir: Path) -> None:
    """Runs the official scorer end to end and keeps its own output files (scores.json, scores.txt)."""
    score_files(reference_csv, pred_csv, output_dir=out_dir, write_outputs=True)


def evaluate(gold_by_id: dict, predicted: dict[str, str]) -> dict:
    return compute_evaluation(gold_by_id, predicted).to_dict()


def evaluate_by_language_pair(gold_by_id: dict, predicted: dict[str, str]) -> dict[str, dict]:
    """Track 4 breakdown. Reverse partners always share an unordered language pair (en-es <-> es-en)."""
    groups: dict[str, dict] = {}
    for iid, gold in gold_by_id.items():
        groups.setdefault(lang_group(iid), {})[iid] = gold
    return {g: evaluate(sub, {i: predicted[i] for i in sub}) for g, sub in sorted(groups.items())}


def headline(report: dict) -> dict:
    return {k: round(report[k], 4) for k in ("weighted_f1", "soft_cons", "hard_cons")}
