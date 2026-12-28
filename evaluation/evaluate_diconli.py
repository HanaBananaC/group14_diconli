"""Run the official DiCo-NLI evaluator and export diagnostic CSVs."""

import argparse
import csv
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


METRICS = ("weighted_f1", "soft_cons", "hard_cons")
SETUP_FIELDS = ("track", "model", "epochs_trained", "lambda", "sym_infer", "lr",
                "batch_size", "max_length")
BUNDLE_ROOT = "round3_predictions"


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def read_gold(path):
    from evaluation_functions.io import read_reference_file
    from evaluation_functions.validation import validate_reference_records

    return validate_reference_records(read_reference_file(path))


def evaluate(gold, predictions_path, destination):
    from evaluation_functions.io import read_prediction_file
    from evaluation_functions.metrics import compute_evaluation
    from evaluation_functions.scorer import write_score_outputs
    from evaluation_functions.validation import validate_prediction_records

    predictions = validate_prediction_records(read_prediction_file(predictions_path), gold)
    report = compute_evaluation(gold, predictions, max_pair_errors=len(gold))
    matrix = report.classification.confusion_matrix
    labels = tuple(matrix)
    pair_fields = (
        "first_id", "second_id", "first_gold", "second_gold",
        "first_prediction", "second_prediction", "soft_consistent", "hard_correct",
    )
    write_score_outputs(report, destination)
    write_csv(
        destination / "confusion_matrix.csv", ("gold_label", *labels),
        ((gold_label, *(matrix[gold_label][label] for label in labels))
         for gold_label in labels),
    )
    write_csv(
        destination / "item_errors.csv",
        ("instance_id", "reverse_pair_id", "gold_label", "predicted_label"),
        ((instance_id, record.reverse_pair_id, record.label, predictions[instance_id])
         for instance_id, record in gold.items()
         if record.label != predictions[instance_id]),
    )
    write_csv(
        destination / "pair_errors.csv", pair_fields,
        ((error[field] for field in pair_fields) for error in report.consistency.pair_errors),
    )
    return report


def reference_path(official, track):
    return official / "final_data" / "dev" / f"dico_nli_dev_track{track}_reference.csv"


def read_member(archive, name, limit):
    if archive.namelist().count(name) != 1:
        raise ValueError(f"Expected exactly one ZIP entry named {name}.")
    if archive.getinfo(name).file_size > limit:
        raise ValueError(f"ZIP entry exceeds the size limit: {name}.")
    return archive.read(name)


def audit_archive(archive_path, official, selected_track, staged, scratch):
    key_fields = (*SETUP_FIELDS, "seed", "best_epoch")
    match_fields = ("manifest_scores_match", "official_scores_match", "confusion_matrix_match")
    size_fields = ("dev_rows", "item_errors", "reversible_pairs", "soft_inconsistent_pairs",
                   "hard_incorrect_pairs")
    summary_fields = tuple(f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sd"))
    audit_rows = []
    summaries = defaultdict(list)
    gold_by_track = {}
    seen_runs = set()
    temp_predictions = scratch / "predictions.csv"

    with ZipFile(archive_path) as archive:
        manifest = read_member(archive, f"{BUNDLE_ROOT}/manifest.csv", 65_536)
        reader = csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"), newline=""))
        if not set((*key_fields, *METRICS)) <= set(reader.fieldnames or ()):
            raise ValueError("The ZIP manifest is missing required experiment or score columns.")

        for row in sorted(reader, key=lambda run: (int(run["track"]), int(run["seed"]))):
            track, seed = int(row["track"]), int(row["seed"])
            if track not in range(1, 5) or seed not in (42, 43, 44) or (track, seed) in seen_runs:
                raise ValueError(f"Invalid or duplicate Track/seed in manifest: {track}/{seed}.")
            seen_runs.add((track, seed))
            if selected_track is not None and track != selected_track:
                continue

            run_dir = f"track{track}/seed{seed}"
            run_prefix = f"{BUNDLE_ROOT}/{run_dir}"
            if track not in gold_by_track:
                gold_by_track[track] = read_gold(reference_path(official, track))
            temp_predictions.write_bytes(read_member(archive, f"{run_prefix}/predictions.csv", 64 << 20))
            expected = json.loads(read_member(archive, f"{run_prefix}/official_scores.json", 1 << 20))
            report = evaluate(gold_by_track[track], temp_predictions, staged / run_dir)
            scores = tuple(getattr(report, metric) for metric in METRICS)
            official_scores = tuple(float(expected[metric]) for metric in METRICS)
            logged_scores = tuple(float(row[metric]) for metric in METRICS)
            matches = (
                all(math.isclose(a, b, abs_tol=0.000050001, rel_tol=0)
                    for a, b in zip(scores, logged_scores)),
                all(math.isclose(a, b, abs_tol=1e-10, rel_tol=0)
                    for a, b in zip(scores, official_scores)),
                report.classification.confusion_matrix == expected["classification"]["confusion_matrix"],
            )
            sizes = (
                report.classification.total_instances,
                report.classification.total_instances - sum(
                    counts[label] for label, counts in report.classification.confusion_matrix.items()
                ),
                report.consistency.reversible_pairs,
                report.consistency.reversible_pairs - report.consistency.soft_consistent_pairs,
                report.consistency.reversible_pairs - report.consistency.hard_correct_pairs,
            )
            audit_rows.append((*(row[field] for field in key_fields), *scores, *logged_scores,
                               *official_scores, *matches, *sizes))
            summaries[tuple(row[field] for field in SETUP_FIELDS)].append((seed, scores))

    if not audit_rows:
        raise ValueError("No runs for the requested track in the manifest.")
    write_csv(
        staged / "seed_audit.csv",
        (*key_fields, *METRICS, *(f"manifest_{metric}" for metric in METRICS),
         *(f"recorded_{metric}" for metric in METRICS), *match_fields, *size_fields),
        audit_rows,
    )
    summary_rows = []
    for setup, runs in summaries.items():
        stats = []
        for metric_scores in zip(*(scores for _, scores in runs)):
            stats.extend((statistics.mean(metric_scores),
                          statistics.stdev(metric_scores) if len(runs) > 1 else ""))
        summary_rows.append((*setup, len(runs), ";".join(str(seed) for seed, _ in runs), *stats))
    write_csv(staged / "track_summary.csv", (*SETUP_FIELDS, "n_seeds", "seeds", *summary_fields),
              summary_rows)
    return len(audit_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", required=True, type=Path,
                        help="Root folder of the official DiCo-NLI GitHub repository.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path,
                        help="One run's CSV in the official instance_id,label format.")
    inputs.add_argument("--archive", type=Path, help="transformer_round3_predictions.zip with seed runs and manifest.")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory for scores and diagnostic CSVs.")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--gold", type=Path, help="Custom reference CSV for --predictions.")
    references.add_argument("--track", type=int, choices=range(1, 5),
                            help="Run one track (default: 1 for a CSV, all for a ZIP).")
    args = parser.parse_args()

    if args.archive and args.gold:
        parser.error("--gold can only be used with --predictions.")
    official = args.official.resolve()
    if not (official / "evaluation_functions" / "__init__.py").is_file():
        parser.error(f"Official scorer package was not found under {official}.")
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")

    sys.path.insert(0, str(official))
    from evaluation_functions.errors import ScoringError

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp_dir:
            scratch = Path(temp_dir)
            staged = scratch / "report"
            if args.archive:
                n_runs = audit_archive(args.archive, official, args.track, staged, scratch)
            else:
                gold = read_gold(args.gold or reference_path(official, args.track or 1))
                report = evaluate(gold, args.predictions, staged)
            staged.rename(destination)
    except (ScoringError, OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")

    if args.archive:
        print(f"Scored {n_runs} runs. See seed_audit.csv for comparison checks.")
    else:
        print(f"Weighted F1: {report.weighted_f1:.6f}")
        print(f"SoftCons:    {report.soft_cons:.6f}")
        print(f"HardCons:    {report.hard_cons:.6f}")
    print(f"Report: {destination}")


if __name__ == "__main__":
    main()
