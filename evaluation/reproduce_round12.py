"""Re-score the archived round 1 and 2 Dev predictions, at each run's selected epoch."""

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
from zipfile import ZipFile


BUNDLE = 'round12_predictions'
METRICS = ('weighted_f1', 'soft_cons', 'hard_cons')
RUNS = {
    ('round1', 1, 'microsoft/deberta-v3-base', 0.0): {42},
    ('round1', 1, 'answerdotai/ModernBERT-base', 0.0): {42},
    ('round1', 1, 'microsoft/deberta-v3-base', 0.5): {42},
    ('round1', 1, 'microsoft/deberta-v3-base', 1.0): {42},
    ('round1', 4, 'xlm-roberta-base', 0.0): {42},
    ('round1', 4, 'microsoft/mdeberta-v3-base', 0.0): {42},
    ('round1', 4, 'xlm-roberta-base', 0.5): {42},
    ('round2', 1, 'microsoft/deberta-v3-base', 0.0): {42, 43, 44},
    ('round2', 1, 'microsoft/deberta-v3-base', 0.3): {42, 43, 44},
    ('round2', 1, 'microsoft/deberta-v3-base', 0.5): {42, 43, 44},
    ('round2', 4, 'microsoft/mdeberta-v3-base', 0.0): {42, 43, 44},
    ('round2', 4, 'microsoft/mdeberta-v3-base', 0.5): {42, 43, 44},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(destination, headers, rows):
    with destination.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def audit(archive_path, official, destination):
    sys.path.insert(0, str(official))
    from evaluation_functions.io import read_prediction_file, read_reference_file
    from evaluation_functions.metrics import compute_evaluation
    from evaluation_functions.validation import validate_prediction_records, validate_reference_records

    gold = {
        track: validate_reference_records(read_reference_file(
            official / 'final_data' / 'dev' / f'dico_nli_dev_track{track}_reference.csv'))
        for track in (1, 4)
    }
    rows = []
    prediction_count = 0
    seen = defaultdict(set)
    summaries = defaultdict(list)
    with ZipFile(archive_path) as archive, TemporaryDirectory() as scratch:
        require(archive.testzip() is None, 'Corrupt data in the prediction archive.')
        require(len(set(archive.namelist())) == len(archive.namelist()), 'Duplicate ZIP entries.')
        path = Path(scratch) / 'predictions.csv'

        def read_predictions(payload, track):
            path.write_bytes(payload)
            return validate_prediction_records(read_prediction_file(path), gold[track])

        manifest = list(csv.DictReader(io.StringIO(archive.read(f'{BUNDLE}/manifest.csv').decode('utf-8-sig'))))
        for row in manifest:
            round_, run, model = row['round'], row['run'], row['model']
            track, seed, epoch, weight = int(row['track']), int(row['seed']), int(row['best_epoch']), float(row['lambda'])
            spec = round_, track, model, weight
            require(spec in RUNS and seed in RUNS[spec] and seed not in seen[spec], f'Unexpected or repeated run: {run}')
            seen[spec].add(seed)
            scope = f'{BUNDLE}/{round_}/{run}'
            config = json.loads(archive.read(f'{scope}/config.json'))
            logged = json.loads(archive.read(f'{scope}/metrics.json'))
            sym = row['sym_infer'] == 'True'
            expected_config = (track, seed, model, int(row['epochs']), weight, sym)
            actual_config = tuple(config[key] for key in ('track', 'seed', 'model', 'epochs', 'cons_weight', 'sym_infer'))
            require(actual_config == expected_config and config['select_by'] == 'weighted_f1', f'Unexpected configuration: {run}')
            selection = 'sym_weighted_f1' if sym else 'weighted_f1'
            best_history = max(logged['history'], key=lambda rec: rec[selection])
            require(best_history['epoch'] == logged['best']['best_epoch'] == epoch, f'Mismatched selected epoch: {run}')
            best = read_predictions(archive.read(f'{scope}/predictions_best.csv'), track)

            for mode, tag in (('plain', ''), ('sym', 'sym_')):
                member = f'predictions_{mode}_ep{epoch}.csv'
                predictions = read_predictions(archive.read(f'{scope}/{member}'), track)
                if (mode == 'sym') == sym:
                    require(predictions == best, f'Best predictions differ from the selected mode: {run}')
                report = compute_evaluation(gold[track], predictions)
                saved = json.loads(archive.read(f'{scope}/official_{tag}scores.json'))
                verified = tuple(getattr(report, metric) for metric in METRICS)
                for metric, value in zip(METRICS, verified):
                    require(math.isclose(value, saved[metric], abs_tol=1e-12, rel_tol=0), f'{run}/{mode}: {metric} differs from archived official score.')
                    require(math.isclose(value, best_history[f'{tag}{metric}'], abs_tol=.000050001, rel_tol=0), f'{run}/{mode}: {metric} differs from training log.')
                require(report.classification.confusion_matrix == saved['classification']['confusion_matrix'], f'{run}/{mode}: confusion matrices differ.')
                rows.append((*spec, run, seed, epoch, str(sym), mode, member, len(predictions), *verified))
                prediction_count += len(predictions)
                summaries[(*spec, mode)].append((seed, verified))

    require(seen == RUNS, 'Incomplete run coverage for rounds 1 and 2.')
    destination.mkdir(parents=True, exist_ok=False)
    fields = ('round', 'track', 'model', 'lambda')
    write_csv(destination / 'round12_official_scores.csv',
              (*fields, 'run', 'seed', 'best_epoch', 'sym_infer', 'mode', 'predictions_file', 'dev_rows', *METRICS), sorted(rows))
    grouped = []
    for (*spec, mode), values in sorted(summaries.items()):
        scores = [metrics for _, metrics in sorted(values)]
        metrics = [v for column in zip(*scores) for v in (statistics.mean(column), statistics.stdev(column) if len(column) > 1 else '')]
        grouped.append((*spec, mode, len(scores), *metrics))
    write_csv(destination / 'round12_official_summary.csv',
              (*fields, 'mode', 'seed_count', *(f'{metric}_{stat}' for metric in METRICS for stat in ('mean', 'sd'))), grouped)
    print(f'Verified {len(rows)} prediction files ({prediction_count:,} Dev predictions) from {sum(map(len, seen.values()))} runs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    audit(args.archive, args.official.resolve(), args.out)


if __name__ == '__main__':
    main()
