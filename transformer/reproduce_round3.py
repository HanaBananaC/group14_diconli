"""Recompute and verify the eight archived round-three postprocessing runs."""

import argparse
import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ANALYSIS_FILES = ('summary.json', 'sweep.csv', 'cv.csv', 'by_lang.csv', 'dev_pred_ens.csv')
FILES = {'expected_probs': 'transformer_round3_probabilities.zip', 'expected_results': 'transformer_round3_results.zip'}


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def load_runs(archive, temporary):
    tracks = {track: {} for track in range(1, 5)}
    pattern = re.compile(r'round3_probabilities/(t([1-4])_[^/]+_s(42|43|44))/metrics\.json')
    for file in archive.namelist():
        match = pattern.fullmatch(file)
        if match is None:
            continue
        name, track, seed = match[1], int(match[2]), int(match[3])
        if seed in tracks[track]:
            raise ValueError(f'Duplicate Track {track}, seed {seed}')
        metrics = archive.read(file)
        epoch = int(json.loads(metrics)['best']['best_epoch'])
        probabilities = f'dev_probs_ep{epoch}.npz'
        run = temporary / name
        run.mkdir()
        (run / 'metrics.json').write_bytes(metrics)
        (run / probabilities).write_bytes(archive.read(f'round3_probabilities/{name}/{probabilities}'))
        tracks[track][seed] = run

    for track, runs in tracks.items():
        if set(runs) != {42, 43, 44}:
            raise ValueError(f'Track {track} requires seeds 42, 43 and 44. Found {sorted(runs)}.')
    return tracks


def reproduce(repo, data, destination, archives=HERE / 'archives'):
    destination.mkdir(parents=True, exist_ok=False)
    if not (repo / 'evaluation_functions' / '__init__.py').is_file():
        raise FileNotFoundError(f'Official scorer is missing from {repo}')
    with TemporaryDirectory(dir=destination.parent) as scratch, ZipFile(archives / FILES['expected_probs']) as probabilities, ZipFile(archives / FILES['expected_results']) as saved:
        runs = load_runs(probabilities, Path(scratch))
        for track, by_seed in runs.items():
            for criterion, folder in (('wf1', 'analysis'), ('mean', 'analysis_mean')):
                name = f'{folder}/t{track}'
                result = destination / name
                command = [sys.executable, '-X', 'utf8', str(HERE / 'analyze_probs.py'),
                           '--repo_dir', str(repo), '--data_dir', str(data), '--track', str(track),
                           '--mode', 'sym', '--select', criterion, '--out', str(result), '--runs',
                           *(str(by_seed[seed]) for seed in sorted(by_seed))]
                subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, encoding='utf-8')
                for filename in ANALYSIS_FILES:
                    parse = json.loads if filename.endswith('.json') else read_csv
                    if parse((result / filename).read_bytes()) != parse(saved.read(f'{name}/{filename}')):
                        raise ValueError(f'Recomputed result differs: {name}/{filename}')
                print(f'Track {track} ({criterion}): {len(ANALYSIS_FILES)} files match', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official', type=Path, required=True, help='Repository containing evaluation_functions/')
    parser.add_argument('--data-dir', type=Path, required=True, help='Directory containing dev/ and its reference files')
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    reproduce(args.official.resolve(), args.data_dir.resolve(), args.out.resolve())
    print('Verified 12 saved probability files and 40 analysis outputs.')


if __name__ == '__main__':
    main()
