"""Generate the CERASNet training set: LHS designs -> FAST-OAD MDA -> CSV (resumable, parallel).

    python -m environments.CERAS.surrogate.generate_dataset --n_samples 3000 --workers 8 \
        --out_dir environments/CERAS/surrogate/data

The LHS plan depends only on (n_samples, seed); rerunning the same command skips samples
already present in dataset.csv. Discrete/categorical variables get equal-probability strata
(level = floor(u * n_levels)).
"""
import os
import csv
import json
import shutil
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

from scipy.stats import qmc

from environments.CERAS.design_actions import CONTINUOUS_BOUNDS, DISCRETE_LEVELS, KEYS
from environments.CERAS.mda import run_mda, OUTPUT_VARS

COLUMNS = ['sample'] + KEYS + ['success'] + list(OUTPUT_VARS) + ['mission_targets_reached', 'error']


def lhs_designs(n_samples: int, seed: int) -> list:
    u = qmc.LatinHypercube(d=len(KEYS), seed=seed).random(n_samples)
    designs = []
    for row in u:
        d = {}
        for j, k in enumerate(KEYS):
            if k in CONTINUOUS_BOUNDS:
                lo, hi = CONTINUOUS_BOUNDS[k]
                d[k] = float(lo + row[j] * (hi - lo))
            else:
                levels = DISCRETE_LEVELS[k]
                d[k] = levels[int(row[j] * len(levels))]
        designs.append(d)
    return designs


def _run(args):
    idx, design, case_dir, keep_cases = args
    os.makedirs(case_dir, exist_ok=True)
    with open(os.path.join(case_dir, 'design.json'), 'w') as f:
        json.dump(design, f, indent=2)
    result = run_mda(design, case_dir, plot=False)
    if not keep_cases:
        shutil.rmtree(case_dir)
    return [idx] + [design[k] for k in KEYS] + [result['success']] + \
           [result[k] for k in OUTPUT_VARS] + [result['mission_targets_reached'], result['error']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n_samples', type=int, default=3000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    p.add_argument('--out_dir', required=True)
    p.add_argument('--keep_cases', action='store_true',
                   help='Keep per-sample FAST-OAD files (~0.25 MB each) under out_dir/cases/')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, 'dataset.csv')
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            done = {int(r['sample']) for r in csv.DictReader(f)}
    else:
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(COLUMNS)

    designs = lhs_designs(args.n_samples, args.seed)
    todo = [(i, d, os.path.join(args.out_dir, 'cases', f'sample_{i:05d}'), args.keep_cases)
            for i, d in enumerate(designs) if i not in done]
    print(f'{len(done)} samples already in {csv_path}; running {len(todo)} with {args.workers} workers')

    with ProcessPoolExecutor(args.workers) as pool, open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        for n, fut in enumerate(as_completed([pool.submit(_run, t) for t in todo]), 1):
            row = fut.result()
            writer.writerow(row)
            f.flush()
            print(f'[{n}/{len(todo)}] sample {row[0]} success={row[len(KEYS) + 1]}', flush=True)


if __name__ == '__main__':
    main()
