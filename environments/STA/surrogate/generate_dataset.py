"""Latin-hypercube dataset of (design, flight condition) -> (CL, CDi) from the SUAVE VLM, for STANet.

Samples are a deterministic function of (--n-samples, --seed); re-running with the same arguments
resumes by skipping indices already present in the CSV. Failed VLM runs are kept with their error
message in the `status` column; training uses only rows with status == 'ok'.
"""

import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import qmc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)

from environments.STA.design_actions import BOUNDS, DESIGN_KEYS, from_vector  # noqa: E402
from environments.STA.sta_vlm import run_vlm  # noqa: E402

FLIGHT_BOUNDS = {'mach': (1.2, 1.8), 'aoa_deg': (1.0, 4.0)}
INPUT_KEYS = DESIGN_KEYS + list(FLIGHT_BOUNDS)
COLUMNS = ['idx'] + INPUT_KEYS + ['CL', 'CDi', 'LtoD', 'status']


def lhs_samples(n: int, seed: int) -> list:
    bounds = {**BOUNDS, **FLIGHT_BOUNDS}
    x = qmc.scale(qmc.LatinHypercube(d=len(INPUT_KEYS), seed=seed).random(n),
                  [bounds[k][0] for k in INPUT_KEYS], [bounds[k][1] for k in INPUT_KEYS])
    samples = []
    for row in x:
        s = from_vector(row[:len(DESIGN_KEYS)])
        s.update({k: float(v) for k, v in zip(FLIGHT_BOUNDS, row[len(DESIGN_KEYS):])})
        samples.append(s)
    return samples


def evaluate(job):
    idx, s = job
    try:
        cl, cdi, _, _ = run_vlm({k: s[k] for k in DESIGN_KEYS}, s['aoa_deg'], s['mach'])
        return {'idx': idx, **s, 'CL': cl, 'CDi': cdi, 'LtoD': cl / cdi, 'status': 'ok'}
    except Exception as e:
        return {'idx': idx, **s, 'CL': '', 'CDi': '', 'LtoD': '', 'status': f'error: {type(e).__name__}: {e}'}


def load_done(path: str, samples: list) -> set:
    """Indices already in the CSV; raise if their inputs differ from the regenerated LHS samples."""
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            idx = int(row['idx'])
            expected = np.array([samples[idx][k] for k in INPUT_KEYS], dtype=float)
            if not np.allclose([float(row[k]) for k in INPUT_KEYS], expected):
                raise ValueError(f'{path} row idx={idx} does not match --n-samples/--seed; use a new --out')
            done.add(idx)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n-samples', type=int, default=3000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    p.add_argument('--out', type=str, required=True, help='Output CSV path')
    args = p.parse_args()
    # Spawned workers inherit this; one BLAS thread each avoids oversubscribing cores.
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'

    samples = lhs_samples(args.n_samples, args.seed)
    done = load_done(args.out, samples)
    jobs = [(i, s) for i, s in enumerate(samples) if i not in done]
    print(f'{len(done)} samples already in {args.out}; running {len(jobs)} with {args.workers} workers')

    new_file = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'a', newline='') as f, Pool(args.workers) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for n, row in enumerate(pool.imap_unordered(evaluate, jobs), start=1):
            writer.writerow(row)
            f.flush()
            if row['status'] != 'ok':
                print(f"  idx={row['idx']} {row['status']}")
            if n % 100 == 0 or n == len(jobs):
                print(f'  {n}/{len(jobs)} done')


if __name__ == '__main__':
    main()
