"""Evaluate design JSONs with the CERAS env + fuel_mass reward.

If a design has a sibling best_result.json (archived results in best_rewards/), the archived
reward / fuel_mass_kg / static_margin are printed next to the reproduced values.

    python -m environments.CERAS.evaluate design.json [more.json ...] --out_dir runs/eval --workers 4
"""
import os
import json
import argparse
from concurrent.futures import ProcessPoolExecutor

from environments.CERAS.environment import CERASEnvironment
from environments.CERAS.rewards.fuel_mass import FuelMassReward


def _evaluate(args):
    design_path, case_dir = args
    reward, results = CERASEnvironment(FuelMassReward()).simulate(design_path, case_dir)
    return reward, results['metrics'], results['feedback']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('designs', nargs='+')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()

    jobs = [(d, os.path.join(args.out_dir, f'case_{i:03d}')) for i, d in enumerate(args.designs)]
    with ProcessPoolExecutor(args.workers) as pool:
        outputs = list(pool.map(_evaluate, jobs))

    rows = []
    for (design, case_dir), (reward, metrics, feedback) in zip(jobs, outputs):
        archived_path = os.path.join(os.path.dirname(design), 'best_result.json')
        archived = json.load(open(archived_path)) if os.path.exists(archived_path) else {}
        rows.append({'design': design, 'case_dir': case_dir, 'reward': reward,
                     'fuel_mass_kg': metrics['fuel_mass'], 'static_margin': metrics['static_margin'],
                     'feedback': feedback,
                     'archived': {k: archived[k] for k in ('reward', 'fuel_mass_kg', 'static_margin')
                                  if k in archived}})
        a = rows[-1]['archived']
        print(f"{design}\n  reproduced: reward={reward:.2f}  {feedback}\n  archived:   {a}")
    with open(os.path.join(args.out_dir, 'evaluation.json'), 'w') as f:
        json.dump(rows, f, indent=2)


if __name__ == '__main__':
    main()
