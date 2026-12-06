"""ShinkaEvolve evaluation script: python evaluate.py --program_path P --results_dir R ...

Runs the candidate sampler once, clips its batch to the parameter bounds,
simulates every design through ShapeBench (budget-limited by EvalLog), and
scores the program by the batch-maximum reward.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from shinka.core import run_shinka_eval  # noqa: E402

from frameworks.core.adapter_utils import DesignCodec, EvalLog, load_environment  # noqa: E402


def main(program_path, results_dir, run_config, output_dir, batch_size, seed):
    env = load_environment(run_config)
    codec = DesignCodec(env)
    with open(run_config) as f:
        log = EvalLog(output_dir, json.load(f)['n_calls'])
    generation = int(os.path.basename(os.path.dirname(os.path.normpath(results_dir))).split('_')[1])

    def validate(batch):
        if batch.ndim != 2 or batch.shape[1] != len(codec.lb):
            return False, f'sample_designs must return shape (n, {len(codec.lb)}), got {batch.shape}'
        if not np.all(np.isfinite(batch)):
            return False, 'sample_designs returned non-finite values'
        return True, None

    def aggregate(results):
        ok, err = validate(results[0])
        if not ok:
            raise ValueError(err)
        batch = np.clip(results[0], codec.lb, codec.ub)
        evals = []
        for x in batch:
            out = log.evaluate(env, x, tag=generation)
            if out is None:
                break
            evals.append((out[0], out[1], x))
        if not evals:
            raise RuntimeError('evaluation budget exhausted')
        rewards = np.array([r for r, _, _ in evals])
        best_r, best_m, best_x = evals[int(np.argmax(rewards))]
        best_metrics = {k: v for k, v in best_m.items() if isinstance(v, (int, float, str, bool))}
        feedback = (f'Evaluated {len(evals)} designs: reward max {rewards.max():.6g}, '
                    f'mean {rewards.mean():.6g}, min {rewards.min():.6g}.\n'
                    f'Best design in this batch: {json.dumps(codec.to_params(best_x))}\n'
                    f'Its metrics: {json.dumps(best_metrics, default=str)}')
        return {'combined_score': float(best_r),
                'public': {'batch_max_reward': float(best_r), 'batch_mean_reward': float(rewards.mean()),
                           'n_evaluated': len(evals)},
                'private': {'best_design': codec.to_params(best_x), 'best_metrics': best_metrics},
                'text_feedback': feedback}

    run_shinka_eval(
        program_path=program_path, results_dir=results_dir,
        experiment_fn_name='run_sampler', num_runs=1,
        get_experiment_kwargs=lambda _: {'lower': codec.lb.tolist(), 'upper': codec.ub.tolist(),
                                         'n': batch_size, 'seed': seed},
        validate_fn=validate, aggregate_metrics_fn=aggregate)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--program_path', required=True)
    p.add_argument('--results_dir', required=True)
    p.add_argument('--run_config', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--batch_size', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    a = p.parse_args()
    main(a.program_path, a.results_dir, a.run_config, a.output_dir, a.batch_size, a.seed)
