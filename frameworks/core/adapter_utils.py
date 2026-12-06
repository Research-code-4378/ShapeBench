"""Shared helpers for the external LLM-evolution adapters (OpenEvolve, ShinkaEvolve).

Both libraries evaluate candidates in separate processes, so each evaluator
rebuilds the environment from the run's run_config.json and logs to a shared,
file-locked results.csv that also enforces the evaluation budget.
"""

import csv
import fcntl
import json
import os
import sys
import tempfile
from contextlib import contextmanager

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_environment(run_config_path):
    """Rebuild (environment) exactly as run_benchmark.py does from run_config.json."""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from run_benchmark import _load_environment_class, _load_reward_class
    with open(run_config_path) as f:
        cfg = json.load(f)
    shared = {k: v for k, v in cfg.items()
              if k not in ('framework', 'environment', 'reward', 'output_dir')}
    reward = _load_reward_class(cfg['environment'], cfg['reward'])(**shared)
    return _load_environment_class(cfg['environment'])(reward=reward, **shared)


class DesignCodec:
    """Map between an environment's design JSON and its bounded parameter vector.

    The layout is read from a probe design written by the environment and must
    flatten (scalars and arrays, in file order, excluding 'name') to exactly the
    vector returned by get_param_bounds().
    """

    def __init__(self, environment):
        lb, ub = environment.get_param_bounds()
        self.lb, self.ub = np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)
        with tempfile.TemporaryDirectory() as d:
            with open(environment.write_design(0.5 * (self.lb + self.ub), d, 'probe')) as f:
                probe = json.load(f)
        self.layout = [(k, len(v) if isinstance(v, list) else None)
                       for k, v in probe.items() if k != 'name']
        self.labels = [k if n is None else f'{k}[{i}]'
                       for k, n in self.layout for i in range(n or 1)]
        flat = self._flatten(probe)
        if len(flat) != len(self.lb) or np.any(flat < self.lb - 1e-9) or np.any(flat > self.ub + 1e-9):
            raise ValueError(
                f'{type(environment).__name__} design JSON layout {self.layout} does not '
                f'match get_param_bounds() (dim {len(self.lb)}); adapter cannot enforce bounds.')

    def _flatten(self, params):
        x = []
        for k, n in self.layout:
            if k not in params:
                raise ValueError(f'missing field "{k}"')
            v = params[k]
            if n is None:
                if isinstance(v, (list, dict)):
                    raise ValueError(f'field "{k}" must be a number')
                x.append(float(v))
            else:
                if not isinstance(v, list) or len(v) != n:
                    raise ValueError(f'field "{k}" must be a list of {n} numbers')
                x.extend(float(e) for e in v)
        return np.asarray(x, dtype=float)

    def to_vector(self, params):
        """Validate a design dict and return its parameter vector clipped to bounds."""
        return np.clip(self._flatten(params), self.lb, self.ub)

    def to_params(self, x):
        out, i = {}, 0
        for k, n in self.layout:
            out[k] = float(x[i]) if n is None else [float(e) for e in x[i:i + n]]
            i += n or 1
        return out

    def bounds_table(self):
        return '\n'.join(f'- {lab}: [{lo:.6g}, {hi:.6g}]'
                         for lab, lo, hi in zip(self.labels, self.lb, self.ub))


class EvalLog:
    """Budgeted, process-safe evaluation log: <output_dir>/results.csv."""

    BASE_COLS = ['iteration', 'particle', 'sample', 'design', 'reward', 'best_reward']

    def __init__(self, output_dir, budget):
        self.output_dir = output_dir
        self.budget = budget
        self.csv_path = os.path.join(output_dir, 'results.csv')
        self.state_path = os.path.join(output_dir, 'eval_state.json')

    def reset(self, env_cols):
        with self._locked():
            with open(self.csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(self.BASE_COLS + env_cols)
            self._write_state({'next': 0, 'best': None})

    @contextmanager
    def _locked(self):
        with open(os.path.join(self.output_dir, '.eval.lock'), 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read_state(self):
        with open(self.state_path) as f:
            return json.load(f)

    def _write_state(self, state):
        with open(self.state_path, 'w') as f:
            json.dump(state, f)

    def remaining(self):
        with self._locked():
            return self.budget - self._read_state()['next']

    def evaluate(self, environment, x, tag):
        """Simulate x if budget remains; returns (reward, metrics, design_path) or None."""
        with self._locked():
            state = self._read_state()
            if state['next'] >= self.budget:
                return None
            idx = state['next']
            state['next'] += 1
            self._write_state(state)
        name = f'iter_{idx:05d}'
        case_dir = os.path.join(self.output_dir, name)
        design_path = environment.write_design(x, case_dir, name)
        reward, results = environment.simulate(design_path, case_dir)
        metrics = results.get('metrics', {}) if isinstance(results, dict) else {}
        with self._locked():
            state = self._read_state()
            if state['best'] is None or reward > state['best']:
                state['best'] = float(reward)
            self._write_state(state)
            with open(self.csv_path, 'a', newline='') as f:
                csv.writer(f).writerow(
                    [idx, tag, name, name, f'{reward:.6f}', f'{state["best"]:.6f}']
                    + environment.get_results_csv_row(metrics))
        return float(reward), metrics, design_path
