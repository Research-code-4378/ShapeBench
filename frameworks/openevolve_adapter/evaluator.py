"""OpenEvolve evaluator: runs in OpenEvolve worker processes.

Rebuilds the environment from $OE_RUN_CONFIG (cached per worker), clips the
proposed design JSON to the parameter bounds, and simulates it via EvalLog.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from frameworks.core.adapter_utils import DesignCodec, EvalLog, load_environment  # noqa: E402

_cache = {}


def _setup():
    if not _cache:
        env = load_environment(os.environ['OE_RUN_CONFIG'])
        with open(os.environ['OE_RUN_CONFIG']) as f:
            budget = json.load(f)['n_calls']
        _cache.update(env=env, codec=DesignCodec(env),
                      log=EvalLog(os.environ['OE_OUTPUT_DIR'], budget))
    return _cache['env'], _cache['codec'], _cache['log']


def evaluate(program_path):
    env, codec, log = _setup()
    with open(program_path) as f:
        params = json.load(f)
    if not isinstance(params, dict):
        raise ValueError('design must be a JSON object')
    out = log.evaluate(env, codec.to_vector(params), tag=0)
    if out is None:
        raise RuntimeError('evaluation budget exhausted')
    reward, metrics, _ = out
    numeric = {k: float(v) for k, v in metrics.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {**numeric, 'combined_score': reward}
