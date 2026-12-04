import os
import json
import numpy as np

CONTINUOUS_BOUNDS = {
    'wing_mac_x': (16.0, 18.0),   # m, x of wing MAC quarter-chord point
    'wing_ar':    (5.0, 11.0),
    'vt_ar':      (1.5, 6.0),
    'ht_ar':      (1.5, 6.0),
    'wing_taper': (0.0, 1.0),
    'wing_sweep': (20.0, 30.0),   # deg, quarter-chord sweep
}

# tail_type:       0 = conventional tail (HT on fuselage), 1 = T-tail
# engine_position: 0 = rear-fuselage engines, 1 = front (under-wing) engines
DISCRETE_LEVELS = {
    'cruise_altitude_ft': [30000, 32000, 34000, 36000],
    'engine_count':       [2, 3, 4],
    'tail_type':          [0, 1],
    'engine_position':    [0, 1],
}

KEYS = list(CONTINUOUS_BOUNDS) + list(DISCRETE_LEVELS)
BOUNDS = {**CONTINUOUS_BOUNDS,
          **{k: (min(v), max(v)) for k, v in DISCRETE_LEVELS.items()}}

# Gaussian std as fraction of parameter range
STD_FRACTIONS = {
    'wing_mac_x': 0.08, 'wing_ar': 0.08, 'vt_ar': 0.08, 'ht_ar': 0.08,
    'wing_taper': 0.08, 'wing_sweep': 0.08,
    'cruise_altitude_ft': 0.15, 'engine_count': 0.15,
    'tail_type': 0.3, 'engine_position': 0.3,
}


def make_design(values: dict) -> dict:
    """Clip continuous values to bounds and snap discrete values to the nearest level."""
    design = {}
    for k, (lo, hi) in CONTINUOUS_BOUNDS.items():
        design[k] = float(np.clip(float(values[k]), lo, hi))
    for k, levels in DISCRETE_LEVELS.items():
        design[k] = min(levels, key=lambda v: abs(v - float(values[k])))
    return design


def gaussian_sampling(mean_params: dict, std_scale: float = 1.0) -> dict:
    """Gaussian-sample every parameter around the LLM-proposed mean, then clip/snap."""
    sampled = {}
    for k in KEYS:
        lo, hi = BOUNDS[k]
        sampled[k] = np.random.normal(float(mean_params[k]), (hi - lo) * STD_FRACTIONS[k] * std_scale)
    return make_design(sampled)


def save_design_json(path: str, params: dict, name: str) -> str:
    design = make_design(params)
    design['name'] = name
    with open(path, 'w') as f:
        json.dump(design, f, indent=2)
    return path


def read_design_json(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    return {k: d[k] for k in KEYS}


def gaussain_ceras(params: dict, out_dir: str, name: str, std_scale: float = 1.0) -> str:
    """Gaussian-sample around LLM-proposed means, save as JSON."""
    os.makedirs(out_dir, exist_ok=True)
    return save_design_json(os.path.join(out_dir, f'{name}.json'),
                            gaussian_sampling(params, std_scale), name)


def run_action_ceras(action: str, **kwargs) -> str:
    if action in ('gaussain', 'gaussian'):
        return gaussain_ceras(**kwargs)
    raise ValueError(f"Unknown CERAS action: {action}")
