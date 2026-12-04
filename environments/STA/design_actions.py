import os
import json
import numpy as np

BOOL_KEYS = ['if_cranked', 'if_Ttail', 'if_canard']

CONTINUOUS_BOUNDS = {
    'sweep_in_deg':     (10.0, 50.0),
    'sweep_out_deg':    (10.0, 70.0),
    'canard_x_frac':    (0.1, 0.4),
    'wing_x_frac':      (0.4, 0.7),
    'break_chord_frac': (0.1, 0.9),
    'break_span_frac':  (0.1, 0.7),
}

DESIGN_KEYS = BOOL_KEYS + list(CONTINUOUS_BOUNDS)
BOUNDS = {**{k: (0.0, 1.0) for k in BOOL_KEYS}, **CONTINUOUS_BOUNDS}

STD_FRACTIONS = {
    'sweep_in_deg':     0.08,
    'sweep_out_deg':    0.08,
    'canard_x_frac':    0.10,
    'wing_x_frac':      0.08,
    'break_chord_frac': 0.10,
    'break_span_frac':  0.10,
}
BOOL_STD = 0.3


def _as_bool(key, value) -> int:
    if isinstance(value, bool) or value in (0, 1):
        return int(value)
    raise ValueError(f"'{key}' must be a boolean or 0/1, got {value!r}")


def validate_design(params: dict) -> dict:
    """Return the 9 design variables with booleans as 0/1 ints; raise if missing or out of bounds."""
    missing = [k for k in DESIGN_KEYS if k not in params]
    if missing:
        raise KeyError(f'Missing design variables: {missing}')
    design = {k: _as_bool(k, params[k]) for k in BOOL_KEYS}
    for k, (lo, hi) in CONTINUOUS_BOUNDS.items():
        v = float(params[k])
        if not lo <= v <= hi:
            raise ValueError(f"'{k}'={v} outside bounds [{lo}, {hi}]")
        design[k] = v
    return design


def from_vector(x) -> dict:
    """Map an optimiser vector (order of DESIGN_KEYS) to a design; booleans are rounded at 0.5."""
    design = {k: int(float(x[i]) >= 0.5) for i, k in enumerate(BOOL_KEYS)}
    for i, k in enumerate(CONTINUOUS_BOUNDS, start=len(BOOL_KEYS)):
        design[k] = float(x[i])
    return design


def gaussian_sampling_sta(mean_params: dict, std_scale: float = 1.0) -> dict:
    """Gaussian-sample a design around the LLM-proposed values (booleans thresholded at 0.5)."""
    mean = validate_design(mean_params)
    sampled = {k: int(np.random.normal(mean[k], BOOL_STD * std_scale) >= 0.5) for k in BOOL_KEYS}
    for k, (lo, hi) in CONTINUOUS_BOUNDS.items():
        std = (hi - lo) * STD_FRACTIONS[k] * std_scale
        sampled[k] = float(np.clip(np.random.normal(mean[k], std), lo, hi))
    return sampled


def save_design_json(path: str, params: dict, name: str) -> str:
    design = validate_design(params)
    design['name'] = name
    with open(path, 'w') as f:
        json.dump(design, f, indent=2)
    return path


def load_design_json(path: str) -> dict:
    with open(path) as f:
        return validate_design(json.load(f))


def gaussain_sta(params: dict, out_dir: str = './output', name: str = 'design',
                 std_scale: float = 1.0) -> str:
    """Gaussian-sample around LLM-proposed means, save as JSON."""
    os.makedirs(out_dir, exist_ok=True)
    sampled = gaussian_sampling_sta(params, std_scale=std_scale)
    return save_design_json(os.path.join(out_dir, f'{name}.json'), sampled, name)


def run_action_sta(action: str, **kwargs) -> str:
    if action in ('gaussain', 'gaussian'):
        return gaussain_sta(**kwargs)
    raise ValueError(f"Unknown STA action: {action}")
