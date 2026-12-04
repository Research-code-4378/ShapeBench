"""
Design action space for the CCA Drone environment.

GEO_KEYS: 16 geometry parameters (order matches ntop_mesh_generator._PARAM_SCHEMA).
naca_code is a float index 0–3 that maps to NACA_OPTIONS; both nTop and the
surrogate (trained on the 4-digit codes) receive the mapped code.
"""
import json
import os

import numpy as np

NACA_OPTIONS = [1412, 12, 2408, 4412]


def naca_from_index(value: float) -> int:
    return NACA_OPTIONS[min(max(0, round(value)), len(NACA_OPTIONS) - 1)]

# ── parameter ordering (must match ntop_mesh_generator._PARAM_SCHEMA) ─────────

GEO_KEYS = [
    "dihedral_angle",    # 0.25 – 15.0 deg
    "max_wing_blend",    # 25.0 – 1000.0 mm
    "inlet_angle_1",     # 0.0 – 45.0 deg
    "inlet_angle_2",     # 0.0 – 10.0 deg
    "wing_position",     # 0.22 – 0.51
    "rear_point_x",      # 4500 – 7500 mm
    "inlet_location",    # 0.2 – 0.6
    "naca_code",         # float index 0–3 → NACA_OPTIONS = [1412, 12, 2408, 4412]
    "fore_top_angle",    # 0.0 – 10.0 deg
    "aft_top_angle",     # 12.0 – 32.5 deg
    "top_height_aft",    # 36.0 – 220.0 mm
    "bottom_height_aft", # 38.0 – 208.0 mm
    "wing_span",         # 6500 – 20000 mm
    "rear_tail_offset",  # 992 – 1770 mm
    "root_chord",        # 1431 – 2700 mm
    "tail_root_chord",   # 800 – 1200 mm
]

FLIGHT_KEYS = ["velocity_magnitude", "alpha", "altitude_m"]

ALL_KEYS = GEO_KEYS + FLIGHT_KEYS

# ── bounds ─────────────────────────────────────────────────────────────────────

PARAM_BOUNDS = {
    "dihedral_angle":    (0.25,   15.0),
    "max_wing_blend":    (25.0,  1000.0),
    "inlet_angle_1":     (0.0,    45.0),
    "inlet_angle_2":     (0.0,    10.0),
    "wing_position":     (0.22,    0.51),
    "rear_point_x":      (4500.0, 7500.0),
    "inlet_location":    (0.2,     0.6),
    "naca_code":         (0.0,     3.0),
    "fore_top_angle":    (0.0,    10.0),
    "aft_top_angle":     (12.0,   32.5),
    "top_height_aft":    (36.0,  220.0),
    "bottom_height_aft": (38.0,  208.0),
    "wing_span":         (6500.0, 20000.0),
    "rear_tail_offset":  (992.0,  1770.0),
    "root_chord":        (1431.0, 2700.0),
    "tail_root_chord":   (800.0,  1200.0),
}

FLIGHT_BOUNDS = {
    "velocity_magnitude": (17.15, 171.5),
    "alpha":              (-8.0,   10.0),
    "altitude_m":         (0.0, 10000.0),
}

BOUNDS = {**PARAM_BOUNDS, **FLIGHT_BOUNDS}

DEFAULT_FLIGHT = {
    "velocity_magnitude": 50.0,   # m/s — cruise speed
    "alpha":               4.0,   # deg — design angle of attack
    "altitude_m":        500.0,   # m
}

# STD fractions for Gaussian sampling (fraction of range per parameter)
STD_FRACTIONS = {
    "dihedral_angle":    0.10,
    "max_wing_blend":    0.10,
    "inlet_angle_1":     0.10,
    "inlet_angle_2":     0.10,
    "wing_position":     0.10,
    "rear_point_x":      0.08,
    "inlet_location":    0.10,
    "naca_code":         0.15,
    "fore_top_angle":    0.10,
    "aft_top_angle":     0.10,
    "top_height_aft":    0.10,
    "bottom_height_aft": 0.10,
    "wing_span":         0.08,
    "rear_tail_offset":  0.10,
    "root_chord":        0.08,
    "tail_root_chord":   0.10,
}


# ── helpers ────────────────────────────────────────────────────────────────────

def save_design_json(path: str, params: dict) -> str:
    """Write design params to JSON; return path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(params, f, indent=2)
    return path


def gaussian_sampling_cca(mean_params: dict, std_scale: float = 1.0) -> dict:
    """Gaussian-sample a new CCA design around LLM-proposed mean values."""
    sampled = {}
    for key in GEO_KEYS:
        lo, hi = PARAM_BOUNDS[key]
        mean = float(mean_params.get(key, (lo + hi) / 2))
        std = (hi - lo) * STD_FRACTIONS.get(key, 0.10) * std_scale
        sampled[key] = float(np.clip(np.random.normal(mean, std), lo, hi))
    for key in FLIGHT_KEYS:
        if key in mean_params:
            lo, hi = FLIGHT_BOUNDS[key]
            mean = float(mean_params[key])
            std = (hi - lo) * 0.05 * std_scale
            sampled[key] = float(np.clip(np.random.normal(mean, std), lo, hi))
        else:
            sampled[key] = DEFAULT_FLIGHT[key]
    return sampled


def gaussian_cca(params: dict, out_dir: str = "./output", name: str = "design",
                 std_scale: float = 1.0) -> str:
    """Gaussian-sample around LLM-proposed means, save JSON, return path."""
    os.makedirs(out_dir, exist_ok=True)
    sampled = gaussian_sampling_cca(params, std_scale=std_scale)
    sampled["name"] = params.get("name", name)
    path = os.path.join(out_dir, f"{name}.json")
    return save_design_json(path, sampled)


def run_action_cca(action: str, **kwargs) -> str:
    if action in ("gaussian", "gaussain"):
        return gaussian_cca(**kwargs)
    raise ValueError(f"Unknown CCA action: {action}")
