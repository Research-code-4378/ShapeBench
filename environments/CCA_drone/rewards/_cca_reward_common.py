"""
Shared helpers for CCA Drone reward functions.
"""
import json
import math
import os

# ── constants ──────────────────────────────────────────────────────────────────

FAIL_REWARD = -5.0
CD_MIN      = 0.010    # floor for primary L/D rewards
CD_MIN_SOFT = 0.0075   # floor for remaining / secondary rewards

ALPHA_LO_DEFAULT   = -5.0
ALPHA_HI_DEFAULT   = 15.0
BISECT_ITERS_DEFAULT = 8


# ── CD floor ───────────────────────────────────────────────────────────────────

def cd_floor(cd: float, threshold: float = CD_MIN) -> float:
    """Floor CD at threshold — prevents unrealistically low CD while
    keeping a valid gradient signal (optimizer sees clamped value, not NaN)."""
    if cd < threshold:
        return threshold
    return cd


# ── I/O helpers ────────────────────────────────────────────────────────────────

def save_reward_json(case_dir: str, data: dict) -> None:
    os.makedirs(case_dir, exist_ok=True)
    with open(os.path.join(case_dir, "reward.json"), "w") as f:
        json.dump(data, f, indent=2)


# ── weighted mean ──────────────────────────────────────────────────────────────

def weighted_mean(values, weights) -> float:
    total_w = sum(weights)
    if total_w == 0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / total_w


# ── multi-flight-condition evaluation ─────────────────────────────────────────

def _run_with_flight(run_sim, design_path: str, case_dir: str,
                     velocity: float, altitude_m: float, alpha_deg: float,
                     tag: str = "") -> dict:
    """
    Run one surrogate evaluation at a specific flight condition.

    Reads the design JSON, overrides velocity / alpha / altitude_m, writes a
    copy to case_dir/<tag>/, and calls run_sim.  Returns the raw result dict.
    """
    sub_dir = os.path.join(case_dir, tag) if tag else case_dir
    os.makedirs(sub_dir, exist_ok=True)

    with open(design_path) as f:
        params = json.load(f)

    params["velocity_magnitude"] = float(velocity)
    params["alpha"]              = float(alpha_deg)
    params["altitude_m"]         = float(altitude_m)

    new_path = os.path.join(sub_dir, "design.json")
    with open(new_path, "w") as f:
        json.dump(params, f, indent=2)

    return run_sim(new_path, sub_dir)


# ── alpha bisection for target CL ─────────────────────────────────────────────

def solve_alpha_for_cl(
    run_sim,
    design_path: str,
    case_dir: str,
    cl_target: float,
    velocity: float = 50.0,
    altitude_m: float = 500.0,
    bisect_iters: int = BISECT_ITERS_DEFAULT,
    alpha_lo: float = ALPHA_LO_DEFAULT,
    alpha_hi: float = ALPHA_HI_DEFAULT,
    tag: str = "",
) -> tuple:
    """
    Bisect angle of attack to match cl_target.

    Returns (alpha_mid, last_raw_result).
    """
    lo, hi = float(alpha_lo), float(alpha_hi)
    result_last = None

    for i in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        sub_tag = f"{tag}_b{i}" if tag else f"b{i}"
        result_last = _run_with_flight(
            run_sim, design_path, case_dir,
            velocity=velocity, altitude_m=altitude_m, alpha_deg=mid,
            tag=sub_tag,
        )
        cl = float(result_last.get("CL", 0.0))
        if cl < cl_target:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi), result_last
