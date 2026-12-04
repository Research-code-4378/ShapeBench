"""Write Flow360 params_<k>.json files (run_sweep.py schema) for every healed case.

Flight conditions are Latin-hypercube samples over FLIGHT_BOUNDS in
design_actions.py (velocity 17.15-171.5 m/s, alpha -8..10 deg, altitude 0-10 km,
paper Table 9). Solver settings follow paper App. C.8 (BL growth 1.2, first layer
17.87 um, 3500 steps) with S_ref = 1 m^2, the normalisation of the COCOANet data.

Usage:
    python generate_flight_params.py <cases_dir> [--per_case 10] [--seed 42]

<cases_dir> holds case_N/design_N.stl (output of ntop_utils/heal_single.py).
"""

import argparse
import importlib.util
import json
from pathlib import Path

from scipy.stats import qmc

_spec = importlib.util.spec_from_file_location(
    "design_actions", Path(__file__).resolve().parents[2] / "design_actions.py")
design_actions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(design_actions)

FLIGHT_KEYS = ["velocity_magnitude", "alpha", "altitude_m"]
FIRST_LAYER_M = 1.78684e-05
MAX_STEPS = 3500


def case_params(job_name: str, velocity: float, alpha: float, altitude: float) -> dict:
    return {
        "job_name": job_name,
        "length_unit": "mm",
        "max_steps": MAX_STEPS,
        "use_wall_function": True,
        "volume_mesh_params": {"boundary_layer_growth_rate": 1.2,
                               "boundary_layer_first_layer_thickness": FIRST_LAYER_M},
        "velocity_magnitude": velocity,
        "alpha": alpha,
        "beta": 0.0,
        "altitude_m": altitude,
        "reference_geometry": {"moment_center": [0.0, 0.0, 0.0], "moment_length": 1.0, "area": 1.0},
        "sweep_schema": {"variable": "alpha", "values": [alpha], "unit": "fl.u.deg"},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases_dir", type=Path)
    ap.add_argument("--per_case", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cases = sorted((p for p in args.cases_dir.glob("case_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[1]))
    if not cases:
        raise SystemExit(f"no case_* folders in {args.cases_dir}")

    lo = [design_actions.FLIGHT_BOUNDS[k][0] for k in FLIGHT_KEYS]
    hi = [design_actions.FLIGHT_BOUNDS[k][1] for k in FLIGHT_KEYS]
    samples = qmc.scale(qmc.LatinHypercube(d=3, seed=args.seed).random(len(cases) * args.per_case), lo, hi)

    for i, case in enumerate(cases):
        for k in range(args.per_case):
            v, a, h = (float(x) for x in samples[i * args.per_case + k])
            out = case / f"params_{k + 1}.json"
            out.write_text(json.dumps(case_params(f"{case.name}_run{k + 1}", v, a, h), indent=2))
    print(f"wrote {len(cases) * args.per_case} params files for {len(cases)} cases")


if __name__ == "__main__":
    main()
