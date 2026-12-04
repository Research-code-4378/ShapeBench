#!/usr/bin/env python3
"""
Download Flow360 case results, extract archives, and print force/moment coefficients.

Usage:
    python scripts/download_results.py <case_id> <output_dir>

Examples:
    python scripts/download_results.py case-abc123 runs/convergance_CCA/design_CCA_60k/results
    python scripts/download_results.py case-abc123 /absolute/path/to/output
    python scripts/download_results.py case-abc123 runs/... --no-volume
"""

import argparse
import os
import tarfile
import timeit
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import flow360 as fl

load_dotenv()
fl.configure(apikey=os.getenv("flow360_api_key"))


def compute_forces(case):
    """Return (coefficients Series, actual forces/moments Series, reference dict)."""
    forces_total = case.results.total_forces.get_averages(0.1)

    density = case.params.operating_condition.thermal_state.density
    reference_velocity = (
        case.params.operating_condition.reference_velocity_magnitude
        or case.params.operating_condition.velocity_magnitude
    )
    reference_area   = case.params.reference_geometry.area
    reference_length = case.params.reference_geometry.moment_length

    dynamic_pressure = 0.5 * density * reference_velocity**2
    force_scale      = dynamic_pressure * reference_area
    moment_scale     = force_scale * reference_length

    forces_actual = {}

    force_coeffs = [
        'CL', 'CD', 'CFx', 'CFy', 'CFz',
        'CLPressure', 'CDPressure', 'CFxPressure', 'CFyPressure', 'CFzPressure',
        'CLSkinFriction', 'CDSkinFriction', 'CFxSkinFriction', 'CFySkinFriction', 'CFzSkinFriction',
    ]
    for coeff in force_coeffs:
        forces_actual[coeff.removeprefix("C")] = (forces_total[coeff] * force_scale).to(fl.u.N)

    moment_coeffs = ['CMx', 'CMxPressure', 'CMxSkinFriction',
                     'CMy', 'CMyPressure', 'CMySkinFriction',
                     'CMz', 'CMzPressure', 'CMzSkinFriction']
    for coeff in moment_coeffs:
        forces_actual[coeff.removeprefix("C")] = (forces_total[coeff] * moment_scale).to(fl.u.N * fl.u.m)

    refs = {
        "density_kg_m3":        float(density.to(fl.u.kg / fl.u.m**3).v),
        "velocity_magnitude_m_s": float(reference_velocity.to(fl.u.m / fl.u.s).v),
        "reference_area_m2":    float(reference_area.to(fl.u.m**2).v),
        "reference_length_m":   float(reference_length.to(fl.u.m).v),
        "dynamic_pressure_Pa":  float(dynamic_pressure.to(fl.u.Pa).v),
    }

    return forces_total, pd.Series(forces_actual), refs


def save_and_print_forces(case, output_dir: Path):
    forces_total, forces_actual, refs = compute_forces(case)

    print("\n" + "=" * 60)
    print("FORCE COEFFICIENTS (averaged over last 10% of steps):")
    print("=" * 60)
    print(forces_total)

    print("\n" + "=" * 60)
    print("ACTUAL FORCES (N) AND MOMENTS (N·m):")
    print("=" * 60)
    print(forces_actual)

    # --- save coefficients CSV ---
    coeff_path = output_dir / "force_coefficients.csv"
    forces_total.to_csv(coeff_path, header=["value"])
    print(f"\n  Saved: {coeff_path.relative_to(output_dir.parent.parent.parent.parent)}")

    # --- save actual forces CSV (strip units to plain floats) ---
    actual_path = output_dir / "forces_actual.csv"
    pd.Series(
        {k: float(str(v).split()[0]) for k, v in forces_actual.items()}
    ).to_csv(actual_path, header=["value_SI"])
    print(f"  Saved: {actual_path.relative_to(output_dir.parent.parent.parent.parent)}")

    # --- save full summary JSON ---
    import json
    summary = {
        "case_id":    case.id,
        "case_name":  case.name,
        "case_status": str(case.status),
        "reference":  refs,
        "force_coefficients": forces_total.to_dict(),
        "forces_N_and_moments_Nm": {
            k: float(str(v).split()[0]) for k, v in forces_actual.items()
        },
    }
    summary_path = output_dir / "forces_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"  Saved: {summary_path.relative_to(output_dir.parent.parent.parent.parent)}")


def download_case(case_id: str, output_dir: Path, surface: bool = True, volume: bool = True):
    print(f"Fetching case: {case_id}")
    case = fl.Case.from_cloud(case_id)
    print(f"  Name   : {case.name}")
    print(f"  Status : {case.status}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.iterdir()):
        resp = input(f"Directory '{output_dir}' already has content. Overwrite? [y/N] ").strip().lower()
        if resp not in ("y", "yes"):
            print("Aborted.")
            return

    print(f"\nDownloading to: {output_dir}")
    case.results.download(surface=surface, volume=volume, destination=str(output_dir), overwrite=True)

    for tar_file in output_dir.glob("*.tar.gz"):
        start = timeit.default_timer()
        print(f"Extracting: {tar_file.name}")
        extract_dir = output_dir / tar_file.stem.removesuffix(".tar")
        extract_dir.mkdir(exist_ok=True)
        with tarfile.open(tar_file, "r:gz") as tar:
            tar.extractall(path=extract_dir)
        tar_file.unlink()
        print(f"  Done in {timeit.default_timer() - start:.1f}s → {extract_dir.name}/")

    print("\nDownload complete.")
    save_and_print_forces(case, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Download Flow360 case results and print force coefficients")
    parser.add_argument("case_id",    help="Flow360 case ID (e.g. case-abc123...)")
    parser.add_argument("output_dir", help="Directory to save results into")
    parser.add_argument("--no-surface", action="store_true", help="Skip surface results")
    parser.add_argument("--no-volume",  action="store_true", help="Skip volume results")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    download_case(
        case_id=args.case_id,
        output_dir=output_dir,
        surface=not args.no_surface,
        volume=not args.no_volume,
    )


if __name__ == "__main__":
    main()
