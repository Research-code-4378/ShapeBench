"""
Generate CCA drone surface meshes from parameter JSON files using nTop.

For each parameter_sample_N.json in --input_dir, calls run_design.py (sibling)
and writes the generated STL to --output_dir/design_N/design_N.stl.

Usage:
    python generate_meshes.py [--ntop_file FILE] [--input_dir DIR] [--output_dir DIR]

    --ntop_file FILE  Path to the .ntop design file
                      (default: ../data_generation/ntop/CCA_dataset_generation_fixed.ntop)
    --input_dir  DIR  Folder containing parameter_sample_*.json files
                      (default: ./parameter_samples)
    --output_dir DIR  Root for design_N/ output folders
                      (default: ./surface_meshes)
"""

import argparse
import sys
import subprocess
from pathlib import Path

_DEFAULT_NTOP = Path(__file__).resolve().parents[1] / "data_generation" / "ntop" / "CCA_dataset_generation_fixed.ntop"
_RUN_DESIGN = Path(__file__).parent / "run_design.py"


def get_param_files(input_dir: Path) -> list[Path]:
    files = list(input_dir.glob("parameter_sample_*.json"))
    files.sort(key=lambda p: int(p.stem.split("_")[-1]))
    return files


def generate_meshes(ntop_file: Path, input_dir: Path, output_dir: Path):
    if not _RUN_DESIGN.exists():
        sys.exit(f"Error: run_design.py not found at {_RUN_DESIGN}")
    if not ntop_file.exists():
        sys.exit(f"Error: nTop file not found: {ntop_file}")
    if not input_dir.exists():
        sys.exit(f"Error: --input_dir not found: {input_dir}")

    param_files = get_param_files(input_dir)
    if not param_files:
        sys.exit(f"Error: no parameter_sample_*.json files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"nTop file  : {ntop_file}")
    print(f"Input dir  : {input_dir}")
    print(f"Output dir : {output_dir}")
    print(f"Designs    : {len(param_files)}")
    print()

    success = fail = 0
    for param_file in param_files:
        idx = int(param_file.stem.split("_")[-1])
        design_out = output_dir / f"design_{idx}"

        print(f"{'='*60}")
        print(f"[{idx}/{len(param_files)}] {param_file.name}")
        print(f"{'='*60}")

        result = subprocess.run(
            [sys.executable, str(_RUN_DESIGN), str(param_file), str(ntop_file), str(design_out)]
        )
        if result.returncode == 0:
            success += 1
        else:
            fail += 1
            print(f"[FAIL] design_{idx} failed")

    print(f"\n{'='*60}")
    print(f"Batch complete: {success} succeeded, {fail} failed")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Batch nTop mesh generation for CCA designs.")
    parser.add_argument("--ntop_file",  type=Path, default=_DEFAULT_NTOP,
                        help="Path to .ntop design file")
    parser.add_argument("--input_dir",  type=Path, default=Path("parameter_samples"),
                        help="Folder with parameter_sample_*.json (default: ./parameter_samples)")
    parser.add_argument("--output_dir", type=Path, default=Path("surface_meshes"),
                        help="Root for design_N/ output (default: ./surface_meshes)")
    args = parser.parse_args()
    generate_meshes(args.ntop_file, args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
