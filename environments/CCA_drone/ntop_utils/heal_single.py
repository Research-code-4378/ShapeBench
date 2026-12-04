"""
Single-node local mesh repair for CCA surface meshes.

For each design_N/design_N.stl found in --input_dir, runs MeshLib local repair
and writes the result to --output_dir/case_N/design_N.stl.

Usage:
    python heal_single.py [--input_dir DIR] [--output_dir DIR] [--workers N] [--resume]

    --input_dir DIR   Root directory of design_N/design_N.stl files
                      (default: ./surface_meshes)
    --output_dir DIR  Root for case_N/design_N.stl output
                      (default: ./cases)
    --workers N       Parallel worker processes (default: cpu_count)
    --resume          Skip designs whose output STL already exists
"""

import argparse
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Use local copy of local_mesh_repair so ntop_utils is self-contained
sys.path.insert(0, str(Path(__file__).parent))
from local_mesh_repair import local_repair

from meshlib import mrmeshpy as mm


def heal_one(design_dir: Path, cases_dir: Path, resume: bool) -> tuple[str, bool, str]:
    name = design_dir.name               # "design_N"
    idx  = name.split("_", 1)[1]         # "N"
    stl_in  = design_dir / f"{name}.stl"
    case_out = cases_dir / f"case_{idx}"
    stl_out  = case_out / f"{name}.stl"

    if not stl_in.exists():
        return name, False, f"input not found: {stl_in}"
    if resume and stl_out.exists():
        return name, True, "skipped (already exists)"

    try:
        case_out.mkdir(parents=True, exist_ok=True)
        mesh = mm.loadMesh(str(stl_in))
        tol  = mesh.computeBoundingBox().diagonal() * 2.5e-3
        mesh = local_repair(mesh, tol)
        mm.saveMesh(mesh, str(stl_out))
        return name, True, f"{mesh.topology.numValidFaces():,} faces → {stl_out}"
    except Exception:
        return name, False, traceback.format_exc().strip().splitlines()[-1]


def main():
    parser = argparse.ArgumentParser(description="Single-node batch mesh repair for CCA designs.")
    parser.add_argument("--input_dir",  type=Path, default=Path("surface_meshes"),
                        help="Root dir of design_N/design_N.stl (default: ./surface_meshes)")
    parser.add_argument("--output_dir", type=Path, default=Path("cases"),
                        help="Root for case_N/design_N.stl output (default: ./cases)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel worker processes (default: cpu_count)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip designs whose output STL already exists")
    args = parser.parse_args()

    meshes_dir = args.input_dir
    cases_dir  = args.output_dir

    if not meshes_dir.exists():
        sys.exit(f"Error: --input_dir not found: {meshes_dir}")

    all_dirs = sorted(
        [d for d in meshes_dir.iterdir() if d.is_dir() and "_" in d.name],
        key=lambda p: int(p.name.split("_", 1)[1]),
    )
    total  = len(all_dirs)
    done   = 0
    errors = []

    print(f"Input  : {meshes_dir}")
    print(f"Output : {cases_dir}")
    print(f"Designs: {total}")
    print(f"Workers: {args.workers or 'auto'}")
    print(f"Resume : {args.resume}")
    print()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(heal_one, d, cases_dir, args.resume): d.name for d in all_dirs}
        for fut in as_completed(futures):
            name, ok, msg = fut.result()
            done += 1
            print(f"[{done:4d}/{total}] {'OK ' if ok else 'ERR'}  {name}: {msg}", flush=True)
            if not ok:
                errors.append((name, msg))

    print(f"\n{'='*60}")
    print(f"{total - len(errors)}/{total} succeeded")
    if errors:
        print(f"Failures ({len(errors)}):")
        for name, msg in errors:
            print(f"  {name}: {msg}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
