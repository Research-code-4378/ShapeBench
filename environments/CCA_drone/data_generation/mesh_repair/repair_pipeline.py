"""
Full mesh repair pipeline.

Stage 1 — LOCAL REPAIR  (local_mesh_repair.py)
    Fixes holes, self-intersections, degenerate faces, disconnected parts and
    small tunnels so the raw STL is a valid closed orientable surface before
    decimation.  The base geometry is NOT discarded.

Stage 2 — QEM DECIMATION to each target face count
    Quadric Error Metric decimation PRESERVES the original surface while
    reducing triangle count.  Unlike voxel/remesh based approaches (rebuildMesh,
    mm.remesh) it never resurfaces from scratch — it only collapses edges while
    minimising geometric deviation from the original surface.

    Why decimation is correct here
    ───────────────────────────────
    • The input (mesh_standard_CCA.stl) is a high-quality base mesh.
    • A grid convergence study needs multiple resolutions of THE SAME geometry;
      any algorithm that regenerates the surface (voxel rebuild, isotropic
      remesh) produces a different geometry at each resolution — defeating the
      purpose of convergence testing.
    • Decimation gives a strict sub-set guarantee: the coarser mesh is a
      topologically simplified version of the fine mesh, approximating the
      same surface within a controlled error bound.

    CFD-critical parameters
    ───────────────────────
    criticalTriAspectRatio = 50
        MeshLib rejects any edge collapse whose result would create a triangle
        with aspect ratio > 50.  The default (no limit, ~1e8) allows sliver
        triangles; even ratio > 100 produces bad boundary-layer prisms in the
        volume mesh and causes solver divergence.  50 is the practical upper
        bound for well-conditioned CFD surface meshes.

    maxError ∝ target_edge_len × 0.05
        Geometric error budget per collapse, scaled with the target edge
        length so coarser targets allow proportionally more simplification
        while finer targets stay tight.  Fixed error budgets (e.g., 71 mm)
        incorrectly allow large feature erosion at fine resolutions.

    optimizeVertexPos = True
        Moves the new vertex after each collapse to the QEM-optimal position
        instead of snapping to one of the two collapsed endpoints.  Reduces
        both geometric error and worst-case aspect ratio near curved surfaces.

    Conditional SI fix (post-decimation)
        QEM can introduce self-intersections in tight concave regions when
        only a few collapses are made (target ≈ base resolution).  Only runs
        when SI > 0 — zero-cost no-op on already-clean meshes.

    Surface relaxation (mm.relax, 5 iterations, force=0.3)
        Laplacian smoothing that moves vertices toward neighbour centroids
        while keeping face count and topology identical.  Improves triangle
        aspect ratios and valence uniformity at ALL resolutions; critical at
        high resolution where decimation does little reshaping.

    Post-decimation fixMeshDegeneracies
        Cleans any residual near-zero-area triangles that pass the aspect-
        ratio guard (can occur at surface boundaries/features).  Tolerance
        is proportional to target edge length so it is never over-aggressive.

Output structure
────────────────
<output_dir>/
├── <stem>_local_repaired.stl      after Stage 1
├── design_<label>/
│   ├── <stem>_<label>.stl         after Stage 2 (decimated)
│   └── params.json
└── ...

Usage
─────
    python repair_pipeline.py mesh_standard_CCA.stl [output_dir] [options]

    python repair_pipeline.py mesh_standard_CCA.stl ./repaired
    python repair_pipeline.py mesh_standard_CCA.stl ./repaired --labels 180k 223k
    python repair_pipeline.py mesh_standard_CCA.stl ./repaired --velocity 170.15
"""

import argparse
import json
import math
import sys
from pathlib import Path

from meshlib import mrmeshpy as mm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ntop_utils"))
from local_mesh_repair import local_repair, fix_self_intersections

# ── Resolution table ──────────────────────────────────────────────────────────
# Keys   : human-readable label
# Values : target face count
#
# No geometry-specific calibration needed — decimation targets faces directly.
# Add or change any entry to suit a different geometry or study.
RESOLUTIONS = {
    "80k":   80_000,
    "100k":  100_000,
    "120k":  120_000,
    "150k":  150_000,
    "200k":  200_000,
    "224k":  224_000,
    "93k":   93_270,
    "152k":  152_108,
    "180k":  179_704,
    "223k":  222_756,
    "274k":  274_472,
    "391k":  391_042,
    "500k":  500_000,
    "700k":  700_000,
    "800k":  800_000,
    "900k":  900_000,
    "1600k": 1_600_000,
}

BASE_TRI = 93_270
BASE_BL  = 0.0001   # metres — BL first-layer thickness at 93 k


# ── Decimation ────────────────────────────────────────────────────────────────

def decimate_to_target(mesh: mm.Mesh, target_faces: int) -> mm.Mesh:
    """
    QEM-decimate *mesh* to approximately *target_faces* triangles.

    The function operates on a copy so the caller's mesh is unchanged; each
    resolution is decimated from the same locally-repaired base mesh.

    Parameters
    ----------
    mesh         : locally-repaired source mesh (not modified).
    target_faces : desired output face count.

    Returns
    -------
    A new mm.Mesh decimated to ≈ target_faces with CFD-appropriate quality.
    """
    # Work on a copy so the caller's repaired mesh stays intact for the
    # next resolution pass.
    result = mm.Mesh(mesh)

    current_faces = result.topology.numValidFaces()
    if current_faces <= target_faces:
        print(f"    already at {current_faces:,} faces (target {target_faces:,}) — skipping")
        return result

    area = result.area()  # mm²
    target_edge_len = math.sqrt(4.0 * area / (math.sqrt(3.0) * target_faces))
    print(f"    target_edge={target_edge_len:.3f} mm  area={area/1e6:.4f} m²")

    settings = mm.DecimateSettings()

    # Stop condition: reduce to target
    settings.maxDeletedFaces = current_faces - target_faces

    # Geometric error budget: 5 % of the target edge length.
    # Scales correctly — coarser targets allow more simplification.
    settings.maxError = target_edge_len * 0.05

    # THE critical CFD parameter: reject any collapse that creates a triangle
    # with aspect ratio > 50.  Default in MeshLib is effectively unlimited.
    settings.criticalTriAspectRatio = 50.0

    # Move new vertex to QEM-optimal position (not just one of the endpoints).
    settings.optimizeVertexPos = True

    # Collapse any edge shorter than 0.5 % of target edge length
    # (eliminates near-zero-length slivers).
    settings.tinyEdgeLength = target_edge_len * 0.005

    # Compact topology indices after decimation.
    settings.packMesh = True

    mm.decimateMesh(result, settings)

    actual = result.topology.numValidFaces()
    print(f"    after decimate: {actual:,} faces  (target {target_faces:,})")

    # Conditional SI fix — QEM can introduce self-intersections in tight concave
    # regions when only a small number of edge collapses are made (e.g. target ≈
    # base resolution).  Cut-and-fill surgically repairs only the affected faces.
    si_count = mm.SelfIntersections.getFaces(result).count()
    if si_count > 0:
        print(f"    fixing {si_count} residual SI faces …")
        fix_self_intersections(result, result.averageEdgeLength())
        si_after = mm.SelfIntersections.getFaces(result).count()
        print(f"    SI after fix: {si_after}")

    # Surface relaxation — Laplacian smoothing that keeps face count and topology
    # identical but moves vertices toward neighbour centroids, improving triangle
    # aspect ratios and valence uniformity.  Critical at high resolution where
    # decimation does little reshaping; the base STL's irregular triangulation
    # would otherwise be passed directly to the CFD volume mesher.
    relax_p = mm.MeshRelaxParams()
    relax_p.iterations = 5
    relax_p.force = 0.3
    mm.relax(result, relax_p)
    print(f"    after relax: avg_edge={result.averageEdgeLength():.3f} mm  "
          f"faces={result.topology.numValidFaces():,}")

    # Post-decimation degeneracy cleanup: catches any near-zero-area triangle
    # that slipped through the aspect-ratio guard (common at feature boundaries).
    degen = mm.FixMeshDegeneraciesParams()
    degen.maxDeviation       = target_edge_len * 0.01   # 1 % of edge length
    degen.tinyEdgeLength     = target_edge_len * 0.005
    degen.criticalTriAspectRatio = 500  # clean up anything AR > 500 post-decimate
    mm.fixMeshDegeneracies(result, degen)

    return result


# ── Params writer ─────────────────────────────────────────────────────────────

def write_params(folder: Path, job_name: str, face_count: int,
                 velocity: float = 240.1, alpha: float = 5.0, beta: float = 0.0,
                 max_steps: int = 3500, use_wall_function: bool = False):
    bl = BASE_BL * (BASE_TRI / face_count)
    params = {
        "job_name": job_name,
        "length_unit": "mm",
        "max_steps": max_steps,
        "use_wall_function": use_wall_function,
        "volume_mesh_params": {
            "boundary_layer_growth_rate": 1.2,
            "boundary_layer_first_layer_thickness": round(bl, 8),
        },
        "velocity_magnitude": velocity,
        "alpha": alpha,
        "beta": beta,
        "altitude_m": 0.0,
        "reference_geometry": {"moment_center": [0.0, 0.0, 0.0], "moment_length": 1.0, "area": 1.0},
        "sweep_schema": {"variable": "alpha", "values": [alpha], "unit": "fl.u.deg"},
    }
    (folder / "params.json").write_text(json.dumps(params, indent=2))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Local repair → QEM decimation to each target resolution."
    )
    parser.add_argument("input", help="Path to raw input STL (e.g. mesh_standard_CCA.stl).")
    parser.add_argument(
        "output_dir", nargs="?", default=None,
        help="Output directory (default: <stem>_pipeline/ next to input).",
    )
    parser.add_argument(
        "--labels", nargs="+", default=None,
        help=f"Labels to generate. Available: {list(RESOLUTIONS)}",
    )
    parser.add_argument(
        "--skip-local-base", action="store_true",
        help="Skip the initial local repair step (use raw STL as-is).",
    )
    parser.add_argument(
        "--no-params", action="store_true",
        help="Do not write params.json files.",
    )
    parser.add_argument(
        "--velocity", type=float, default=240.1,
        help="velocity_magnitude for params.json in m/s (default 240.1, Mach 0.7).",
    )
    parser.add_argument(
        "--alpha", type=float, default=5.0,
        help="Angle of attack for params.json in degrees (default 5).",
    )
    parser.add_argument(
        "--use-wall-function", action="store_true", default=False,
        help="Set use_wall_function=true in params.json (default false).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: input not found — {input_path}")

    output_dir = (
        Path(args.output_dir) if args.output_dir
        else input_path.parent / f"{input_path.stem}_pipeline"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    labels = args.labels or list(RESOLUTIONS.keys())
    invalid = [l for l in labels if l not in RESOLUTIONS]
    if invalid:
        sys.exit(f"Unknown labels: {invalid}. Available: {list(RESOLUTIONS)}")
    resolutions = {l: RESOLUTIONS[l] for l in labels}

    print(f"\n{'='*60}")
    print(f"Input        : {input_path}")
    print(f"Output       : {output_dir}")
    print(f"Resolutions  : {list(resolutions.keys())}")
    print(f"Velocity     : {args.velocity} m/s")
    print(f"Alpha        : {args.alpha} deg")
    print(f"{'='*60}\n")

    # ── Stage 1: local repair ─────────────────────────────────────────────────
    print("Loading base mesh …")
    mesh = mm.loadMesh(str(input_path))
    print(f"  {mesh.topology.numValidFaces():,} faces")

    local_repaired_path = output_dir / f"{stem}_local_repaired.stl"

    if not args.skip_local_base:
        print("\n[Stage 1] Local repair")
        tol = mesh.computeBoundingBox().diagonal() * 2.5e-3
        print(f"  tolerance = {tol:.2f} mm")
        mesh = local_repair(mesh, tol)
        mm.saveMesh(mesh, str(local_repaired_path))
        print(f"  → {mesh.topology.numValidFaces():,} faces  saved: {local_repaired_path.name}")
    else:
        mm.saveMesh(mesh, str(local_repaired_path))
        print("[Stage 1] Skipped — raw mesh saved as placeholder")

    holes  = len(mesh.topology.findHoleRepresentiveEdges())
    si     = mm.SelfIntersections.getFaces(mesh).count()
    closed = mesh.topology.isClosed()
    print(f"  Quality: closed={closed}  holes={holes}  SI_faces={si}")

    if not closed or holes > 0:
        print("  WARNING: mesh is not closed after local repair — "
              "decimation may produce open boundaries.")

    # ── Stage 2: QEM decimation per resolution ────────────────────────────────
    print()
    for label, target_faces in resolutions.items():
        print(f"{'─'*60}")
        print(f"[Stage 2] Decimate → {label}  (target {target_faces:,} faces)")

        decimated    = decimate_to_target(mesh, target_faces)
        actual_faces = decimated.topology.numValidFaces()

        # Quality check
        holes_d  = len(decimated.topology.findHoleRepresentiveEdges())
        si_d     = mm.SelfIntersections.getFaces(decimated).count()
        closed_d = decimated.topology.isClosed()
        print(f"  Quality: closed={closed_d}  holes={holes_d}  SI_faces={si_d}  "
              f"faces={actual_faces:,}")

        design_folder = output_dir / f"design_{stem}_{label}"
        design_folder.mkdir(exist_ok=True)
        out_stl = design_folder / f"{stem}_{label}.stl"
        mm.saveMesh(decimated, str(out_stl))
        print(f"  Saved : {design_folder.name}/{out_stl.name}")

        if not args.no_params:
            job_name = f"{stem}_{label}".replace(" ", "_")
            write_params(design_folder, job_name, actual_faces,
                         velocity=args.velocity, alpha=args.alpha,
                         use_wall_function=args.use_wall_function)
            bl = BASE_BL * (BASE_TRI / actual_faces)
            print(f"  Params: BL={bl:.8f} m  vel={args.velocity} m/s  wall_fn={args.use_wall_function}")

    print(f"\n{'='*60}")
    print("Pipeline complete.")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
