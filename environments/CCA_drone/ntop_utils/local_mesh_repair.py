"""
Local Mesh Repair Script using MeshLib SDK.

Replicates MeshInspector's "Local Repair" with these 5 checks enabled:
  1. Disconnected Parts  (min area 0.2%)
  2. Holes               (smooth boundary, min-area metric, avg edge length)
  3. Self-Intersections   (cut-and-fill, relax=2, expand=2, touches=true)
  4. Zero-Area Triangles  (aspect ratio 1e3, edge length 1% of tolerance)
  5. Small Tunnels        (max length 0.01mm, build co-loops)

Flipped Normals is intentionally skipped (unchecked in GUI defaults).

Usage:
    python local_mesh_repair.py input.stl --resolution 109.75 -o repaired.stl
"""

import argparse
import sys
from pathlib import Path
from meshlib import mrmeshpy as mm


# ── 1. Disconnected Parts ────────────────────────────────────────────────────
def remove_small_components(mesh: mm.Mesh, min_area_ratio: float = 0.002):
    """Remove components whose area is below *min_area_ratio* of total mesh area."""
    large = mm.MeshComponents.getLargeByAreaComponents(
        mesh, min_area_ratio * mesh.area(), None
    )
    mesh.deleteFaces(mesh.topology.getValidFaces() - large)


# ── 2. Holes ─────────────────────────────────────────────────────────────────
def fill_holes(mesh: mm.Mesh, max_perimeter: float):
    """Fill holes smaller than *max_perimeter* with smooth-boundary triangulation."""
    mesh.deleteFaces(mm.findHoleComplicatingFaces(mesh))
    hole_edges = mesh.topology.findHoleRepresentiveEdges()
    small_holes = [e for e in hole_edges if mesh.holePerimeter(e) < max_perimeter]

    settings = mm.FillHoleNicelySettings()
    settings.triangulateParams.metric = mm.getMinAreaMetric(mesh)
    settings.triangulateParams.multipleEdgesResolveMode = (
        mm.FillHoleParams.MultipleEdgesResolveMode.Strong
    )
    settings.triangulateParams.smoothBd = True                      # Smooth Boundary ✓
    settings.subdivideSettings.maxEdgeLen = mesh.averageEdgeLength() # Avg. edge length
    settings.triangulateOnly = False
    settings.smoothCurvature = False                                 # Smooth Curvature ✗
    settings.smoothSettings.naturalSmooth = False
    settings.subdivideSettings.maxEdgeSplits = 20000                 # Max Polygon Subdivision
    settings.smoothSettings.edgeWeights = mm.EdgeWeights.Cotan
    settings.smoothSettings.vmass = mm.VertexMass.NeiArea

    for edge in small_holes:
        mm.fillHoleNicely(mesh, edge, settings)


# ── 3. Self-Intersections ────────────────────────────────────────────────────
def fix_self_intersections(mesh: mm.Mesh, avg_edge_len: float):
    """
    Fix self-intersections via cut-and-fill.

    maxExpand controls how many triangle rings are removed around each SI face
    before re-triangulation.  A large expand on a mostly-clean mesh creates
    visible flat "dent" patches on curved surfaces — the cut region is filled
    with flat geometry that doesn't follow the original curvature.

    Strategy: keep expand small (2–4 rings) so the repair is surgical.
    The prior expand formula (bbox_diag * 0.005 / avg_edge ≈ 7 rings at fine
    resolution) was designed for heavily damaged meshes; it over-cuts clean
    meshes that only have a few isolated SI faces.
    """
    bbox_diag = mesh.computeBoundingBox().diagonal()
    # Small physical region: 0.001 × diagonal (≈ 14 mm for CCA).
    # Dividing by avg_edge gives ring count: ~1–3 rings for typical resolutions.
    physical_region = bbox_diag * 0.001
    expand = int(max(1, min(4, round(physical_region / max(avg_edge_len, 1e-9)))))
    params = mm.SelfIntersections.Settings()
    params.method = mm.SelfIntersections.Settings.Method.CutAndFill
    params.relaxIterations = 2
    params.maxExpand = expand
    params.touchIsIntersection = True
    mm.SelfIntersections.fix(mesh, params)


# ── 4. Zero-Area Triangles ───────────────────────────────────────────────────
def fix_zero_area_triangles(mesh: mm.Mesh, tolerance: float, force: bool):
    """
    Remove degenerate faces (aspect ratio ≥ 1e3).

    Both tinyEdgeLength and maxDeviation scale with avg_edge so that fine
    meshes (small avg_edge) are treated proportionally — a fixed physical
    tolerance would collapse a growing fraction of edges as resolution
    increases, causing disproportionate face loss on finer meshes.
    """
    mm.fixMultipleEdges(mesh)
    avg_edge = mesh.averageEdgeLength()
    # Scale with avg_edge: 1% for tiny edges, 10% for max deviation
    tiny = avg_edge * 0.01
    params = mm.FixMeshDegeneraciesParams()
    params.maxDeviation = avg_edge * 0.1
    params.tinyEdgeLength = tiny
    params.criticalTriAspectRatio = 1e3               # Aspect ratio threshold
    params.mode = mm.FixMeshDegeneraciesParams.Mode.Remesh
    if force:
        params.mode = mm.FixMeshDegeneraciesParams.Mode.RemeshPatch
    mm.fixMeshDegeneracies(mesh, params)


# ── 5. Small Tunnels ─────────────────────────────────────────────────────────
def fix_small_tunnels(mesh: mm.Mesh, tolerance: float):
    """
    Detect tunnels and fill the resulting holes.
    maxTunnelLength scales with mesh resolution (tolerance) so that fine meshes
    (small average edge length) still catch tunnels that span multiple edges.
    Rule: max tunnel = 2× tolerance (same units as mesh).
    """
    settings = mm.DetectTunnelSettings()
    settings.maxTunnelLength = 2.0 * tolerance
    tunnels = mm.detectTunnelFaces(mesh, settings)

    mm.expand(mesh.topology, tunnels)
    mesh.deleteFaces(tunnels)

    for edge in mesh.topology.findHoleRepresentiveEdges():
        lf = mesh.topology.left(edge)
        rf = mesh.topology.right(edge)
        if (lf.valid() and tunnels.test(lf)) or (rf.valid() and tunnels.test(rf)):
            mm.fillHole(mesh, edge)


# ── Unite large components (post-repair merge) ───────────────────────────────
def unite_large_components(mesh: mm.Mesh, min_area_ratio: float = 0.002) -> mm.Mesh:
    """Boolean-merge remaining large components after small ones are removed."""
    remove_small_components(mesh, min_area_ratio)
    all_comps = mm.MeshComponents.getAllComponents(mesh)
    meshes = []
    ptrs = mm.vectorConstMeshPtr()
    ptrs.resize(len(all_comps))
    for i, comp in enumerate(all_comps):
        m = mm.Mesh()
        m.addMeshPart(mm.MeshPart(mesh, comp))
        meshes.append(m)
        ptrs[i] = m
    params = mm.UniteManyMeshesParams()
    params.fixDegenerations = True
    params.maxAllowedError = mesh.computeBoundingBox().diagonal() * 1e-4
    params.nestedComponentsMode = mm.NestedComponenetsMode.Merge
    params.mergeOnFail = True
    return mm.uniteManyMeshes(ptrs, params)


# ── Full local repair pipeline ────────────────────────────────────────────────
def local_repair(mesh: mm.Mesh, tolerance: float, force: bool = False) -> mm.Mesh:
    """
    Run the 5-step local repair matching MeshInspector defaults.

    Parameters
    ----------
    mesh : mm.Mesh       – Input mesh (modified in place where possible).
    tolerance : float     – Repair resolution in the same units as the mesh.
    force : bool          – Use aggressive RemeshPatch mode for degeneracies.

    Returns
    -------
    mm.Mesh – The repaired mesh.
    """
    mm.MeshBuilder.uniteCloseVertices(mesh, 0.0, True)
    mm.duplicateMultiHoleVertices(mesh)

    diag = mesh.computeBoundingBox().diagonal()
    max_hole_perimeter = diag / 3.0
    avg_edge = mesh.averageEdgeLength()

    remove_small_components(mesh)                              # 1 – Disconnected Parts
    fill_holes(mesh, max_hole_perimeter)                       # 2 – Holes
    fix_small_tunnels(mesh, tolerance)                         # 5 – Small Tunnels
    fix_self_intersections(mesh, avg_edge)                     # 3 – Self-Intersections
    mesh = unite_large_components(mesh)                        #     merge components
    fix_zero_area_triangles(mesh, tolerance, force)            # 4 – Zero-Area Triangles

    return mesh


# ── CLI entry point ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Local mesh repair using MeshLib (mirrors MeshInspector defaults)."
    )
    parser.add_argument("input", help="Path to the input STL file.")
    parser.add_argument(
        "--resolution", "-r", type=float, default=None,
        help="Repair resolution / tolerance (mesh units). "
             "Defaults to bounding-box diagonal × 0.0025 if omitted.",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output STL path. Defaults to <input>_repaired.stl.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: file not found – {input_path}")

    output_path = (
        Path(args.output) if args.output
        else input_path.with_stem(input_path.stem + "_repaired")
    )

    print(f"Loading  : {input_path}")
    mesh = mm.loadMesh(str(input_path))

    tolerance = args.resolution
    if tolerance is None:
        tolerance = mesh.computeBoundingBox().diagonal() * 2.5e-3
        print(f"Resolution (auto): {tolerance:.6f}")
    else:
        print(f"Resolution       : {tolerance:.6f}")

    print("Repairing …")
    mesh = local_repair(mesh, tolerance)

    print(f"Saving   : {output_path}")
    mm.saveMesh(mesh, str(output_path))
    print("Done.")


if __name__ == "__main__":
    main()
