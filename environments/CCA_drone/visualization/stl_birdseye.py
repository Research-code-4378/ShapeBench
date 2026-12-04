#!/usr/bin/env python3
"""
Bird's-eye (top-down) orthographic render of a CCA drone STL file.

Output dimensions are fixed in world-space so renders from different designs
can be directly overlaid as transparent PNGs.

Usage:
    python stl_birdseye.py <design.stl> [output.png]
                           [--xmin X] [--xmax X] [--ymin Y] [--ymax Y]
                           [--res W H] [--cmap CMAP] [--alpha A]

Defaults (world units = mm, based on CCA drone design space):
    xmin=-500   xmax=8500    (fuselage axis; nose at top, tail at bottom)
    ymin=-9500  ymax=9500    (wingspan, symmetric; left/right)
    res=1200 1200
    cmap=coolwarm   (Z-height colouring)
    alpha=1.0

For overlaying N designs, run each with identical bounds + alpha<1, then
composite with e.g. PIL:
    from PIL import Image
    imgs = [Image.open(f).convert('RGBA') for f in pngs]
    base = imgs[0]
    for im in imgs[1:]:
        base = Image.alpha_composite(base, im)
    base.save('overlay.png')
"""

import argparse
import os
import sys

import numpy as np

# Enable VTK off-screen rendering before importing pyvista
os.environ.setdefault("VTK_DEFAULT_RENDER_WINDOW_OFFSCREEN", "true")
os.environ.setdefault("DISPLAY", ":99")

import pyvista as pv
pv.global_theme.allow_empty_mesh = True

# ── Default world-space canvas (mm) ──────────────────────────────────────────
DEFAULT_XMIN, DEFAULT_XMAX = -500,  8500   # fuselage length axis
DEFAULT_YMIN, DEFAULT_YMAX = -9500, 9500   # wingspan axis
DEFAULT_RES                = (1200, 1200)


def parse_args():
    p = argparse.ArgumentParser(description="Bird's-eye STL render")
    p.add_argument("stl",  help="Path to design.stl")
    p.add_argument("out",  nargs="?", default=None,
                   help="Output PNG (default: <stl_dir>/birdseye.png)")
    p.add_argument("--xmin", type=float, default=DEFAULT_XMIN)
    p.add_argument("--xmax", type=float, default=DEFAULT_XMAX)
    p.add_argument("--ymin", type=float, default=DEFAULT_YMIN)
    p.add_argument("--ymax", type=float, default=DEFAULT_YMAX)
    p.add_argument("--res",  type=int, nargs=2, default=list(DEFAULT_RES),
                   metavar=("W", "H"))
    p.add_argument("--cmap",  default="coolwarm",
                   help="Matplotlib colormap for Z-height colouring")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Mesh opacity (0–1); use <1 for overlay compositing")
    return p.parse_args()


def render(stl_path: str, out_path: str,
           xmin: float, xmax: float,
           ymin: float, ymax: float,
           res: tuple[int, int],
           cmap: str, alpha: float) -> None:

    if not os.path.exists(stl_path):
        sys.exit(f"STL not found: {stl_path}")

    mesh = pv.read(stl_path)

    # Add Z elevation as a scalar for colouring
    z_vals = mesh.points[:, 2]
    mesh["elevation"] = z_vals

    # ── Camera: orthographic, looking straight down (−Z) ─────────────────────
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    # Place camera high above; clip range will capture everything
    cam_z = mesh.bounds[5] + 1e6

    # parallel_scale = half-height of the viewport in world units
    half_h = (ymax - ymin) / 2.0
    half_w = (xmax - xmin) / 2.0

    # We want the canvas to show exactly [xmin,xmax] × [ymin,ymax].
    # pyvista window_size = (W, H) pixels; parallel_scale maps to half the
    # *shorter* window dimension in world units.
    W, H = res
    # Scale so that the taller world extent fills the window height
    # and the viewport is letter-boxed if aspect differs.
    world_aspect = (xmax - xmin) / (ymax - ymin)
    win_aspect   = W / H
    if win_aspect >= world_aspect:
        # Window is wider → height is the limiting dimension
        parallel_scale = half_h
    else:
        # Window is taller → width is the limiting dimension
        parallel_scale = half_w * (H / W)

    pl = pv.Plotter(off_screen=True, window_size=[W, H])
    pl.set_background("white")

    pl.add_mesh(
        mesh,
        scalars="elevation",
        cmap=cmap,
        opacity=alpha,
        show_scalar_bar=False,
        smooth_shading=False,
        lighting=False,   # pure colour, no shading artefacts from top-down
    )

    # Camera: orthographic top-down view (+Z → XY plane)
    # view_up=(-1,0,0) → nose (−X) at top, wingspan (Y) horizontal — standard plan view
    pl.camera_position = [(cx, cy, cam_z), (cx, cy, 0.0), (-1.0, 0.0, 0.0)]
    pl.enable_parallel_projection()
    pl.camera.SetParallelScale(parallel_scale)
    # Clip range must span from camera to bottom of mesh
    zlo = mesh.bounds[4] - 1000
    pl.camera.SetClippingRange(cam_z - mesh.bounds[5] - 1000, cam_z - zlo + 1000)

    pl.screenshot(out_path, transparent_background=(alpha < 1.0))
    pl.close()
    print(f"Saved: {out_path}")

    # Print canvas info for reference
    actual_bounds = mesh.bounds
    print(f"Mesh bounds  X:[{actual_bounds[0]:.0f}, {actual_bounds[1]:.0f}]  "
          f"Y:[{actual_bounds[2]:.0f}, {actual_bounds[3]:.0f}]  "
          f"Z:[{actual_bounds[4]:.0f}, {actual_bounds[5]:.0f}]")
    print(f"Canvas       X:[{xmin:.0f}, {xmax:.0f}]  Y:[{ymin:.0f}, {ymax:.0f}]  "
          f"res:{W}×{H}px")


def main():
    args = parse_args()
    stl_path = os.path.abspath(args.stl)
    out_path = args.out or os.path.join(os.path.dirname(stl_path), "birdseye.png")
    render(
        stl_path=stl_path,
        out_path=out_path,
        xmin=args.xmin, xmax=args.xmax,
        ymin=args.ymin, ymax=args.ymax,
        res=tuple(args.res),
        cmap=args.cmap,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
