#!/usr/bin/env python3
"""
Overlay of best designs (by reward) from every method on the CCA drone task.

Discovers best STL automatically by scanning results.csv / sqlite / log files,
renders each in a distinct colour, then composites onto a single PNG with legend.

Output: results/CCA_drone/convergence_plots/best_designs_overlay.png
"""

import glob, json, os, re, sqlite3, sys, tempfile
import numpy as np

os.environ.setdefault("VTK_DEFAULT_RENDER_WINDOW_OFFSCREEN", "true")
os.environ.setdefault("DISPLAY", ":99")

import pyvista as pv
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "CCA_drone")
TASK   = "cca_ld_ratio_single"
OUT    = f"{BASE}/convergence_plots/best_designs_overlay.png"
TMPDIR = tempfile.mkdtemp()

# Canvas identical to stl_birdseye.py defaults
XMIN, XMAX = -500,  8500
YMIN, YMAX = -9500, 9500
RES = (1200, 1200)

METHODS = [
    # (key,           label,            hex_color,  col)
    ("GA",      "GA / PSO",             "#1f77b4",  "gbest_reward"),
    ("cmaes",   "CMA-ES",               "#ff7f0e",  "best_reward"),
    ("lbfgsb",  "L-BFGS-B",             "#e377c2",  "best_reward"),
    ("BO_torch","Bayesian Opt.",         "#9467bd",  "best_reward"),
    ("v3",      "ShapeEvolve (v3)",      "#2ca02c",  "best_reward"),
    ("shinka",  "Shinka",               "#d62728",  None),
    ("openevolve","OpenEvolve",          "#8c564b",  None),
]
ALPHA = 0.55   # per-design opacity


# ── STL finders ──────────────────────────────────────────────────────────────

def _best_stl_csv(method_dir: str, col: str) -> tuple[float, str | None]:
    """Best STL from methods that store results in results.csv."""
    best_r, best_stl = -1e9, None
    for seed_dir in sorted(glob.glob(f"{method_dir}/seed*")):
        csv = f"{seed_dir}/results.csv"
        if not os.path.exists(csv):
            continue
        df = pd.read_csv(csv)
        if col not in df.columns:
            continue
        idx = df[col].idxmax()
        r   = df.loc[idx, col]
        if r <= best_r:
            continue
        # Derive design directory name from the row
        row = df.loc[idx]
        design_col = next((c for c in ["design", "Design"] if c in row.index), None)
        if design_col:
            design_id = row[design_col]
            stl = glob.glob(f"{seed_dir}/{design_id}/mesh/*/design.stl")
        else:
            # GA: iter_{iteration:04d}_p{particle:03d}
            # lbfgsb: call_{call:05d}_r{restart}
            if "iteration" in row.index and "particle" in row.index:
                # Need to find the particle that actually achieved the reward
                rows = df[abs(df["reward"] - r) < 1e-4]
                if rows.empty:
                    continue
                it  = int(rows.iloc[0]["iteration"])
                pt  = int(rows.iloc[0]["particle"])
                stl = glob.glob(f"{seed_dir}/iter_{it:04d}_p{pt:03d}/mesh/*/design.stl")
            elif "call" in row.index:
                call    = int(row["call"])
                restart = int(row["restart"])
                stl = glob.glob(f"{seed_dir}/call_{call:05d}_r{restart}/mesh/*/design.stl")
            else:
                stl = []
        if stl:
            best_r, best_stl = r, stl[0]
    return best_r, best_stl


def _best_stl_cases(cases_dir: str) -> tuple[float, str | None]:
    """Best STL from shinka/openevolve case directories."""
    best_r, best_stl = -1e9, None
    for sample_dir in glob.glob(f"{cases_dir}/*/sample_*"):
        jf = f"{sample_dir}/save/results.json"
        if not os.path.exists(jf):
            continue
        with open(jf) as f:
            d = json.load(f)
        r = d.get("reward", -1e9)
        if r <= best_r:
            continue
        stl = glob.glob(f"{sample_dir}/mesh/*/design.stl")
        if stl:
            best_r, best_stl = r, stl[0]
    return best_r, best_stl


def find_best_stl(key: str, col: str | None) -> tuple[float, str | None]:
    method_dir = f"{BASE}/{key}/{TASK}"
    if col is not None:
        return _best_stl_csv(method_dir, col)
    elif key == "shinka":
        return _best_stl_cases(f"{method_dir}/seed0/shinka_cases")
    elif key == "openevolve":
        return _best_stl_cases(f"{method_dir}/seed0/oe_cases")
    return -1e9, None


# ── Per-design renderer ───────────────────────────────────────────────────────

def render_design(stl_path: str, color: str, out_png: str) -> None:
    W, H = RES
    cx = (XMIN + XMAX) / 2.0
    cy = (YMIN + YMAX) / 2.0
    parallel_scale = max((YMAX - YMIN) / 2.0, (XMAX - XMIN) / 2.0)

    mesh = pv.read(stl_path)
    cam_z = mesh.bounds[5] + 1e6

    pl = pv.Plotter(off_screen=True, window_size=[W, H])
    pl.set_background("white")
    pl.add_mesh(mesh, color=color, opacity=ALPHA,
                show_scalar_bar=False, smooth_shading=False, lighting=False)
    pl.camera_position = [(cx, cy, cam_z), (cx, cy, 0.0), (-1.0, 0.0, 0.0)]
    pl.enable_parallel_projection()
    pl.camera.SetParallelScale(parallel_scale)
    zlo = mesh.bounds[4] - 1000
    pl.camera.SetClippingRange(cam_z - mesh.bounds[5] - 1000, cam_z - zlo + 1000)
    pl.screenshot(out_png, transparent_background=True)
    pl.close()


# ── Legend builder ────────────────────────────────────────────────────────────

def add_legend(img: Image.Image,
               entries: list[tuple[str, str, float]]) -> Image.Image:
    """
    entries = [(label, hex_color, reward), ...]
    Draws a legend box in the bottom-left corner.
    """
    draw  = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except Exception:
        font = font_sm = ImageFont.load_default()

    pad, sw, sh, gap = 14, 30, 20, 8
    line_h = sh + gap
    box_w  = 310
    box_h  = pad * 2 + len(entries) * line_h + 30

    x0 = 18
    y0 = img.height - box_h - 18

    # Semi-transparent background
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle([x0, y0, x0 + box_w, y0 + box_h],
                 fill=(255, 255, 255, 200), outline=(180, 180, 180, 220), width=1)
    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)

    draw.text((x0 + pad, y0 + pad - 4), "Best design per method", font=font,
              fill=(40, 40, 40, 255))
    for i, (label, hexcol, reward) in enumerate(entries):
        y = y0 + pad + 26 + i * line_h
        r, g, b = int(hexcol[1:3], 16), int(hexcol[3:5], 16), int(hexcol[5:7], 16)
        draw.rectangle([x0 + pad, y, x0 + pad + sw, y + sh],
                       fill=(r, g, b, 220), outline=(80, 80, 80, 200))
        draw.text((x0 + pad + sw + 8, y + 1),
                  f"{label}  (L/D ≈ {reward:.1f})", font=font_sm,
                  fill=(30, 30, 30, 255))
    return img


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    found = []
    for key, label, color, col in METHODS:
        r, stl = find_best_stl(key, col)
        if stl is None:
            print(f"  {label}: no STL found — skipping")
            continue
        print(f"  {label}: reward={r:.3f}  {os.path.basename(os.path.dirname(stl))[:50]}")
        out_png = os.path.join(TMPDIR, f"{key}.png")
        render_design(stl, color, out_png)
        found.append((label, color, r, out_png))

    if not found:
        sys.exit("No designs found.")

    # Composite: white base, then alpha-composite each layer
    W, H = RES
    composite = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    for label, color, r, png in found:
        layer = Image.open(png).convert("RGBA")
        composite = Image.alpha_composite(composite, layer)

    # Legend
    entries = [(lbl, col, rwd) for lbl, col, rwd, _ in found]
    composite = add_legend(composite, entries)

    composite.convert("RGB").save(OUT)
    print(f"\nSaved overlay: {OUT}")


if __name__ == "__main__":
    main()
