"""Plot the CCA grid-convergence study (paper App. C.8, Fig. 16) from design_*/forces_summary.json.

Usage:
    python plot_grid_convergence.py [output.png]
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
LEVELS = ["283k", "345k", "400k", "522k", "630k", "800k", "900k"]
PANELS = [("CL", "CL", (8.5, 12.5)), ("CD", "CD", (0.35, 0.75)), ("CMy", "Pitching Moment (CMy)", (-52, -32))]


def load():
    rows = []
    for level in LEVELS:
        d = json.loads((HERE / f"design_{level}" / "forces_summary.json").read_text())
        rows.append((level, d["volume_elements"] ** (-2 / 3), d["force_coefficients"]))
    return rows


def main(out: Path):
    rows = load()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, label, ylim) in zip(axes, PANELS):
        x = [r[1] for r in rows]
        y = [r[2][key] for r in rows]
        ax.plot(x, y, "o-", color="steelblue")
        for (level, xi, _), yi in zip(rows, y):
            ax.annotate(level, (xi, yi), textcoords="offset points", xytext=(3, 4), fontsize=8)
        ax.set(xlim=(0, 1.8e-5), ylim=ylim, xlabel=r"$1/n^{2/3}$  (volume elements)", ylabel=label, title=label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    for level, x, c in rows:
        print(f"{level:>5}  n^(-2/3)={x:.3e}  CL={c['CL']:.4f}  CD={c['CD']:.5f}  CMy={c['CMy']:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "grid_convergence.png")
