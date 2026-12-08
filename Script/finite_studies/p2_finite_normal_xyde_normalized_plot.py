"""Plot normalized P1 and P2 separation for selected eye translations."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_normal_xyde_raytrace_21x21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_normal_xyde_normalized_difference.svg"


def index(grid, value):
    return np.flatnonzero(np.isclose(grid, value, atol=1e-12, rtol=0)).item()


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    xde, yde, ade = data["xde_mm"], data["yde_mm"], data["ade_deg"]
    x0, ym, yp = index(xde, 0), index(yde, -1), index(yde, 1)
    p1, p2 = data["p1_y_mm"], data["p2_y_mm"]
    d1 = p1[x0, ym] - p1[x0, yp]
    d2 = p2[x0, ym] - p2[x0, yp]
    if np.any(d1 == 0) or np.any(d2 == 0):
        raise ValueError("Normalization distances must be nonzero")

    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10.5, 5.5), constrained_layout=True)
    cases = [
        (0, -1, "#0072B2", "-", None, 0),
        (0, 1, "#D55E00", "-.", None, 0),
        (-1, 0, "#9467BD", "-", "o", 250),
        (1, 0, "#CC79A7", "-", "s", 500),
        (0, 0, "#009E73", "--", None, 0),
    ]
    for x, y, color, style, marker, start in cases:
        xi, yi = index(xde, x), index(yde, y)
        difference = p1[xi, yi] / abs(d1) - p2[xi, yi] / abs(d2)
        steps = np.abs(np.diff(difference))
        difference[1:][steps > 10 * np.median(steps)] = np.nan
        ax.plot(ade, difference, color=color, linestyle=style, linewidth=1.8,
                marker=marker, markevery=(start, 700), markerfacecolor="none",
                markersize=5, label=f"({x:+g}, {y:+g}) mm")
    ax.set(xlabel="Eye Rotation (deg)", ylabel="P1/|d1| − P2/|d2|",
           xlim=(ade.min(), ade.max()))
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.axhline(0, color="#666666", linewidth=0.8, zorder=0)
    ax.legend(title="XDE, YDE", frameon=False, fontsize=14, title_fontsize=15,
              loc="center left", bbox_to_anchor=(1, 0.5))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(f"d1 range: {d1.min():.12g} to {d1.max():.12g} mm")
    print(f"d2 range: {d2.min():.12g} to {d2.max():.12g} mm")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
