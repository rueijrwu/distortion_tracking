"""Plot the P1 minus P2 image height for three lateral eye translations."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_normal_yde_raytrace_21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_normal_yde_difference.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    gaze = data["ade_deg"]
    yde = data["yde_mm"]

    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    for offset, color, style in [(-1, "#0072B2", "-"), (0, "#009E73", "--"), (1, "#D55E00", "-.")]:
        row = np.flatnonzero(yde == offset).item()
        difference = data["p1_y_mm"][row] - data["p2_y_mm"][row]
        steps = np.abs(np.diff(difference))
        difference[1:][steps > 10 * np.median(steps)] = np.nan
        ax.plot(gaze, difference, style, color=color, linewidth=1.8, label=f"{offset:g} mm")

    ax.set(xlabel="Eye Rotation (deg)", ylabel="P1 − P2 (mm)", xlim=(gaze.min(), gaze.max()))
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.axhline(0, color="#666666", linewidth=0.8, zorder=0)
    ax.legend(title="Eye YDE", frameon=False, fontsize=15, title_fontsize=16)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
