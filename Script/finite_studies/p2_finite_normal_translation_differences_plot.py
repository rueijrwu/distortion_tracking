"""Plot P1 and P2 endpoint position differences against eye rotation."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_normal_xyde_raytrace_21x21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_normal_translation_differences.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    x = np.flatnonzero(data["xde_mm"] == 0).item()
    lower = np.flatnonzero(data["yde_mm"] == -1).item()
    upper = np.flatnonzero(data["yde_mm"] == 1).item()
    angle = data["ade_deg"]
    d1 = data["p1_y_mm"][x, lower] - data["p1_y_mm"][x, upper]
    d2 = data["p2_y_mm"][x, lower] - data["p2_y_mm"][x, upper]

    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    ax.plot(angle, d1, color="#0072B2", linewidth=1.8, label="d1 (P1)")
    ax.plot(angle, d2, color="#D55E00", linewidth=1.8, label="d2 (P2)")
    ax.set(xlabel="Eye Rotation (deg)", ylabel="Position difference (mm)",
           xlim=(angle.min(), angle.max()), title="XDE = 0 mm")
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.legend(frameon=False)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}; {len(angle)} rotations")
    center = np.flatnonzero(angle == 0).item()
    print(f"At ADE = 0: d1 = {d1[center]:.12g} mm, d2 = {d2[center]:.12g} mm")


if __name__ == "__main__":
    main()
