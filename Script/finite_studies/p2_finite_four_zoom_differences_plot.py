"""Plot opposite-view P1 and P2 separations for the centered eye."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_yde_21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_four_zoom_differences.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    center = np.flatnonzero(data["yde_mm"] == 0).item()
    angle = data["ade_deg"]
    d1 = np.abs(data["p11_y_mm"][center] - data["p12_y_mm"][center])
    d2 = np.abs(data["p21_y_mm"][center] - data["p22_y_mm"][center])
    if not (np.isfinite(d1).all() and np.isfinite(d2).all()):
        raise ValueError("Image separations must be finite")

    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    ax.plot(angle, d1, color="#0072B2", linewidth=1.8, label="d1 = |P11 − P12|")
    ax.plot(angle, d2, color="#D55E00", linewidth=1.8, label="d2 = |P21 − P22|")
    ax.set(xlabel="Eye Rotation (deg)", ylabel="Position difference (mm)",
           xlim=(angle.min(), angle.max()), title="YDE = 0 mm")
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.legend(frameon=False, fontsize=15)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    zero = np.flatnonzero(angle == 0).item()
    print(f"Saved {OUTPUT}; at ADE=0 d1={d1[zero]:.12g} mm, d2={d2[zero]:.12g} mm")


if __name__ == "__main__":
    main()
