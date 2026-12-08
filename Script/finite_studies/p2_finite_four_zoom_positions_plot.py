"""Plot P11 and P21 image Y for both fields at centered YDE."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_p11_p21_field_positions.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    row = np.flatnonzero(data["yde_mm"] == 0).item()
    angle = data["ade_deg"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    for name, color in (("p11", "#0072B2"), ("p21", "#D55E00")):
        for field, style, marker, start in ((1, "-", "o", 150), (2, "--", "s", 500)):
            position = data[f"{name}_f{field}_y_mm"][row]
            if position.shape != angle.shape or not np.isfinite(position).all():
                raise ValueError(f"Invalid {name} F{field} trace")
            ax.plot(angle, position, color=color, linestyle=style, linewidth=1.8,
                    marker=marker, markerfacecolor="white", markersize=4,
                    markevery=(start, 850), label=f"{name.upper()} F{field}")
    ax.set(xlabel="Eye Rotation (deg)", ylabel="Image Y position (mm)",
           xlim=(angle.min(), angle.max()), title="YDE = 0 mm")
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.axhline(0, color="#666666", linewidth=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=14)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
