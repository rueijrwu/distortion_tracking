"""Plot the specified P1 and P2 difference for three eye translations."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_four_zoom_mean_difference.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    angle = data["ade_deg"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    for offset, color, style in ((-1, "#0072B2", "-"), (0, "#009E73", "--"),
                                  (1, "#D55E00", "-.")):
        row = np.flatnonzero(np.isclose(data["yde_mm"], offset, atol=1e-12, rtol=0)).item()
        p1 = (data["p11_f1_y_mm"][row] + data["p11_f2_y_mm"][row]) / 2
        p2 = (data["p21_f1_y_mm"][row] + data["p21_f2_y_mm"][row]) / 2
        difference = p1 - p2
        if not np.isfinite(difference).all():
            raise ValueError(f"Nonfinite position for YDE={offset}")
        ax.plot(angle, difference, color=color, linestyle=style, linewidth=1.8,
                label=f"{offset:+g} mm")
    ax.set(xlabel="Eye Rotation (deg)", ylabel="P1 − P2 (mm)",
           xlim=(angle.min(), angle.max()))
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.axhline(0, color="#666666", linewidth=0.8, zorder=0)
    ax.legend(title="Eye YDE", frameon=False, fontsize=15, title_fontsize=16)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
