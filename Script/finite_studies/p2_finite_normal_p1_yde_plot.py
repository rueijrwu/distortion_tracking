"""Plot P1 and P2 image Y versus eye YDE with XDE and ADE fixed at zero."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_normal_xyde_raytrace_21x21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_normal_p1_yde.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    x_index = np.flatnonzero(data["xde_mm"] == 0).item()
    angle_index = np.flatnonzero(data["ade_deg"] == 0).item()
    yde = data["yde_mm"]
    p1 = data["p1_y_mm"][x_index, :, angle_index]
    p2 = data["p2_y_mm"][x_index, :, angle_index]

    plt.rcParams.update({"font.family": "Arial", "font.size": 20, "svg.fonttype": "none"})
    fig, (ax, residual) = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True,
                                      constrained_layout=True)
    for name, values, color in (("P1", p1, "#0072B2"), ("P2", p2, "#D55E00")):
        slope, intercept = np.polyfit(yde, values, 1)
        fitted = slope * yde + intercept
        ax.plot(yde, values, color=color, linewidth=1.8, label=name)
        ax.plot(yde, fitted, color=color, linewidth=1.5, linestyle="--",
                label=f"{name} linear fit")
        residual.plot(yde, (values - fitted) * 1000, color=color,
                      linewidth=1.8, label=name)
        print(f"{name}: slope={slope:.12g}, intercept={intercept:.12g} mm, "
              f"max absolute residual={np.max(np.abs(values - fitted)) * 1000:.9g} µm")
    ax.set(ylabel="Image Y (mm)", title="P1 and P2")
    residual.set(ylabel="Residual (µm)", title="Position − linear fit")
    for axis in (ax, residual):
        axis.set(xlabel="Eye YDE (mm)", xlim=(yde.min(), yde.max()))
        axis.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
        axis.axhline(0, color="#666666", linewidth=0.8, zorder=0)
        axis.legend(frameon=False, fontsize=13)
    fig.suptitle("XDE = 0 mm, ADE = 0°")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}; {len(yde)} samples")


if __name__ == "__main__":
    main()
