"""Plot normal-lens P1/P2 positions as an editable SVG."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "p2_raytrace" / "p2_finite_normal_raytrace_6001.pkl"
OUTPUT = ROOT / "runs" / "p2_finite_normal_plot" / "p2_finite_normal_raytrace_6001.svg"


def main() -> None:
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)

    gaze_deg = np.asarray(data["gaze_deg"], dtype=np.float64)
    p1_y_mm = np.asarray(data["p1_y_mm"], dtype=np.float64)
    p2_y_mm = np.asarray(data["p2_y_mm"], dtype=np.float64)
    if not (gaze_deg.ndim == p1_y_mm.ndim == p2_y_mm.ndim == 1):
        raise ValueError("Expected one-dimensional gaze and image Y arrays")
    if not (gaze_deg.shape == p1_y_mm.shape == p2_y_mm.shape):
        raise ValueError("Gaze and image Y arrays must have matching shapes")
    if not all(np.isfinite(values).all() for values in (gaze_deg, p1_y_mm, p2_y_mm)):
        raise ValueError("Input arrays must contain only finite values")

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 20,
        "axes.labelsize": 20,
        "axes.titlesize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 20,
        "svg.fonttype": "none",
    })
    fig, (ax_image, ax_difference) = plt.subplots(
        1, 2, figsize=(10.5, 4.5), sharex=True, constrained_layout=True
    )
    ax_image.plot(gaze_deg, p1_y_mm, label="P1", color="#0072B2", linewidth=1.8)
    ax_image.plot(gaze_deg, p2_y_mm, label="P2", color="#D55E00", linewidth=1.8)
    ax_image.set_xlabel("Eye Rotation (deg)")
    ax_image.set_ylabel("Position (mm)")
    ax_image.set_title("P1/P2 position")
    ax_image.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax_image.legend(frameon=False)

    difference_mm = p1_y_mm - p2_y_mm
    adjacent_steps_mm = np.abs(np.diff(difference_mm))
    median_step_mm = float(np.median(adjacent_steps_mm))
    jump_threshold_mm = 10.0 * median_step_mm
    jump_indices = np.flatnonzero(adjacent_steps_mm > jump_threshold_mm) + 1
    difference_for_plot = difference_mm.copy()
    difference_for_plot[jump_indices] = np.nan
    ax_difference.plot(gaze_deg, difference_for_plot, color="#009E73", linewidth=1.8)
    ax_difference.set_xlabel("Eye Rotation (deg)")
    ax_difference.set_ylabel("P1 - P2 (mm)")
    ax_difference.set_title("P1 - P2")
    ax_difference.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax_difference.axhline(0, color="#666666", linewidth=0.8, zorder=0)
    ax_difference.sharex(ax_image)
    ax_image.set_xlim(float(gaze_deg.min()), float(gaze_deg.max()))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white", format="svg")
    plt.close(fig)
    print(f"Saved {OUTPUT}")
    print(
        f"Plotted {gaze_deg.size:,} samples from "
        f"{gaze_deg.min():g}° to {gaze_deg.max():g}°"
    )
    print(
        f"Difference jumps: {jump_indices.size} at absolute adjacent steps "
        f"> {jump_threshold_mm:.9g} mm "
        f"(10 × median step {median_step_mm:.9g} mm)"
    )
    if jump_indices.size:
        print("Jump angles (deg): " + ", ".join(f"{gaze_deg[i]:.2f}" for i in jump_indices))


if __name__ == "__main__":
    main()
