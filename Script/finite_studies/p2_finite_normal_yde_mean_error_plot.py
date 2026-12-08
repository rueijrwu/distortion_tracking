"""Compare centered normalized P1/P2 separation with the YDE endpoint mean."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_normal_xyde_raytrace_21x21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_normal_yde_normalized_mean_error.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    gaze = data["ade_deg"]
    x = np.flatnonzero(data["xde_mm"] == 0).item()
    rows = [np.flatnonzero(data["yde_mm"] == y).item() for y in (-1, 0, 1)]
    zero_angle = np.flatnonzero(gaze == 0).item()
    p1 = data["p1_y_mm"][x, rows]
    p2 = data["p2_y_mm"][x, rows]
    d1 = p1[2, zero_angle] - p1[0, zero_angle]
    d2 = p2[2, zero_angle] - p2[0, zero_angle]
    if d1 == 0 or d2 == 0:
        raise ValueError("Normalization distances must be nonzero")
    lower, center, upper = p1 / abs(d1) - p2 / abs(d2)
    endpoint_mean = (lower + upper) / 2
    error = center - endpoint_mean

    plt.rcParams.update({"font.family": "Arial", "font.size": 16, "svg.fonttype": "none"})
    fig, (comparison, residual) = plt.subplots(
        1, 2, figsize=(12, 4.8), sharex=True, constrained_layout=True
    )
    comparison.plot(gaze, center, color="#0072B2", lw=2, label="YDE = 0 mm")
    comparison.plot(gaze, endpoint_mean, color="#D55E00", lw=1.6, ls="--",
                    label="Mean of YDE = ±1 mm")
    comparison.set(ylabel="P1/|d1| − P2/|d2|", title="Centered eye and endpoint mean")
    comparison.legend(frameon=False, fontsize=13)
    residual.axhline(0, color="#666666", lw=0.8)
    residual.plot(gaze, error, color="#009E73", lw=1.6)
    residual.set(ylabel="Signed error (dimensionless)", title="Centered eye − endpoint mean")
    for ax in (comparison, residual):
        ax.set(xlabel="Eye rotation (deg)", xlim=(gaze.min(), gaze.max()))
        ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    fig.suptitle("XDE = 0 mm")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
