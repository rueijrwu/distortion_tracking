"""Plot single-sensor (Z1, Z5) P1 and P2 positions over eye rotation alpha and beta.

Uses the validated analytical forward model at zero translation (Tx = Ty = 0 mm):
  Left:  P1 (Z1 = P1Y1/F1) and P2 (Z5 = P2Y1/F1) sensor Y position vs. alpha (beta = 0).
  Right: P1 (Z1 = P1Y1/F1) and P2 (Z5 = P2Y1/F1) sensor X position vs. beta (alpha = 0).
Sign convention: ADE = -alpha, BDE = -beta.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "Script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from p1_finite_analytic_calibration import predict_p1
from p1_p2_finite_calibration import Cornea, anterior_eye
from p2_finite_direct import predict_p2

OUT_DIR = ROOT / "runs" / "single_sensor_z1_z5"
OUT_PNG = OUT_DIR / "p1_p2_z1_z5_xy_vs_alpha_beta.png"
OUT_SVG = OUT_DIR / "p1_p2_z1_z5_xy_vs_alpha_beta.svg"
OUT_CSV = OUT_DIR / "p1_p2_z1_z5_xy_vs_alpha_beta.csv"


def plot_with_aperture_split(ax, angle, value, visible, *, color, linestyle, label):
    """Plot in-aperture curve solid/dashed and clipped tail as a faint dotted line."""
    in_val = np.where(visible, value, np.nan)
    ax.plot(angle, in_val, color=color, linestyle=linestyle, linewidth=2.6, label=label)
    if not np.all(visible):
        # Include boundary point so the dotted clipped segment connects smoothly.
        clipped = ~visible
        boundary = np.zeros_like(clipped)
        transitions = np.flatnonzero(np.diff(visible.astype(int)) != 0)
        for idx in transitions:
            boundary[idx] = True
            boundary[idx + 1] = True
        out_val = np.where(clipped | boundary, value, np.nan)
        ax.plot(angle, out_val, color=color, linestyle=":", linewidth=1.9, alpha=0.55)


def main():
    cornea = Cornea()
    front = anterior_eye(cornea)

    # Alpha sweep: vertical eye rotation (ADE = -alpha, BDE = 0)
    alpha_deg = np.linspace(-25.0, 25.0, 501)
    p1_a = predict_p1(-alpha_deg, 0.0, "p1y1", 1, front)
    p2_a = predict_p2(-alpha_deg, 0.0, "p2y1", 1, cornea)
    p1_y_mm = p1_a.sensor_xy_mm[:, 1]
    p2_y_mm = p2_a.sensor_xy_mm[:, 1]
    vis_p1_a = p1_a.inside_clear_aperture
    vis_p2_a = p2_a.inside_clear_aperture

    # Beta sweep: horizontal eye rotation (ADE = 0, BDE = -beta)
    beta_deg = np.linspace(-25.0, 25.0, 501)
    p1_b = predict_p1(0.0, -beta_deg, "p1y1", 1, front)
    p2_b = predict_p2(0.0, -beta_deg, "p2y1", 1, cornea)
    p1_x_mm = p1_b.sensor_xy_mm[:, 0]
    p2_x_mm = p2_b.sensor_xy_mm[:, 0]
    vis_p1_b = p1_b.inside_clear_aperture
    vis_p2_b = p2_b.inside_clear_aperture

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "angle_deg",
            "p1_y_vs_alpha_mm", "p1_y_in_cir",
            "p2_y_vs_alpha_mm", "p2_y_in_cir",
            "p1_x_vs_beta_mm", "p1_x_in_cir",
            "p2_x_vs_beta_mm", "p2_x_in_cir",
        ])
        for i in range(len(alpha_deg)):
            writer.writerow([
                f"{alpha_deg[i]:.2f}",
                f"{p1_y_mm[i]:.9f}", int(vis_p1_a[i]),
                f"{p2_y_mm[i]:.9f}", int(vis_p2_a[i]),
                f"{p1_x_mm[i]:.9f}", int(vis_p1_b[i]),
                f"{p2_x_mm[i]:.9f}", int(vis_p2_b[i]),
            ])

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 16,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.1,
        "svg.fonttype": "none",
    })

    fig, (ax_y, ax_x) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300, constrained_layout=True)

    # Left panel: Y vs. alpha
    plot_with_aperture_split(ax_y, alpha_deg, p1_y_mm, vis_p1_a,
                             color="#0072B2", linestyle="-", label="P1 (Z1)")
    plot_with_aperture_split(ax_y, alpha_deg, p2_y_mm, vis_p2_a,
                             color="#D55E00", linestyle="--", label="P2 (Z5)")

    p1_clip_idx = np.flatnonzero(~vis_p1_a)
    if p1_clip_idx.size > 0:
        alpha_p1_lim = float(alpha_deg[p1_clip_idx[0] - 1])
        ax_y.axvline(alpha_p1_lim, color="#777777", linestyle="--", linewidth=1.3, zorder=1)
        ax_y.text(alpha_p1_lim - 0.7, 0.86, f"CIR 7.0 mm\nP1 limit ({alpha_p1_lim:+.1f}°)",
                  fontsize=13, color="#444444", ha="right", va="top")

    ax_y.plot([], [], color="#555555", linestyle=":", linewidth=1.9, alpha=0.65,
              label="Outside CIR 7.0 mm")
    ax_y.set_title("Single Sensor (Z1, Z5): Y vs. α  (β = 0°)", fontsize=17, pad=10)
    ax_y.set_xlabel("Eye Rotation α (deg)", fontsize=17)
    ax_y.set_ylabel("Sensor Y Position (mm)", fontsize=17)
    ax_y.set_xlim(-25.0, 25.0)
    ax_y.set_ylim(-1.05, 1.05)
    ax_y.axhline(0.0, color="#666666", linewidth=0.9, zorder=0)
    ax_y.axvline(0.0, color="#666666", linewidth=0.9, zorder=0)
    ax_y.grid(True, color="#D9D9D9", linewidth=0.8, alpha=0.85)
    ax_y.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=14)

    # Right panel: X vs. beta
    plot_with_aperture_split(ax_x, beta_deg, p1_x_mm, vis_p1_b,
                             color="#0072B2", linestyle="-", label="P1 (Z1)")
    plot_with_aperture_split(ax_x, beta_deg, p2_x_mm, vis_p2_b,
                             color="#D55E00", linestyle="--", label="P2 (Z5)")

    ax_x.set_title("Single Sensor (Z1, Z5): X vs. β  (α = 0°)", fontsize=17, pad=10)
    ax_x.set_xlabel("Eye Rotation β (deg)", fontsize=17)
    ax_x.set_ylabel("Sensor X Position (mm)", fontsize=17)
    ax_x.set_xlim(-25.0, 25.0)
    ax_x.set_ylim(-1.05, 1.05)
    ax_x.axhline(0.0, color="#666666", linewidth=0.9, zorder=0)
    ax_x.axvline(0.0, color="#666666", linewidth=0.9, zorder=0)
    ax_x.grid(True, color="#D9D9D9", linewidth=0.8, alpha=0.85)
    ax_x.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=14)

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_SVG, facecolor="white")
    plt.close(fig)

    p2_clip_idx = np.flatnonzero(~vis_p2_a)
    alpha_p2_lim = float(alpha_deg[p2_clip_idx[0] - 1]) if p2_clip_idx.size > 0 else 25.0
    print(f"Saved {OUT_PNG}")
    print(f"Saved {OUT_SVG}")
    print(f"Saved {OUT_CSV}")
    print(f"Alpha sweep CIR 7.0 limits: P1 <= {alpha_p1_lim:+.1f} deg, P2 <= {alpha_p2_lim:+.1f} deg")
    print(f"Beta sweep CIR 7.0 visible: P1 {int(vis_p1_b.sum())}/{len(beta_deg)}, "
          f"P2 {int(vis_p2_b.sum())}/{len(beta_deg)}")
    print(f"At neutral (0, 0): P1_y = {p1_y_mm[250]:+.6f} mm, P2_y = {p2_y_mm[250]:+.6f} mm, "
          f"P2_y - P1_y = {(p2_y_mm[250] - p1_y_mm[250])*1000:+.2f} um")
    print(f"At beta = +25 deg: P1_x = {p1_x_mm[-1]:+.6f} mm, P2_x = {p2_x_mm[-1]:+.6f} mm, "
          f"P2_x - P1_x = {(p2_x_mm[-1] - p1_x_mm[-1])*1000:+.2f} um")


if __name__ == "__main__":
    main()
