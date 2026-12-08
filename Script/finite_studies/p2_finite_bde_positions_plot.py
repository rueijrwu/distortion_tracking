"""Plot P11 and P21 image X versus BDE for both fields and three YDE offsets."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_bde_x_21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_bde_p11_p21_positions.svg"


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    plt.rcParams.update({"font.family": "Arial", "font.size": 17, "svg.fonttype": "none"})
    fig, (ax, difference_ax) = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True,
                                            constrained_layout=True)
    offsets = [(-1, "#0072B2"), (0, "#009E73"), (1, "#D55E00")]
    channels = [("p11", 1, "-", "o"), ("p11", 2, "--", "s"),
                ("p21", 1, "-.", "^"), ("p21", 2, ":", "D")]
    for offset, color in offsets:
        row = np.flatnonzero(np.isclose(data["yde_mm"], offset, atol=1e-12, rtol=0)).item()
        for index, (name, field, style, marker) in enumerate(channels):
            values = data[f"{name}_f{field}_x_mm"][row]
            ax.plot(data["bde_deg"], values, color=color, linestyle=style, linewidth=1.6,
                    marker=marker, markerfacecolor="white", markersize=4,
                    markevery=(100 + index * 180, 850))
        for field, style in ((1, "-"), (2, "--")):
            difference = data[f"p11_f{field}_x_mm"][row] - data[f"p21_f{field}_x_mm"][row]
            difference_ax.plot(data["bde_deg"], difference, color=color,
                               linestyle=style, linewidth=1.8)
    ax.set(xlabel="Eye rotation BDE (deg)", ylabel="Image X position (mm)",
           xlim=(data["bde_deg"].min(), data["bde_deg"].max()))
    difference_ax.set(xlabel="Eye rotation BDE (deg)", ylabel="P11 − P21 (mm)")
    for axis in (ax, difference_ax):
        axis.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.set_title("Image X positions")
    difference_ax.set_title("Position differences")
    yde_legend = difference_ax.legend(handles=[Line2D([], [], color=color, label=f"{offset:+g} mm")
                                    for offset, color in offsets], title="Eye YDE",
                           loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=14)
    difference_ax.add_artist(yde_legend)
    difference_ax.legend(handles=[Line2D([], [], color="#333333", linestyle=style,
                                        label=f"d{field} (F{field})")
                                  for field, style in ((1, "-"), (2, "--"))],
                         loc="center left", bbox_to_anchor=(1.02, 0.45), frameon=False, fontsize=14)
    ax.legend(handles=[Line2D([], [], color="#333333", linestyle=style, marker=marker,
                              markerfacecolor="white", label=f"{name.upper()} F{field}")
                       for name, field, style, marker in channels], title="Image and field",
              loc="upper left", frameon=False, fontsize=11)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
