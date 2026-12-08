"""Plot field means and differences for the ADE (image Y) or BDE (image X) sweep."""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_21x6001.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_ade_field_means.svg"
OFFSETS = {-1: "#0072B2", 0: "#009E73", 1: "#D55E00"}
STYLES = {"p11": ("-", "o"), "p12": ("--", "s"), "p21": ("-.", "^"), "p22": (":", "D")}
DIFFERENCES = (("p11", "p21", "-"), ("p12", "p22", "--"))


def main(rotation="ade"):
    if rotation == "bde":
        input_path = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_bde_x_21x6001.pkl"
        output_path = OUTPUT.with_name("p2_finite_bde_field_means.svg")
        coord = "x"
    else:
        input_path, output_path, coord = INPUT, OUTPUT, "y"
    angle_key = f"{rotation}_deg"
    with input_path.open("rb") as stream:
        data = pickle.load(stream)
    if tuple(data["metadata"]["array_axes"]) != ("yde_mm", angle_key):
        raise ValueError(f"Expected a YDE-by-{rotation.upper()} sweep")
    angle = data[angle_key]
    plt.rcParams.update({"font.family": "Arial", "font.size": 16, "svg.fonttype": "none"})
    fig, (pos, diff) = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True,
                                    constrained_layout=True)
    for offset, color in OFFSETS.items():
        row = np.flatnonzero(np.isclose(data["yde_mm"], offset, rtol=0, atol=1e-12)).item()
        means = {}
        for index, (name, (style, marker)) in enumerate(STYLES.items()):
            fields = [f"{name}_f1", f"{name}_f2"]
            if any(np.any(data[f"{field}_rer"][row]) for field in fields):
                raise ValueError(f"Failed ray for {name} at YDE={offset}")
            means[name] = (data[f"{fields[0]}_{coord}_mm"][row] + data[f"{fields[1]}_{coord}_mm"][row]) / 2
            if not np.isfinite(means[name]).all():
                raise ValueError(f"Nonfinite image {coord.upper()} for {name} at YDE={offset}")
            pos.plot(angle, means[name], color=color, ls=style, lw=1.6, marker=marker,
                     markerfacecolor="white", markersize=4, markevery=(100 + index * 180, 850))
        for first, second, style in DIFFERENCES:
            diff.plot(angle, means[first] - means[second], color=color, ls=style, lw=1.8)

    pos.set(title="Field-averaged positions", ylabel=f"Mean image {coord.upper()} (mm)")
    diff.set(title="Position differences", ylabel=f"Difference in mean image {coord.upper()} (mm)")
    for axis in (pos, diff):
        axis.set(xlabel=f"Eye rotation {rotation.upper()} (deg)", xlim=(angle.min(), angle.max()))
        axis.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    pos.legend(handles=[Line2D([], [], color="#333333", ls=style, marker=marker,
                               markerfacecolor="white", label=name.upper())
                        for name, (style, marker) in STYLES.items()],
               frameon=False, fontsize=12, ncol=2, loc="upper left")
    translations = diff.legend(handles=[Line2D([], [], color=color, label=f"{offset:+d} mm"
                                               if offset else "0 mm")
                                        for offset, color in OFFSETS.items()],
                               title="Eye YDE", frameon=False, loc="upper left",
                               bbox_to_anchor=(1.01, 1), fontsize=13)
    diff.add_artist(translations)
    diff.legend(handles=[Line2D([], [], color="#333333", ls=style,
                                label=f"{first.upper()} − {second.upper()}")
                         for first, second, style in DIFFERENCES],
                frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.45), fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation", choices=["ade", "bde"], default="ade")
    main(parser.parse_args().rotation)
