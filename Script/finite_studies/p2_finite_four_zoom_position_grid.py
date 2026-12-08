"""Plot both fields' image Y and X positions for four zooms versus ADE or BDE."""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_xyde_ade_bde_3x3x51x51.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p2_finite_four_zoom_position_grid.svg"
ROWS = (("yde", "y"), ("yde", "x"), ("xde", "y"), ("xde", "x"))
ZOOMS = ("p11", "p12", "p21", "p22")
COLORS = {-1: "#0072B2", 0: "#009E73", 1: "#D55E00"}
LINESTYLES = {1: "-", 2: "--"}
MARKERS = {1: "o", 2: "s"}


def main(rotation="ade"):
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    axes_order = ("xde_mm", "yde_mm", "ade_deg", "bde_deg")
    if tuple(data["metadata"]["array_axes"]) != axes_order:
        raise ValueError("Unexpected joint sweep axis order")
    centers = [np.flatnonzero(data[name] == 0).item() for name in axes_order]
    angle_key = f"{rotation}_deg"
    angle = data[angle_key]
    plt.rcParams.update({"font.family": "Arial", "font.size": 13, "svg.fonttype": "none"})
    fig, axes = plt.subplots(4, 4, figsize=(16, 13), sharex=True, sharey="row",
                             layout="constrained")
    for row, (translation, coord) in enumerate(ROWS):
        shift_key = f"{translation}_mm"
        for axis, zoom in zip(axes[row], ZOOMS):
            for offset, color in COLORS.items():
                selection = centers.copy()
                selection[axes_order.index(shift_key)] = np.flatnonzero(data[shift_key] == offset).item()
                selection[axes_order.index(angle_key)] = slice(None)
                index = tuple(selection)
                for field in (1, 2):
                    key = f"{zoom}_f{field}"
                    position = data[f"{key}_{coord}_mm"][index]
                    if data[f"{key}_rer"][index].any() or not np.isfinite(position).all():
                        raise ValueError(f"Invalid ray for {key} at {translation}={offset}, varying {rotation}")
                    axis.plot(angle, position, color=color, ls=LINESTYLES[field], lw=1.6,
                              marker=MARKERS[field], markerfacecolor="white", markersize=3.5,
                              markevery=(2 if field == 1 else 6, 9),
                              gid=f"{rotation}_{coord}_{key}_{translation}_{offset}")
            if row == 0:
                axis.set_title(zoom.upper())
            axis.set(xlim=(angle[0], angle[-1]), xticks=[-25, -15, 0, 15, 25])
            axis.grid(color="#D9D9D9", lw=0.7)
        axes[row, 0].set_ylabel(f"{translation.upper()} sweep\nImage {coord.upper()} position (mm)")
    for axis in axes[-1]:
        axis.set_xlabel(f"Eye rotation {rotation.upper()} (deg)")
    handles = [Line2D([], [], color=color, label=f"{offset:+d} mm" if offset else "0 mm")
               for offset, color in COLORS.items()]
    handles.extend(Line2D([], [], color="#333333", ls=style, marker=MARKERS[field],
                          markerfacecolor="white", label=f"F{field}")
                   for field, style in LINESTYLES.items())
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    output = OUTPUT if rotation == "ade" else OUTPUT.with_name("p2_finite_four_zoom_bde_position_grid.svg")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation", choices=("ade", "bde"), default="ade")
    main(parser.parse_args().rotation)
