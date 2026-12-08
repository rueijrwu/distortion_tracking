"""Plot field- and pair-averaged image differences against eye rotation."""

import pickle

import matplotlib.pyplot as plt
import numpy as np

from p2_finite_field_difference_grid import AXES, COLORS, INPUT, OUTDIR


def mean_difference(data, index, coord):
    means = {}
    for zoom in ("p11", "p12", "p21", "p22"):
        if any(data[f"{zoom}_f{field}_rer"][index].any() for field in (1, 2)):
            raise ValueError(f"Failed ray in {zoom} at {index}")
        means[zoom] = (data[f"{zoom}_f1_{coord}_mm"][index]
                       + data[f"{zoom}_f2_{coord}_mm"][index]) / 2
    diff = ((means["p11"] - means["p21"]) + (means["p12"] - means["p22"])) / 2
    if not np.isfinite(diff).all():
        raise ValueError(f"Nonfinite image {coord} difference at {index}")
    return diff


def plot(data, rotation):
    angle_key = f"{rotation}_deg"
    angle = data[angle_key]
    center = [np.flatnonzero(data[key] == 0).item() for key in AXES]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row",
                             layout="constrained")
    for col, (shift, fixed) in enumerate((("yde", "xde"), ("xde", "yde"))):
        key = f"{shift}_mm"
        axes[0, col].set_title(f"{shift.upper()} sweep ({fixed.upper()} = 0 mm)")
        for offset, color in COLORS.items():
            selection = center.copy()
            selection[AXES.index(angle_key)] = slice(None)
            selection[AXES.index(key)] = np.flatnonzero(data[key] == offset).item()
            for row, coord in enumerate(("y", "x")):
                axes[row, col].plot(angle, mean_difference(data, tuple(selection), coord),
                                    color=color, lw=1.7, label=f"{offset:g} mm",
                                    gid=f"{rotation}_{coord}_{shift}_{offset}")
        axes[1, col].set_xlabel(f"Eye rotation {rotation.upper()} (deg)")
    for row, coord in enumerate(("Y", "X")):
        axes[row, 0].set_ylabel(f"Mean image {coord} difference (mm)")
    for axis in axes.flat:
        axis.set(xlim=(angle[0], angle[-1]), xticks=[-25, -15, 0, 15, 25])
        axis.grid(color="#D9D9D9", lw=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUTDIR / f"p2_finite_{rotation}_mean_pair_difference.svg")
    plt.close(fig)


def main():
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    if tuple(data["metadata"]["array_axes"]) != AXES:
        raise ValueError("Unexpected joint sweep axis order")
    plt.rcParams.update({"font.family": "Arial", "font.size": 13, "svg.fonttype": "none"})
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for rotation in ("ade", "bde"):
        plot(data, rotation)


if __name__ == "__main__":
    main()
