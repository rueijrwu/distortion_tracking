"""Plot same-field image-position differences over the two single-axis rotation slices."""

import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from p2_finite_four_zoom_position_grid import COLORS, INPUT, LINESTYLES, MARKERS, ROOT


COLUMNS = (("yde", "p11", "p21"), ("yde", "p12", "p22"),
           ("xde", "p11", "p21"), ("xde", "p12", "p22"))
AXES = ("xde_mm", "yde_mm", "ade_deg", "bde_deg")
OUTDIR = ROOT / "runs/p2_finite_normal_plot"


def plot(data, rotation, field_mean=False):
    angle_key = f"{rotation}_deg"
    angle = data[angle_key]
    center = [np.flatnonzero(data[key] == 0).item() for key in AXES]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True, sharey="row",
                             layout="constrained")
    for col, (shift, first, second) in enumerate(COLUMNS):
        shift_key = f"{shift}_mm"
        axes[0, col].set_title(f"{first.upper()} − {second.upper()}\n{shift.upper()} sweep")
        for offset, color in COLORS.items():
            selection = center.copy()
            selection[AXES.index(shift_key)] = np.flatnonzero(data[shift_key] == offset).item()
            selection[AXES.index(angle_key)] = slice(None)
            index = tuple(selection)
            for name in (first, second):
                for field in (1, 2):
                    if data[f"{name}_f{field}_rer"][index].any():
                        raise ValueError(f"Failed ray for {name} F{field} at {shift}={offset}")
            for row, coord in enumerate(("y", "x")):
                diffs = [data[f"{first}_f{field}_{coord}_mm"][index]
                         - data[f"{second}_f{field}_{coord}_mm"][index] for field in (1, 2)]
                if not np.isfinite(diffs).all():
                    raise ValueError(f"Nonfinite {coord} difference for {first}, {second}")
                if field_mean:
                    axes[row, col].plot(angle, np.mean(diffs, axis=0), color=color, lw=1.6,
                                        gid=f"{rotation}_{coord}_{first}_{second}_mean_{shift}_{offset}")
                    continue
                for field, diff in enumerate(diffs, 1):
                    axes[row, col].plot(angle, diff, color=color, ls=LINESTYLES[field], lw=1.6,
                                        marker=MARKERS[field], markerfacecolor="white", markersize=3.5,
                                        markevery=(2 if field == 1 else 6, 9),
                                        gid=f"{rotation}_{coord}_{first}_{second}_f{field}_{shift}_{offset}")
        axes[1, col].set_xlabel(f"Eye rotation {rotation.upper()} (deg)")
    for row, coord in enumerate(("Y", "X")):
        label = f"Image {coord} difference (mm)"
        axes[row, 0].set_ylabel(f"Field-averaged\n{label}" if field_mean else label)
    for axis in axes.flat:
        axis.set(xlim=(angle[0], angle[-1]), xticks=[-25, -15, 0, 15, 25])
        axis.grid(color="#D9D9D9", lw=0.7)
    handles = [Line2D([], [], color=color, label=f"{offset:+d} mm" if offset else "0 mm")
               for offset, color in COLORS.items()]
    if not field_mean:
        handles.extend(Line2D([], [], color="#333333", ls=style, marker=MARKERS[field],
                              markerfacecolor="white", label=f"F{field}")
                       for field, style in LINESTYLES.items())
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    mode = "field_mean" if field_mean else "field"
    fig.savefig(OUTDIR / f"p2_finite_{rotation}_{mode}_difference_grid.svg")
    plt.close(fig)


def main(field_mean=False):
    with INPUT.open("rb") as stream:
        data = pickle.load(stream)
    if tuple(data["metadata"]["array_axes"]) != AXES:
        raise ValueError("Unexpected joint sweep axis order")
    plt.rcParams.update({"font.family": "Arial", "font.size": 13, "svg.fonttype": "none"})
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for rotation in ("ade", "bde"):
        plot(data, rotation, field_mean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-mean", action="store_true", help="Average F1 and F2 at each pose")
    main(parser.parse_args().field_mean)
