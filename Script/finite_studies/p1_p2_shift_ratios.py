"""Compare local P1 and P2 shifts with the calibrated finite-eye model.

Run from the repository root: python Script/finite_studies p1_p2_shift_ratios
Use --metric p2-over-p1 or --metric separation-angle for the other views.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.scale import SymmetricalLogTransform

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))  # Also allow direct execution from finite_studies/.
from p2_finite_native import NativeTracker, SPOT_NAMES


ROOT = SCRIPT_DIR.parent
MODEL = ROOT / "runs/p2_finite/calibrated_cornea.json"
OUTPUT = ROOT / "runs/p2_finite_normal_plot/p1_p2_shift_ratios.svg"
ANGLES = np.arange(-25.0, 26.0)
OUTPUTS = {
    "p1-over-p2": OUTPUT,
    "p2-over-p1": OUTPUT.with_name("p2_p1_shift_ratios.svg"),
    "separation-angle": OUTPUT.with_name("p1_p2_motion_separation.svg"),
}
OFFSETS = ((-1, "#0072B2", "o"), (0, "#009E73", "s"), (1, "#D55E00", "^"))
POSE_AXES = ("ade", "bde", "xde", "yde")
# Same camera and source field for both members of every pair.
VIEWS = (("p11", "p21"), ("p12", "p22"))
P1 = [SPOT_NAMES.index(f"{front}/F{field}") for front, _ in VIEWS for field in (1, 2)]
P2 = [SPOT_NAMES.index(f"{back}/F{field}") for _, back in VIEWS for field in (1, 2)]


def paired_gains(tracker, rotation, sensor_axis, translation, offset_axis, offset, angles=ANGLES):
    """Signed derivatives for rotation and matched-axis translation at each base pose."""
    pose = np.zeros(4)  # ADE (deg), BDE (deg), XDE (mm), YDE (mm)
    pose[offset_axis] = offset
    front = np.empty((len(angles), len(P1), 2))
    back = np.empty_like(front)
    for i, angle in enumerate(angles):
        pose[rotation] = angle
        _, visible, jacobian = tracker.linearize(pose)
        gains = jacobian[:, sensor_axis, :][:, [rotation, translation]]
        paired = (visible[P1] & visible[P2])[:, None]
        front[i] = np.where(paired, gains[P1], np.nan)
        back[i] = np.where(paired, gains[P2], np.nan)
    return front, back


def sign_crossings(values, valid):
    return np.flatnonzero(valid[:-1] & valid[1:] & (np.signbit(values[:-1]) != np.signbit(values[1:])))


def interpolated_zeros(angles, values, crossings):
    fraction = -values[crossings] / (values[crossings + 1] - values[crossings])
    return angles[crossings] + fraction * (angles[crossings + 1] - angles[crossings])


def ratio_curve(angles, numerator, denominator):
    """Separate the two branches of a signed ratio at denominator zeros."""
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    ratios = np.full_like(angles, np.nan, dtype=float)
    np.divide(numerator, denominator, out=ratios, where=valid)
    crossings = sign_crossings(denominator, valid)
    zeros = interpolated_zeros(angles, denominator, crossings)
    zeros = np.r_[zeros, angles[np.isfinite(numerator) & (denominator == 0)]]
    return np.insert(angles, crossings + 1, np.nan), np.insert(ratios, crossings + 1, np.nan), zeros


def zero_response_between_samples(angles, p1, p2):
    """Find a zero of the interpolated two-spot vector between opposite endpoints."""
    lengths = np.hypot(p1, p2)
    cross = p1[:-1] * p2[1:] - p2[:-1] * p1[1:]
    dot = p1[:-1] * p1[1:] + p2[:-1] * p2[1:]
    roundoff = 16 * np.finfo(float).eps * lengths[:-1] * lengths[1:]
    intervals = np.flatnonzero((dot < 0) & (np.abs(cross) <= roundoff))
    fraction = lengths[intervals] / (lengths[intervals] + lengths[intervals + 1])
    return intervals, angles[intervals] + fraction * (angles[intervals + 1] - angles[intervals])


def separation_curve(angles, front, back):
    """Acute angle between the signed (P1, P2) rotation and translation vectors."""
    r1, t1 = front.T
    r2, t2 = back.T
    det = r1 * t2 - r2 * t1
    dot = r1 * t1 + r2 * t2
    valid = np.isfinite(det) & np.isfinite(dot) & ((det != 0) | (dot != 0))
    alpha = np.full_like(angles, np.nan, dtype=float)
    alpha[valid] = np.degrees(np.arctan2(np.abs(det[valid]), np.abs(dot[valid])))
    x = [angles]
    y = [alpha]
    undefined = np.zeros(len(angles) - 1, dtype=bool)
    breaks = []
    for p1, p2 in ((r1, r2), (t1, t2)):
        intervals, roots = zero_response_between_samples(angles, p1, p2)
        undefined[intervals] = True
        breaks.extend(roots)
    roots = np.unique(breaks)
    x.append(roots)
    y.append(np.full(len(roots), np.nan))
    # A genuine 90° peak can lie between sampled gazes. Locate the signed dot
    # zero, preserving the gap wherever a whole response has no direction.
    for values, extremum in ((dot, 90.0), (det, 0.0)):
        crossings = sign_crossings(values, valid & (values != 0))
        crossings = crossings[~undefined[crossings]]
        roots = interpolated_zeros(angles, values, crossings)
        x.append(roots)
        y.append(np.full(len(roots), extremum))
    x, y = np.concatenate(x), np.concatenate(y)
    order = np.argsort(x)
    return x[order], y[order]


def plot_samples(ax, x, y, color, marker, offset_number, motion, gid, marker_stride=1):
    good = np.isfinite(y)
    ends = np.r_[True, ~good[:-1]] | np.r_[~good[1:], True]
    # Stagger markers so that offsets remain identifiable where curves coincide.
    regular = (np.arange(len(y)) - (3 * offset_number + motion) * marker_stride) % (10 * marker_stride) == 0
    marks = np.flatnonzero(good & (regular | ends)).tolist()
    ax.plot(x, y, color=color, ls=("-", "--")[motion], lw=1.55,
            marker=marker, markevery=marks, ms=3.5, mfc="white", mew=0.85, gid=gid)


def main(metric="p1-over-p2"):
    separation = metric == "separation-angle"
    reciprocal = metric == "p2-over-p1"
    numerator, denominator = ("P2", "P1") if reciprocal else ("P1", "P2")
    angles = np.linspace(ANGLES[0], ANGLES[-1], 501) if separation else ANGLES
    plt.rcParams.update({"font.family": "Arial", "font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 12.5), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.092, right=0.983, bottom=0.119, top=0.845,
                        hspace=0.34, wspace=0.12)

    with NativeTracker.from_file(MODEL) as tracker:
        # Match sensor Y: ADE rotation vs YDE translation; sensor X: BDE vs XDE.
        for rotation, sensor_axis, translation in ((0, 1, 3), (1, 0, 2)):
            for block, offset_axis in enumerate((3, 2)):  # YDE left, XDE right
                for offset_number, (offset, color, marker) in enumerate(OFFSETS):
                    front, back = paired_gains(tracker, rotation, sensor_axis, translation, offset_axis, offset, angles)
                    for pair in range(len(P1)):
                        view, field = divmod(pair, 2)
                        ax = axes[2 * rotation + view, 2 * block + field]
                        base_gid = (f"{POSE_AXES[rotation]}_{POSE_AXES[offset_axis]}{offset:+d}_"
                                    f"v{view+1}_f{field+1}")
                        if separation:
                            x, y = separation_curve(angles, front[:, pair], back[:, pair])
                            plot_samples(ax, x, y, color, marker, offset_number, 0,
                                         f"{base_gid}_separation", marker_stride=10)
                            continue
                        for motion, parameter in enumerate((rotation, translation)):
                            p1, p2 = front[:, pair, motion], back[:, pair, motion]
                            n, d = (p2, p1) if reciprocal else (p1, p2)
                            x, y, zeros = ratio_curve(angles, n, d)
                            gid = f"{base_gid}_{POSE_AXES[parameter]}"
                            plot_samples(ax, x, y, color, marker, offset_number, motion, gid)
                            if len(zeros):
                                ax.vlines(zeros, 0, 0.13, transform=ax.get_xaxis_transform(), colors=color,
                                          lw=1.2, ls=":", gid=f"{gid}_{denominator.lower()}_zero")

    # Ratio panels are linear around equal spot motion, with tails for signed poles.
    tail = SymmetricalLogTransform(base=10, linthresh=0.5, linscale=1.6)
    inverse = tail.inverted()
    for row, row_axes in enumerate(axes):
        rotation_name = "ADE" if row < 2 else "BDE"
        for col, ax in enumerate(row_axes):
            ax.set_xlim(ANGLES[0], ANGLES[-1])
            ax.set_xticks([-25, -15, 0, 15, 25])
            ax.grid(color="#DADFE1", lw=0.65)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if separation:
                ax.set_ylim(0, 90 if row < 2 else 7)
                ax.set_yticks([0, 30, 60, 90] if row < 2 else [0, 2, 4, 6])
            elif row < 2:
                ax.set_yscale("function", functions=(
                    lambda r: tail.transform(r - 1), lambda q: inverse.transform(q) + 1))
                ax.set_yticks([-10, 0, 0.75, 1, 1.25, 5], ["−10", "0", "0.75", "1", "1.25", "5"])
            elif reciprocal:
                ax.set_yticks([1.05, 1.15, 1.25, 1.35, 1.40])
            else:
                ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
            if row in (1, 3):
                ax.tick_params(labelbottom=True)
                ax.set_xlabel(f"{rotation_name} (°)")
            if row == 0:
                ax.set_title(f"Field {1 + col % 2}", fontsize=12)
        front_name, back_name = VIEWS[row % 2]
        coord = "Y" if row < 2 else "X"
        if separation:
            pair_label = f"{front_name.upper()}, {back_name.upper()} · separation (°)"
        else:
            n_name, d_name = (back_name, front_name) if reciprocal else (front_name, back_name)
            pair_label = f"{n_name.upper()} / {d_name.upper()} shift ratio"
        row_axes[0].set_ylabel(f"{rotation_name} · sensor {coord}\n{pair_label}")

    title = ("Acute angle between rotation and translation responses" if separation
             else f"Local {numerator} / {denominator} shift ratio across eye rotation")
    fig.suptitle(title, x=0.54, y=0.976, fontsize=22, fontweight="bold")
    handles = [Line2D([], [], color=color, marker=marker, mfc="white", ms=5,
                      label=f"{offset:+d} mm" if offset else "0 mm")
               for offset, color, marker in OFFSETS]
    if not separation:
        handles.extend([Line2D([], [], color="#26353A", lw=1.8, label="Rotation"),
                        Line2D([], [], color="#26353A", lw=1.8, ls="--", label="Same-axis translation")])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.942),
               ncol=5, columnspacing=1.8, frameon=False, fontsize=12)
    for col, label in ((0, "YDE offset  ·  XDE = 0"), (2, "XDE offset  ·  YDE = 0")):
        left = axes[0, col].get_position().x0
        right = axes[0, col+1].get_position().x1
        fig.text((left + right) / 2, 0.880, label, ha="center", fontsize=15, fontweight="bold")
    if separation:
        caption = ("0° means the rotation and translation responses are proportional in either direction. "
                   "90° means their response directions are perpendicular.")
        detail = ("Compare ADE with YDE on sensor Y (0–90° scale) and BDE with XDE on sensor X (0–7° scale). "
                  "Precision also depends on the size of the spot shifts relative to noise.")
    else:
        caption = (f"Each ratio is the signed {numerator} slope divided by the {denominator} slope. "
                   "Compare ADE with YDE on sensor Y, and BDE with XDE on sensor X. The other rotation is 0°.")
        detail = (f"ADE ratio axes are linear from 0.5 to 1.5 with logarithmic tails. "
                  f"Dotted ticks mark a zero {denominator} slope. Curves stop when either spot leaves the aperture.")
    fig.text(0.092, 0.050, caption, fontsize=11)
    fig.text(0.092, 0.026, detail, fontsize=10, color="#435259")
    output = OUTPUTS[metric]
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=tuple(OUTPUTS), default="p1-over-p2")
    main(parser.parse_args().metric)
