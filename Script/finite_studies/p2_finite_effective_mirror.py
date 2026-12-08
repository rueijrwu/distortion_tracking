"""Test a single reflecting conic in air against native P2 CODE V sensor positions."""

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from p1_finite_analytic_calibration import Eye, OUTPUT, REFERENCE, bench_geometry, predict_p1, trace_chief_ray
from p1_finite_pose_precision import PRECISION_FIXTURE, gaze_distance_arcmin, load_grid
from p2_finite_direct import ARMS, CHANNELS, Cornea, ReverseP2Path


NOMINAL = Cornea()
PIVOT, CLEAR_RADIUS = NOMINAL.pivot_depth_mm, NOMINAL.clear_radius_mm


@dataclass(frozen=True)
class Mirror:
    radius: float = NOMINAL.back_radius_mm
    conic: float = NOMINAL.back_conic
    vertex: float = NOMINAL.thickness_mm
    pivot: float = PIVOT


def mirror_positions(pose, mirror):
    """All four native XY predictions in µm. One rigid conic is common to all channels."""
    a, b, tx, ty = np.moveaxis(np.asarray(pose), -1, 0)
    # Translate the origin to the effective neutral vertex. The pivot remains
    # specified in the physical anterior-vertex frame, in mm behind that vertex.
    vertex = np.array([0.0, 0.0, mirror.vertex])
    eye = Eye(mirror.radius, mirror.conic, mirror.pivot - mirror.vertex)
    positions = []
    for view, field in CHANNELS:
        source, camera = bench_geometry(ARMS[view], field)
        camera = replace(camera, stop_xyz_mm=camera.stop_xyz_mm - vertex)
        ray = trace_chief_ray(a, b, source - vertex, camera, eye, xde_mm=tx, yde_mm=ty)
        positions.append(1000 * ray.sensor_xy_mm)
    return np.stack(positions, axis=-2)


def reference_apertures(poses, codev_um):
    """Use the stored SI direction to check real apertures, independently of the mirror fit."""
    footprints, closure_um = [], []
    for column, (view, field) in enumerate(CHANNELS):
        path = ReverseP2Path(poses, view, field, NOMINAL)
        miss, radii = path.propagate(codev_um[:, column] / (1000 * path.scale))
        closure_um.append(1000 * np.linalg.norm(miss, axis=-1))
        footprints.append(radii)
    return np.stack(footprints, axis=1), np.stack(closure_um, axis=1)


def fit_mirror(poses, observations, visible, free_pivot=False):
    def unpack(x):
        return Mirror(*x) if free_pivot else Mirror(*x, PIVOT)

    def residual(x):
        return (mirror_positions(poses, unpack(x)) - observations)[visible].ravel()

    starts = (Mirror(), Mirror(7.77, -0.15, 0.0, 14.5))
    # Broad bounds keep trial surfaces on the convex, physical branch. Report
    # any active bound instead of interpreting a constrained answer as unique.
    lo = [3.0, -5.0, -3.0, 7.0]
    hi = [15.0, 1.0, 4.0, 25.0]
    n = 4 if free_pivot else 3
    solutions = []
    for start in starts:
        initial = (start.radius, start.conic, start.vertex, start.pivot)
        result = least_squares(residual, initial[:n], bounds=(lo[:n], hi[:n]), x_scale="jac",
                               jac="3-point", ftol=1e-12, xtol=1e-12, gtol=1e-11)
        if result.success:
            solutions.append(result)
    if not solutions:
        raise RuntimeError("No common single-mirror fit converged.")
    best = min(solutions, key=lambda sol: sol.cost)
    spread = max(np.max(np.abs(sol.x - best.x)) for sol in solutions)
    print(f"{n}-parameter fit, start-to-start parameter difference {spread:.3g},"
          f" active bounds {best.active_mask}.")
    return unpack(best.x)


def sensor_metrics(error, mask):
    lengths = np.linalg.norm(error, axis=-1)[mask]
    rms = np.sqrt(np.mean(lengths**2))
    return rms, np.median(lengths), np.percentile(lengths, 95), np.max(lengths)


def save_figure(path, axes, reference, predictions, visible):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y, ade, bde = axes
    shape = tuple(map(len, axes))
    center = (np.flatnonzero(x == 0).item(), np.flatnonzero(y == 0).item())
    ref = reference.reshape(shape + (4, 2))[center]
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.1), constrained_layout=True)
    zero_a = np.flatnonzero(ade == 0).item()
    axs[0].plot(bde[::3], ref[zero_a, ::3, 0, 0], "o", ms=4, mfc="none", color="black",
                label="CODE V")
    for name, style in (("posterior in air", "--"), ("effective, shared pivot", "-")):
        xy = predictions[name].reshape(shape + (4, 2))[center]
        axs[0].plot(bde, xy[zero_a, :, 0, 0], style, label=name)
    axs[0].set(xlabel="BDE (deg)", ylabel="P21 F1 image X (µm)", title="ADE = 0°, centered eye")
    axs[0].grid(color="#d9d9d9", linewidth=.7)
    axs[0].legend(fontsize=8)
    for ax, name, title in zip(axs[1:], ("posterior in air", "effective, shared pivot"),
                               ("Actual posterior conic in air", "Fitted single mirror")):
        err = np.linalg.norm(predictions[name] - reference, axis=-1)
        peak = np.max(np.where(visible, err, -np.inf), axis=-1)
        masked = np.ma.masked_invalid(np.where(np.isfinite(peak), peak, np.nan).reshape(shape)[center])
        mesh = ax.pcolormesh(bde, ade, masked, shading="nearest", cmap="viridis", vmin=0)
        ax.set(xlabel="BDE (deg)", ylabel="ADE (deg)", title=title, aspect="equal")
        ax.set_facecolor("#d9d9d9")
        fig.colorbar(mesh, ax=ax, label="Maximum visible XY error (µm)", shrink=.85)
    fig.savefig(path, format="svg")
    plt.close(fig)


def pose_bias(mirror):
    """Local systematic pose error from using exact P1 and a single-mirror P2, with no noise."""
    with np.load(PRECISION_FIXTURE) as data:
        truth = data["poses"][::6][:, [2, 3, 0, 1]]
        observations = data["obs_um"][::6]
    errors = []
    for p, observed in zip(truth, observations):
        def residual(q):
            a, b, tx, ty = q
            front = [1000 * predict_p1(a, b, view, field, xde_mm=tx, yde_mm=ty).sensor_xy_mm
                     for view in ("p11", "p12") for field in (1, 2)]
            return np.concatenate((*front, mirror_positions(q, mirror).ravel())) - observed
        # Starting at known truth isolates local deterministic error of the approximate model.
        fit = least_squares(residual, p, x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-11)
        if not fit.success:
            raise RuntimeError(fit.message)
        errors.append((float(gaze_distance_arcmin(fit.x, p)), 1000*np.linalg.norm(fit.x[2:] - p[2:])))
    return np.array(errors)


def run(reference_path, output_dir):
    axes, poses, reference_flat = load_grid(reference_path, CHANNELS)
    reference = reference_flat.reshape(-1, 4, 2)
    footprint, closure = reference_apertures(poses, reference)
    # S4 and S5 have CIR 5 mm. The return duplicate S6 picks up S4's
    # profile only and has no user aperture in this particular CODE V lens.
    visible = np.max(footprint[..., :2], axis=-1) <= CLEAR_RADIUS
    print(f"Reference reverse-path miss at the finite source: RMS {np.sqrt(np.mean(closure**2)):.6g}"
          f" µm, max {closure.max():.6g} µm. Visible {visible.sum()}/{visible.size}.")
    centered = np.all(poses[:, 2:] == 0, axis=1)
    nodes = (-20, -10, 0, 10, 20)
    train = centered & np.isin(poses[:, 0], nodes) & np.isin(poses[:, 1], nodes)
    held = centered & ~train
    if train.sum() != 25:
        raise ValueError("The nominal calibration check requires its 25 specified gaze targets.")
    models = {"posterior in air": Mirror()}
    for label, free in (("effective, shared pivot", False), ("effective, free pivot", True)):
        models[label] = fit_mirror(poses[train], reference[train], visible[train], free)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = output_dir / "p2_effective_mirror_comparison.csv"
    predictions = {}
    sets = {"25 training gazes": train, "held-out centered gazes": held, "nonzero XY shifts": ~centered}
    with summaries.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "set", "radius_mm", "conic", "vertex_depth_mm", "pivot_depth_mm",
                         "visible_rays", "xy_rms_um", "xy_median_um", "xy_p95_um", "xy_max_um"))
        for label, mirror in models.items():
            print(f"{label}: {mirror}")
            xy = np.concatenate([mirror_positions(poses[i:i+1024], mirror)
                                 for i in range(0, len(poses), 1024)])
            predictions[label] = xy
            for set_name, use in sets.items():
                mask = visible & use[:, None]
                metrics = sensor_metrics(xy - reference, mask)
                writer.writerow((label, set_name, mirror.radius, mirror.conic, mirror.vertex, mirror.pivot,
                                 mask.sum(), *metrics))
                print(f"  {set_name} ({mask.sum()} rays) RMS/median/P95/max XY error in µm: {metrics}")
            if label.startswith("effective"):
                print(f"  noiseless 4-pose local error [gaze arcmin, translation µm]: {pose_bias(mirror)}")
    figure = output_dir / "p2_effective_mirror_comparison.svg"
    save_figure(figure, axes, reference, predictions, visible)
    print(summaries)
    print(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.reference, args.output_dir)
