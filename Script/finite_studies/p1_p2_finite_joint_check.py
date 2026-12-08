"""Check staged P1/P2 calibration and native-spot tracking against saved CODE V data."""

import argparse
import csv
from pathlib import Path

import numpy as np

from p1_finite_analytic_calibration import OUTPUT, REFERENCE
from p1_finite_pose_precision import PRECISION_FIXTURE, gaze_distance_arcmin, load_grid, local_precision
from p1_p2_finite_calibration import (
    BACK_CHANNELS, BIO_NAMES, FRONT_CHANNELS, Cornea, JointPoseEstimator, biometry_jacobian,
    calibrate_cornea, calibration_covariance, native_spots, pose_jacobian,
)


from p1_p2_finite_calibration import measured_channels


def rms(value):
    return np.sqrt(np.mean(np.square(value)))


def field_precision(poses, eye, noise_nm):
    groups = []
    clear = []
    xy = []
    for start in range(0, len(poses), 512):
        batch = poses[start:start+512]
        pos, visible, jac = pose_jacobian(batch, eye)
        metrics = local_precision(jac.reshape(len(batch), 16, 4), visible, batch[:, 1], noise_nm)
        groups.append(metrics)
        clear.append(visible)
        xy.append(pos)
    return tuple(np.concatenate(value) for value in zip(*groups)), np.concatenate(clear), np.concatenate(xy)


def write_field(path, poses, visible, metrics, noise_nm):
    rank, _, std, gaze, worst, translation = metrics
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ade_deg", "bde_deg", "xde_mm", "yde_mm", "number_visible_p1",
                         "number_visible_p2", "rank", "centroid_noise_nm", "ade_sd_arcmin",
                         "bde_sd_arcmin", "xde_sd_um", "yde_sd_um", "gaze_rms_arcmin",
                         "gaze_worst_axis_sd_arcmin", "translation_rms_um"))
        for i, pose in enumerate(poses):
            writer.writerow((*pose, visible[i, :4].sum(), visible[i, 4:].sum(), rank[i],
                             noise_nm, *std[i], gaze[i], worst[i], translation[i]))


def plot_field(path, axes, metrics, noise_nm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch

    rank, _, _, g, _, t = metrics
    x, y, a, b = axes
    shape = tuple(map(len, axes))
    center = (np.flatnonzero(x == 0).item(), np.flatnonzero(y == 0).item())
    gaze = g.reshape(shape)
    complete = (rank.reshape(shape) == 4).all(axis=(0, 1))
    worst = np.full(gaze.shape[-2:], np.nan)
    worst[complete] = np.max(gaze[:, :, complete], axis=(0, 1))
    central_g = gaze[center]
    shared = Normalize(vmin=0, vmax=1)
    panels = (
        (central_g, "Gaze at zero translation", "2D gaze RMS (arcmin)", shared),
        (worst, "Worst of nine translations", "2D gaze RMS (arcmin)", shared),
        (t.reshape(shape)[center], "Translation at zero shift", "2D translation RMS (µm)", None),
    )
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.8))
    fig.subplots_adjust(left=.06, right=.96, bottom=.23, top=.81, wspace=.48)
    for i, (ax, (values, title, label, norm)) in enumerate(zip(axs, panels)):
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#dadada")
        if i < 2:
            cmap.set_over("#bf461f")
        mesh = ax.pcolormesh(b, a, np.ma.masked_invalid(values), shading="nearest",
                             cmap=cmap, norm=norm)
        ax.set(xlabel="BDE (deg)", ylabel="ADE (deg)", title=title, aspect="equal")
        fig.colorbar(mesh, ax=ax, label=label, shrink=.87, extend="max" if i < 2 else "neither")
    legend = [Patch(facecolor="#dadada", label="Insufficient visible spots"),
              Patch(facecolor="#bf461f", label="Gaze RMS above 1 arcmin")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=2, frameon=False)
    fig.suptitle(f"Joint gaze and translation from native P1 and P2 · centroid noise {noise_nm:g} nm")
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def radial_precision(cov, bde_deg):
    return (np.sqrt(np.cos(np.deg2rad(bde_deg))**2 * cov[0, 0] + cov[1, 1]),
            np.sqrt(cov[2, 2] + cov[3, 3]))


def uncertainty_at_bases(poses, eye, bio_cov, noise_nm):
    pairs = []
    for pose in poses:
        _, visible, jac = pose_jacobian(pose, eye)
        jp = jac[visible].reshape(-1, 4)
        jb = biometry_jacobian(pose, eye)[visible].reshape(-1, 6)
        gain = np.linalg.pinv(jp)
        conditional = (noise_nm/1000)**2 * (gain @ gain.T)
        # The actual estimator minimizes unweighted raw detector residuals.
        # A calibrated geometry error is shared across spots and tracking frames.
        transfer = gain @ jb
        total = conditional + transfer @ bio_cov @ transfer.T
        pairs.append((*radial_precision(conditional, pose[1]), *radial_precision(total, pose[1])))
    return np.asarray(pairs)


def check_noisy_frames(estimator, poses, observations_mm, visible, output_dir, noise_nm, trials):
    """Blindly solve each noisy frame, keeping unsuccessful trials in the output."""
    rng = np.random.default_rng(20261207)
    path = output_dir / "p1_p2_joint_pose_noise_trials.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("ade_deg", "bde_deg", "xde_mm", "yde_mm", "trial", "centroid_noise_nm",
                         "gaze_error_arcmin", "translation_error_um", "solver_status"))
        for pose, xy, mask in zip(poses, observations_mm, visible):
            angle_errors, shift_errors = [], []
            for trial in range(1, trials + 1):
                noisy_xy = xy + rng.normal(0.0, noise_nm * 1e-6, size=xy.shape)
                try:
                    fit = estimator.estimate(np.where(mask[:, None], noisy_xy, np.nan))
                except (RuntimeError, ValueError) as exc:
                    writer.writerow((*pose, trial, noise_nm, "", "", str(exc)))
                    continue
                angle = gaze_distance_arcmin(fit.pose[None, :], pose[None, :])[0]
                shift = 1000 * np.linalg.norm(fit.pose[2:] - pose[2:])
                angle_errors.append(angle)
                shift_errors.append(shift)
                writer.writerow((*pose, trial, noise_nm, angle, shift, "ok"))
            if angle_errors:
                angle_rms = np.sqrt(np.mean(np.square(angle_errors)))
                shift_rms = np.sqrt(np.mean(np.square(shift_errors)))
                print(f"Noisy pose {pose.tolist()}, {len(angle_errors)}/{trials} solved,"
                      f" gaze RMS {angle_rms:.3f} arcmin, translation RMS {shift_rms:.3f} µm.", flush=True)
            else:
                print(f"Noisy pose {pose.tolist()}, 0/{trials} solved.", flush=True)


def run(reference_path, output_dir, noise_nm, noise_trials=0):
    if noise_trials < 0:
        raise ValueError("The number of noise trials must be nonnegative.")
    if not np.isfinite(noise_nm) or noise_nm <= 0:
        raise ValueError("Use a positive, finite noise standard deviation in nm.")
    output_dir.mkdir(parents=True, exist_ok=True)
    axes, poses, ref_um = load_grid(reference_path, FRONT_CHANNELS + BACK_CHANNELS)
    ref_mm = ref_um.reshape(len(poses), 8, 2)/1000
    targets = (-20, -10, 0, 10, 20)
    train = np.all(poses[:, 2:] == 0, axis=1) & np.isin(poses[:, 0], targets) & np.isin(poses[:, 1], targets)
    if train.sum() != 25:
        raise ValueError("The test requires its 25 centered calibration targets.")
    cal = poses[train]
    # In this synthetic data the aperture mask supplies the observed spot IDs.
    # The fit receives only the measured image coordinates and the known gazes.
    _, detected = native_spots(cal, Cornea())
    p1, p2 = measured_channels(ref_mm[train], detected)
    initial = Cornea(front_radius_mm=8.0, front_conic=-.4, pivot_depth_mm=14.5,
                     back_radius_mm=6.8, back_conic=-.10, thickness_mm=.60)
    recovered = calibrate_cornea(cal[:, 0], cal[:, 1], p1, p2, initial)
    cov = calibration_covariance(cal, recovered, detected, noise_nm)
    print(f"Recovered eye: {recovered}", flush=True)
    print(f"Biometry SDs ({', '.join(BIO_NAMES)}): {np.sqrt(np.diag(cov))}", flush=True)

    estimator = JointPoseEstimator(recovered)
    with np.load(PRECISION_FIXTURE) as data:
        truth = data["poses"][:, [2, 3, 0, 1]]
        observations = data["obs_um"].reshape(-1, 8, 2)/1000
    # Saved fixture is a separate CODE V trace. Only its neutral base has the
    # same pose as a calibration target. The other 23 poses are off-grid.
    _, seen = native_spots(truth, Cornea())
    results = [estimator.estimate(np.where(mask[:, None], xy, np.nan))
               for xy, mask in zip(observations, seen)]
    estimates = np.stack([r.pose for r in results])
    angle_err = gaze_distance_arcmin(estimates, truth)
    shift_err = 1000*np.linalg.norm(estimates[:, 2:] - truth[:, 2:], axis=1)
    with (output_dir/"p1_p2_joint_pose_recovery.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        labels = ("ade_deg", "bde_deg", "xde_mm", "yde_mm")
        writer.writerow((*labels, *["estimated_" + s for s in labels], "gaze_error_arcmin",
                         "translation_error_um", "sensor_residual_rms_um", "rank"))
        for q, fitted, ae, te in zip(truth, results, angle_err, shift_err):
            writer.writerow((*q, *fitted.pose, ae, te, fitted.residual_rms_um, fitted.rank))
    unseen = ~np.all(truth[:, None, :2] == cal[None, :, :2], axis=-1).any(axis=1)
    print(f"{len(truth)} separately traced records, {unseen.sum()} at gaze pairs outside calibration."
          f" Max gaze error {angle_err.max():.6g} arcmin,"
          f" max translation error {shift_err.max():.6g} µm.", flush=True)
    base_uncertainty = uncertainty_at_bases(truth[::6], recovered, cov, noise_nm)
    print("Four base poses: conditional gaze (arcmin), translation (µm),"
          " then including sequential calibration noise:", flush=True)
    print(base_uncertainty, flush=True)
    with (output_dir/"p1_p2_joint_calibration_uncertainty.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("ade_deg", "bde_deg", "xde_mm", "yde_mm", "centroid_noise_nm",
                         "conditional_gaze_rms_arcmin", "conditional_translation_rms_um",
                         "total_gaze_rms_arcmin", "total_translation_rms_um"))
        for p, row in zip(truth[::6], base_uncertainty):
            writer.writerow((*p, noise_nm, *row))
    if noise_trials:
        check_noisy_frames(estimator, truth[::6], observations[::6], seen[::6],
                           output_dir, noise_nm, noise_trials)

    metrics, visible, model_xy = field_precision(poses, recovered, noise_nm)
    rank, _, _, gaze, _, trans = metrics
    xy_error_nm = 1e6*np.linalg.norm(model_xy - ref_mm, axis=-1)
    independent = visible & ~train[:, None]
    print(f"Forward check outside the 25 calibration poses ({independent.sum()} visible rays):"
          f" RMS {rms(xy_error_nm[independent]):.6g} nm, max {xy_error_nm[independent].max():.6g} nm.")
    full = rank == 4
    print(f"Four-parameter rank at {full.sum()} of {len(poses)} poses."
          f" Sub-arcminute gaze RMS at {np.sum(full & (gaze < 1))}.")
    for label, values in (("gaze RMS arcmin", gaze), ("translation RMS µm", trans)):
        print(f"{label}: full-rank median/P95/max {np.percentile(values[full], [50, 95, 100])}.")
    write_field(output_dir/"p1_p2_joint_pose_precision.csv", poses, visible, metrics, noise_nm)
    plot_field(output_dir/"p1_p2_joint_pose_precision.svg", axes, metrics, noise_nm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--noise-nm", type=float, default=50.0)
    parser.add_argument("--noise-trials", type=int, default=0,
                        help="Number of blind noisy inversions per fixture base pose.")
    args = parser.parse_args()
    run(args.reference, args.output_dir, args.noise_nm, args.noise_trials)
