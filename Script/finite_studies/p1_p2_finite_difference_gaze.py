"""P1 minus P2 versus gaze at the zero-translation calibration position."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from p1_finite_analytic_calibration import OUTPUT, REFERENCE
from p1_finite_pose_precision import PRECISION_FIXTURE, gaze_distance_arcmin, load_grid
from p1_p2_finite_calibration import JointPoseEstimator, native_spots, pose_jacobian
from p1_p2_finite_offgrid_check import CHANNELS, fit_reference_eye


def gaze_pose(gaze_deg):
    angles = np.asarray(gaze_deg, dtype=float)
    if angles.shape[-1] != 2:
        raise ValueError("Supply ADE and BDE in degrees.")
    return np.concatenate((angles, np.zeros_like(angles)), axis=-1)


def paired_difference(xy_mm, visible):
    """P11−P21 F1/F2, then P12−P22 F1/F2, with a mask for complete pairs."""
    valid = visible[..., :4] & visible[..., 4:]
    return xy_mm[..., :4, :] - xy_mm[..., 4:, :], valid


def gaze_to_difference(gaze_deg, cornea):
    """Predict the four two-dimensional P1−P2 measurements at zero XDE and YDE."""
    return paired_difference(*native_spots(gaze_pose(gaze_deg), cornea))


class DifferenceGazeEstimator:
    """Invert the zero-translation physical gaze map on the ±25 degree domain."""

    def __init__(self, cornea):
        self.cornea = cornea
        angles = np.arange(-25, 26, 5)
        self.grid = np.stack(np.meshgrid(angles, angles, indexing="ij"), axis=-1).reshape(-1, 2)
        self.native_xy, self.native_clear = native_spots(gaze_pose(self.grid), cornea)
        self.values, self.visible = paired_difference(self.native_xy, self.native_clear)

    def estimate(self, measured_difference_mm):
        return self._fit(np.asarray(measured_difference_mm, dtype=float), use_differences=True)

    def estimate_spots(self, measured_xy_mm):
        """Estimate just ADE and BDE from native spots, with XDE and YDE fixed to zero."""
        return self._fit(np.asarray(measured_xy_mm, dtype=float), use_differences=False)

    def _fit(self, measured, use_differences):
        grid_xy, grid_clear = ((self.values, self.visible) if use_differences
                               else (self.native_xy, self.native_clear))
        if measured.shape != grid_xy.shape[1:]:
            raise ValueError(f"Expected {grid_xy.shape[1]} XY observations in mm.")
        valid = np.all(np.isfinite(measured), axis=1)
        if not valid.any():
            raise ValueError("Gaze requires a visible image measurement.")
        score = np.sum((grid_xy[:, valid] - measured[valid])**2, axis=(1, 2))
        allowed = np.isfinite(score) & np.all(grid_clear[:, valid], axis=1)
        if not allowed.any():
            allowed = np.isfinite(score)
        if not allowed.any():
            raise ValueError("No finite optical prediction for the supplied pairs.")
        score = np.where(allowed, score, np.inf)
        start = self.grid[np.argmin(score)]
        cached, residual, jac = None, None, None

        def evaluate(gaze):
            nonlocal cached, residual, jac
            if cached is None or not np.array_equal(gaze, cached):
                xy, vis, j = pose_jacobian(gaze_pose(gaze), self.cornea)
                j = j[..., :2]
                if use_differences:
                    xy, _ = paired_difference(xy, vis)
                    j = j[:4] - j[4:]
                residual = (1000 * (xy[valid] - measured[valid])).ravel()
                jac = 60 * j[valid].reshape(-1, 2)
                cached = gaze.copy()
            return residual, jac

        fit = least_squares(lambda g: evaluate(g)[0], start, jac=lambda g: evaluate(g)[1],
                            bounds=(-25, 25), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
        _, clear = native_spots(gaze_pose(fit.x), self.cornea)
        if use_differences:
            clear = clear[:4] & clear[4:]
        if not fit.success or not np.all(clear[valid]) or np.linalg.matrix_rank(fit.jac, tol=1e-7) < 2:
            raise RuntimeError("No in-aperture solution constrained both gaze angles.")
        return fit.x


def weighted_gaze_precision(j, visible, bde_deg, noise_nm, difference_weight, fixed_translation):
    """Actual noise covariance for weighted least squares in orthonormal pair coordinates.

    A weight of 1 uses all raw information. Infinity retains only complete differences.
    The raw-coordinate detector noise is independent with equal variance.
    """
    if difference_weight < 0 or np.isnan(difference_weight):
        raise ValueError("Use a nonnegative weight on the difference cost.")
    npar = 2 if fixed_translation else 4
    front, back = j[..., :4, :, :npar], j[..., 4:, :, :npar]
    fv, bv = visible[..., :4], visible[..., 4:]
    paired = (fv & bv)[..., None, None]
    basis = np.concatenate(((front + back) * paired / np.sqrt(2),
                            (front - back) * paired / np.sqrt(2),
                            front * (fv & ~bv)[..., None, None],
                            back * (bv & ~fv)[..., None, None]), axis=-3)
    basis = basis.reshape((*basis.shape[:-3], 32, npar))
    weights = np.ones(32) if np.isfinite(difference_weight) else np.zeros(32)
    weights[8:16] = np.sqrt(difference_weight) if np.isfinite(difference_weight) else 1
    weighted = weights[:, None] * basis
    u, s, vh = np.linalg.svd(weighted, full_matrices=False)
    good = np.all(s > np.maximum(1e-12, 1e-8 * s[..., :1]), axis=-1)
    inv_s = 1 / np.where(good[..., None], s, np.inf)
    gain = ((vh.swapaxes(-2, -1) * inv_s[..., None, :]) @ u.swapaxes(-2, -1)) * weights
    std = .001 * noise_nm * np.linalg.norm(gain, axis=-1)
    return np.where(good, np.hypot(np.cos(np.deg2rad(bde_deg))*std[..., 0], std[..., 1]), np.nan)


def run(noise_nm=100, trials=12):
    output = Path(OUTPUT) / f"noise_{noise_nm:g}nm"
    output.mkdir(parents=True, exist_ok=True)
    cornea = fit_reference_eye()
    tracker = DifferenceGazeEstimator(cornea)
    _, poses, xy_um = load_grid(REFERENCE, CHANNELS)
    zero = np.all(poses[:, 2:] == 0, axis=1)
    truth, xy = poses[zero], xy_um[zero].reshape(-1, 8, 2) / 1000
    pred, visible, j = pose_jacobian(truth, cornea)
    model_d, complete = paired_difference(pred, visible)
    data_d, _ = paired_difference(xy, visible)
    held_out = ~np.all(np.isin(truth[:, :2], (-20, -10, 0, 10, 20)), axis=1)
    distances = 1e6 * np.linalg.norm((model_d - data_d)[complete & held_out[:, None]], axis=-1)
    print(f"Zero-slip held-out gaze pairs: {held_out.sum()}, visible matched pairs: {len(distances)},"
          f" sensor difference RMS {np.sqrt(np.mean(distances**2)):.6g} nm, max {distances.max():.6g} nm.",
          flush=True)
    neutral = np.all(truth == 0, axis=1)
    with (output / "p1_p2_difference_weight_precision.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("ade_deg", "bde_deg", "unknown_translation", "difference_cost_weight",
                    "noise_nm_per_raw_coordinate", "gaze_rms_arcmin"))
        for weight in (1, 2, 4, np.inf):
            for fixed in (True, False):
                rms = weighted_gaze_precision(j, visible, truth[:, 1], noise_nm, weight, fixed)
                print(f"Difference weight {weight}, fixed translation {fixed}: neutral"
                      f" {rms[neutral].item():.6g} arcmin, full-rank median {np.nanmedian(rms):.6g},"
                      f" below 1 arcmin {np.sum(rms < 1)}/{len(rms)}.", flush=True)
                w.writerows((a, b, not fixed, weight, noise_nm, r) for (a, b, _, _), r in zip(truth, rms))
    rng = np.random.default_rng(20261208)
    examples = ((0, 0), (12, -17), (-20, 22), (12, 12))
    with (output / "p1_p2_zero_translation_difference_trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("ade_deg", "bde_deg", "trial_zero_is_noiseless", "status", "ade_est_deg",
                    "bde_est_deg", "gaze_error_arcmin", "raw_spots_status", "raw_spots_ade_est_deg",
                    "raw_spots_bde_est_deg", "raw_spots_gaze_error_arcmin"))
        for a, b in examples:
            i = np.flatnonzero((truth[:, 0] == a) & (truth[:, 1] == b)).item()
            errors, raw_errors = [], []
            for trial in range(trials + 1):
                obs = xy[i] if trial == 0 else xy[i] + rng.normal(0, noise_nm * 1e-6, xy[i].shape)
                d, seen = paired_difference(obs, visible[i])
                row = [a, b, trial]
                for solver, measurements, mask, store in (
                    (tracker.estimate, d, seen, errors),
                    (tracker.estimate_spots, obs, visible[i], raw_errors),
                ):
                    try:
                        gaze = solver(np.where(mask[:, None], measurements, np.nan))
                    except (ValueError, RuntimeError) as exc:
                        row.extend((str(exc), "", "", ""))
                        continue
                    angle = float(gaze_distance_arcmin(gaze, truth[i, :2]))
                    row.extend(("ok", *gaze, angle))
                    if trial:
                        store.append(angle)
                w.writerow(row)
            if errors:
                print(f"Difference-only, fixed shift, gaze ({a}, {b}): {len(errors)}/{trials} solved,"
                      f" RMS {np.sqrt(np.mean(np.square(errors))):.5g} arcmin.", flush=True)
            if raw_errors:
                print(f"Raw spots, fixed shift, gaze ({a}, {b}): {len(raw_errors)}/{trials} solved,"
                      f" RMS {np.sqrt(np.mean(np.square(raw_errors))):.5g} arcmin.", flush=True)


def fit_weighted_trials(args):
    cornea, truth, samples, noise_nm = args
    estimator = JointPoseEstimator(cornea)
    records = []
    for i, xy in enumerate(samples, 1):
        for weight in (1, 2, 4):
            fit = estimator.estimate(xy, centroid_noise_nm=noise_nm, difference_weight=weight)
            angle = float(gaze_distance_arcmin(fit.pose, truth))
            shift = 1000 * np.linalg.norm(fit.pose[2:] - truth[2:])
            records.append((*truth, i, weight, angle, shift, fit.gaze_rms_arcmin, fit.translation_rms_um))
    return records


def test_joint_weights(noise_nm, trials):
    """Compare alternative costs on exactly the noise draws used in the raw joint check."""
    cornea = fit_reference_eye()
    with np.load(PRECISION_FIXTURE) as data:
        poses = data["poses"][::6, [2, 3, 0, 1]]
        obs = data["obs_um"][::6].reshape(-1, 8, 2) / 1000
    rng = np.random.default_rng(20261207)
    work = []
    for p, xy in zip(poses, obs):
        _, visible = native_spots(p, cornea)
        samples = xy + rng.normal(0, noise_nm * 1e-6, size=(trials, 8, 2))
        work.append((cornea, p, np.where(visible[:, None], samples, np.nan), noise_nm))
    with ProcessPoolExecutor(max_workers=len(work)) as pool:
        records = np.concatenate(list(pool.map(fit_weighted_trials, work)))
    output = Path(OUTPUT) / f"noise_{noise_nm:g}nm"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "p1_p2_joint_difference_weight_trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("ade_deg", "bde_deg", "xde_mm", "yde_mm", "trial", "difference_weight",
                    "gaze_error_arcmin", "translation_error_um", "predicted_gaze_rms_arcmin",
                    "predicted_translation_rms_um"))
        w.writerows(records)
    for weight in (1, 2, 4):
        subset = records[records[:, 5] == weight]
        rs = np.sqrt(np.mean(subset[:, 6:8]**2, axis=0))
        print(f"Joint estimate, difference weight {weight}: {len(subset)} paired trials,"
              f" gaze RMS {rs[0]:.6g} arcmin, translation RMS {rs[1]:.6g} µm.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-nm", type=float, default=100)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--joint-weights", action="store_true", help="Test weighting on identical noisy frames.")
    args = parser.parse_args()
    if args.trials < 1 or not np.isfinite(args.noise_nm) or args.noise_nm <= 0:
        parser.error("Use positive trial count and detector noise.")
    if args.joint_weights:
        test_joint_weights(args.noise_nm, args.trials)
    else:
        run(args.noise_nm, args.trials)
