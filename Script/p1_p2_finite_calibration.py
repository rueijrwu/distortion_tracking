"""Calibrate corneal biometry and jointly estimate gaze and rigid X/Y translation.

Calibration uses measured native sensor coordinates in mm at known fixations.
For tracking the state is [ADE deg, BDE deg, XDE mm, YDE mm]. Native spot order
is P1Y1/F1, P1Y2/F1, P1X1/F1, P1X2/F1, P2Y1/F1, P2Y2/F1, P2X1/F1, P2X2/F1.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from p1_finite_pose_precision import load_grid, local_precision
from p1_finite_analytic_calibration import REFERENCE

from p1_finite_analytic_calibration import Eye, fit_biometry, predict_p1
from p2_finite_direct import CHANNELS as BACK_CHANNELS
from p2_finite_direct import Cornea, predict_p2


FRONT_CHANNELS = (("p1y1", 1), ("p1y2", 1), ("p1x1", 1), ("p1x2", 1))
N_FRONT = len(FRONT_CHANNELS)
N_SPOTS = N_FRONT + len(BACK_CHANNELS)
PARAMETER_UNIT = np.array([1/60, 1/60, 0.001, 0.001])  # degree/arcminute or mm/µm
FD_STEP = np.array([0.001, 0.001, 0.0001, 0.0001])  # degrees or mm
BIO_NAMES = ("front_radius_mm", "front_conic", "pivot_depth_mm",
             "back_radius_mm", "back_conic", "thickness_mm")


def anterior_eye(cornea):
    return Eye(cornea.front_radius_mm, cornea.front_conic, cornea.pivot_depth_mm,
               cornea.clear_radius_mm)


def fit_posterior(ade_deg, bde_deg, measured_xy_mm, anterior, initial=Cornea()):
    """Fit posterior vertex radius, conic, and central thickness at zero shift.

    measured_xy_mm maps (view, field) to [...,X/Y] sensor positions in mm for
    P21/P22. Use NaN for undetected spots. Index and anterior geometry stay fixed.
    The local optimizer requires a physically plausible initial cornea.
    """
    a, b = np.broadcast_arrays(ade_deg, bde_deg)
    base = replace(initial, front_radius_mm=anterior.radius_mm, front_conic=anterior.conic,
                   pivot_depth_mm=anterior.pivot_depth_mm, clear_radius_mm=anterior.clear_radius_mm)
    samples = []
    for key, xy in measured_xy_mm.items():
        xy = np.asarray(xy, dtype=float)
        if key not in BACK_CHANNELS or xy.shape != a.shape + (2,):
            raise ValueError("Provide native P21/P22 measurements with one XY pair per gaze.")
        valid = np.all(np.isfinite(xy), axis=-1)
        if np.any(valid):
            samples.append((*key, a[valid], b[valid], xy[valid]))
    if sum(len(row[-1]) for row in samples) < 2:
        raise ValueError("More observed P2 coordinates are needed to fit three parameters.")

    def eye_at(p):
        return replace(base, back_radius_mm=p[0], back_conic=p[1], thickness_mm=p[2])

    def residual(p):
        cornea = eye_at(p)
        return np.concatenate([
            (1000 * (predict_p2(aa, bb, view, field, cornea).sensor_xy_mm - obs)).ravel()
            for view, field, aa, bb, obs in samples
        ])

    fit = least_squares(residual, (base.back_radius_mm, base.back_conic, base.thickness_mm),
                        bounds=([0, -np.inf, 0], [np.inf, np.inf, base.pivot_depth_mm]),
                        jac="3-point", x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise RuntimeError(fit.message)
    if np.linalg.matrix_rank(fit.jac) < 3:
        raise ValueError("The observed spots do not constrain all three posterior parameters.")
    return eye_at(fit.x)


def calibrate_cornea(ade_deg, bde_deg, p1_measured_mm, p2_measured_mm, initial):
    """Fit the anterior surface and pivot from P1, then the posterior geometry from P2."""
    front = fit_biometry(ade_deg, bde_deg, p1_measured_mm, anterior_eye(initial))
    return fit_posterior(ade_deg, bde_deg, p2_measured_mm, front, initial)


def measured_channels(xy_mm, visible):
    """Group measured XY spots by surface and (view, field) for calibration."""
    masked = np.where(visible[..., None], xy_mm, np.nan)
    return ({key: masked[:, i] for i, key in enumerate(FRONT_CHANNELS)},
            {key: masked[:, i + N_FRONT] for i, key in enumerate(BACK_CHANNELS)})


def fit_reference_eye(reference=REFERENCE):
    """Calibrate on the 25 prescribed zero-translation fixations of the nominal eye."""
    _, poses, obs_um = load_grid(reference, FRONT_CHANNELS + BACK_CHANNELS)
    targets = (-20, -10, 0, 10, 20)
    train = np.all(poses[:, 2:] == 0, axis=1) & np.all(np.isin(poses[:, :2], targets), axis=1)
    cal = poses[train]
    if len(cal) != 25:
        raise ValueError("Expected 25 previously defined calibration fixations.")
    _, visible = native_spots(cal, Cornea())
    p1, p2 = measured_channels(obs_um[train].reshape(-1, N_SPOTS, 2) / 1000, visible)
    initial = Cornea(front_radius_mm=8.0, front_conic=-.4, pivot_depth_mm=14.5,
                     back_radius_mm=6.8, back_conic=-.10, thickness_mm=.60)
    return calibrate_cornea(cal[:, 0], cal[:, 1], p1, p2, initial)


def native_spots(pose, cornea, active_mask=None):
    """Return [...,8,2] detector XY in mm, and [...,8] clear-aperture flags."""
    a, b, tx, ty = np.moveaxis(np.asarray(pose, dtype=float), -1, 0)
    mask = None if active_mask is None else np.asarray(active_mask, dtype=bool)
    shape = a.shape
    xy, visible = [], []
    idx = 0
    for predictor, geometry, channels in ((predict_p1, anterior_eye(cornea), FRONT_CHANNELS),
                                          (predict_p2, cornea, BACK_CHANNELS)):
        for view, field in channels:
            if mask is not None and not mask[idx]:
                xy.append(np.full(shape + (2,), np.nan, dtype=float))
                visible.append(np.zeros(shape, dtype=bool))
            else:
                ray = predictor(a, b, view, field, geometry, xde_mm=tx, yde_mm=ty)
                xy.append(ray.sensor_xy_mm)
                visible.append(ray.inside_clear_aperture)
            idx += 1
    return np.stack(xy, axis=-2), np.stack(visible, axis=-1)


def pose_jacobian(pose, cornea, active_mask=None):
    """Differentiate raw XY. Units are detector µm per arcminute or per µm translation."""
    offsets = np.vstack([np.zeros(4), np.diag(FD_STEP), -np.diag(FD_STEP)])
    xy, visible = native_spots(np.asarray(pose)[..., None, :] + offsets, cornea, active_mask=active_mask)
    delta = 1000 * (xy[..., 1:5, :, :] - xy[..., 5:9, :, :])
    jac = np.moveaxis(delta, -3, -1) * (PARAMETER_UNIT / (2*FD_STEP))
    return xy[..., 0, :, :], visible[..., 0, :], jac


def biometry_jacobian(pose, cornea):
    """Raw sensor µm per physical parameter in BIO_NAMES (lengths in mm)."""
    columns = []
    for name in BIO_NAMES:
        value = getattr(cornea, name)
        step = 1e-4 * max(1.0, abs(value))
        plus = native_spots(pose, replace(cornea, **{name: value+step}))[0]
        minus = native_spots(pose, replace(cornea, **{name: value-step}))[0]
        columns.append(1000 * (plus-minus)/(2*step))
    return np.stack(columns, axis=-1)


def calibration_covariance(pose, cornea, valid, sigma_nm):
    """First-order joint biometry covariance for the two sequential raw-coordinate fits.

    The same anterior and pivot estimation errors propagate into every posterior
    observation. One independent centroid error is assumed per raw X or Y.
    """
    if sigma_nm <= 0:
        raise ValueError("Supply a positive per-coordinate standard deviation.")
    jac = biometry_jacobian(pose, cornea)
    j1 = jac[..., :N_FRONT, :, :][valid[..., :N_FRONT]].reshape(-1, 6)[:, :3]
    j2 = jac[..., N_FRONT:, :, :][valid[..., N_FRONT:]].reshape(-1, 6)
    jf, jb = j2[:, :3], j2[:, 3:]
    if min(np.linalg.matrix_rank(j1), np.linalg.matrix_rank(jb)) < 3:
        raise ValueError("This calibration does not locally identify all fitted parameters.")
    af, ab = np.linalg.pinv(j1), np.linalg.pinv(jb)
    covariance_front = (sigma_nm/1000)**2 * (af @ af.T)
    transfer = -ab @ jf
    cross = covariance_front @ transfer.T
    covariance_back = (sigma_nm/1000)**2 * (ab @ ab.T) + transfer @ cross
    return np.block([[covariance_front, cross], [cross.T, covariance_back]])


@dataclass
class PoseResult:
    pose: np.ndarray
    residual_rms_um: float
    rank: int
    gaze_rms_arcmin: float | None = None
    translation_rms_um: float | None = None


def paired_cost_transform(visible, difference_weight):
    """Square root of the cost weight on same-camera, same-field residual differences."""
    if not np.isfinite(difference_weight) or difference_weight < 0:
        raise ValueError("The difference weight must be finite and nonnegative.")
    active = np.flatnonzero(visible)
    transform = np.eye(2 * len(active))
    extra = (np.sqrt(difference_weight) - 1) / 2
    for i in np.flatnonzero(visible[:N_FRONT] & visible[N_FRONT:]):
        front, back = 2 * np.searchsorted(active, [i, i + N_FRONT])
        for axis in (0, 1):
            a, b = front + axis, back + axis
            transform[a, a] += extra
            transform[b, b] += extra
            transform[a, b] -= extra
            transform[b, a] -= extra
    return transform


class JointPoseEstimator:
    """Pose inversion using an optical-model lookup for initialization and a continuous fit."""

    def __init__(self, cornea, angles_deg=None, translations_mm=(-1.0, 0.0, 1.0)):
        self.cornea = cornea
        angles = np.arange(-25.0, 26, 5) if angles_deg is None else np.asarray(angles_deg)
        axes = np.meshgrid(angles, angles, translations_mm, translations_mm, indexing="ij")
        self.grid = np.stack(axes, axis=-1).reshape(-1, 4)
        self.bounds = self.grid.min(axis=0), self.grid.max(axis=0)
        self.xy, self.clear = native_spots(self.grid, cornea)

    def estimate(self, measured_mm, initial_pose=None, *, centroid_noise_nm=None, difference_weight=1.0):
        """Fit one frame from an (8,2) array of raw P1 and P2 coordinates in mm.

        Missing measurements are NaN. The search stays within the lookup domain.
        If supplied, the previous-frame pose is tried in addition to image-based starts.
        A returned pose must constrain all four parameters with the observed spots.
        Supply the per-coordinate detector noise SD in nm to obtain local, two-dimensional
        gaze and translation RMS uncertainties conditional on the calibrated geometry.
        A difference weight of 1 gives the raw-spot fit. Larger weights emphasize the
        differences of complete P1/P2 pairs while retaining pair means and single spots.
        """
        measured = np.asarray(measured_mm, dtype=float)
        if measured.shape != self.xy.shape[1:]:
            raise ValueError(f"Supply one native XY pair for each of the {N_SPOTS} P1/P2 spots.")
        valid = np.all(np.isfinite(measured), axis=-1)
        if valid.sum() < 2:
            raise ValueError("Too few visible XY measurements for a four-parameter pose.")
        transform = None if difference_weight == 1 else paired_cost_transform(valid, difference_weight)
        if centroid_noise_nm is not None and (not np.isfinite(centroid_noise_nm) or centroid_noise_nm < 0):
            raise ValueError("Centroid noise must be a finite, nonnegative standard deviation in nm.")
        noise_nm = 0.0 if centroid_noise_nm is None else centroid_noise_nm
        measured_spots = np.ones((1, valid.sum()), dtype=bool)
        errors = np.sum((self.xy[:, valid] - measured[valid])**2, axis=(1, 2))
        starts = []
        fallback_starts = []
        if initial_pose is not None:
            previous = np.asarray(initial_pose, dtype=float)
            if previous.shape != (4,) or not np.all(np.isfinite(previous)):
                raise ValueError("Supply four finite coordinates for the previous pose.")
            starts.append(np.clip(previous, *self.bounds))
        finite = np.isfinite(errors)
        allowed = finite & np.all(self.clear[:, valid], axis=1)
        if not np.any(allowed):
            # The continuous aperture boundary can fall between coarse grid points.
            # Check actual visibility again at each converged pose.
            allowed = finite
        if np.any(allowed):
            scores = np.where(allowed, errors, np.inf)
            nearest = self.grid[np.argmin(scores)]
            starts.append(nearest)
            far = allowed & (np.linalg.norm(self.grid[:, :2] - nearest[:2], axis=1) >= 5.0)
            if np.any(far):
                starts.append(self.grid[np.argmin(np.where(far, scores, np.inf))])
            # Fallback starts across YDE slices and opposite ADE sign prevent
            # getting trapped on the wrong side of the ADE = 0° vertical fold.
            for y_val in np.unique(self.grid[:, 3]):
                in_slice = allowed & (self.grid[:, 3] == y_val)
                if np.any(in_slice):
                    cand = self.grid[np.argmin(np.where(in_slice, scores, np.inf))]
                    if not any(np.array_equal(cand, s) for s in starts + fallback_starts):
                        fallback_starts.append(cand)
            opp_ade = allowed & (self.grid[:, 0] * nearest[0] < 0)
            if np.any(opp_ade):
                cand = self.grid[np.argmin(np.where(opp_ade, scores, np.inf))]
                if not any(np.array_equal(cand, s) for s in starts + fallback_starts):
                    fallback_starts.append(cand)
        best, cost = None, np.inf
        fallback_threshold_um = max(1e-3, 0.005 * noise_nm)

        def run_starts(candidates):
            nonlocal best, cost
            for start in candidates:
                cached, residual, jac = None, None, None

                def evaluate(p):
                    nonlocal cached, residual, jac
                    if cached is None or not np.array_equal(cached, p):
                        xy, _, raw_jac = pose_jacobian(p, self.cornea, active_mask=valid)
                        residual = (1000 * (xy[valid] - measured[valid])).ravel()
                        jac = raw_jac[valid].reshape(-1, 4) / PARAMETER_UNIT
                        if transform is not None:
                            residual = transform @ residual
                            jac = transform @ jac
                        cached = p.copy()
                    return residual, jac

                fit = least_squares(lambda p: evaluate(p)[0], start, jac=lambda p: evaluate(p)[1],
                                    bounds=self.bounds, x_scale="jac", max_nfev=100,
                                    xtol=1e-11, ftol=1e-11, gtol=1e-11)
                if not fit.success or fit.cost >= cost:
                    continue
                sensitivity = (fit.jac * PARAMETER_UNIT)[None, ...]
                rank, _, _, gaze, _, shift = local_precision(
                    sensitivity, measured_spots, np.array([fit.x[1]]), noise_nm
                )
                if rank[0] < 4:
                    continue
                fitted_xy, active = native_spots(fit.x, self.cornea, active_mask=valid)
                if np.all(active[valid]):
                    if centroid_noise_nm is not None and transform is not None:
                        gain = np.linalg.pinv(sensitivity[0], rcond=1e-8) @ transform
                        std = noise_nm * .001 * np.linalg.norm(gain, axis=1)
                        gaze[0] = np.hypot(np.cos(np.deg2rad(fit.x[1])) * std[0], std[1])
                        shift[0] = np.hypot(std[2], std[3])
                    cost = fit.cost
                    raw_rms = 1000 * np.sqrt(np.mean((fitted_xy[valid] - measured[valid])**2))
                    best = PoseResult(
                        fit.x, raw_rms, int(rank[0]),
                        None if centroid_noise_nm is None else float(gaze[0]),
                        None if centroid_noise_nm is None else float(shift[0]),
                    )

        run_starts(starts)
        if fallback_starts and (best is None or best.residual_rms_um > fallback_threshold_um):
            run_starts(fallback_starts)
        if best is None:
            raise RuntimeError("No in-aperture solution constrained all four pose parameters within the search domain.")
        return best
