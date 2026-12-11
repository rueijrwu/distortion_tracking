"""Single-frame precision of gaze and lateral eye translation from P1 alone.

Pose order is ADE (deg), BDE (deg), XDE (mm), YDE (mm). The four native P1
spots have two calibrated sensor coordinates each. The sensor-noise model is
independent Gaussian noise of equal standard deviation per image coordinate.
"""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from p1_finite_analytic_calibration import Eye, LENS_SHA256, OUTPUT, REFERENCE, ROOT, predict_p1


CHANNELS = (("p1y1", 1), ("p1y2", 1), ("p1x1", 1), ("p1x2", 1))
DEFAULT_NOISE_NM = 50.0
# A one-unit perturbation of the Jacobian columns is one arcmin or one µm.
PARAMETER_UNIT = np.array([1/60, 1/60, 0.001, 0.001])
FD_STEP = np.array([0.001, 0.001, 0.0001, 0.0001])
PRECISION_FIXTURE = ROOT / "data/p2_raytrace/p2_finite_joint_precision_24poses.npz"


def image_positions(pose, eye=Eye()):
    """Return native detector locations in µm and a per-spot S4 aperture mask."""
    a, b, tx, ty = np.moveaxis(np.asarray(pose, dtype=float), -1, 0)
    spots, visible = [], []
    for view, field in CHANNELS:
        ray = predict_p1(a, b, view, field, eye, xde_mm=tx, yde_mm=ty)
        spots.append(1000 * ray.sensor_xy_mm)
        visible.append(ray.inside_clear_aperture)
    return np.concatenate(spots, axis=-1), np.stack(visible, axis=-1)


def image_jacobian(pose, eye=Eye(), step=FD_STEP):
    """Differentiate before applying the visibility mask, keeping spot IDs fixed."""
    offsets = np.vstack([np.zeros(4), np.diag(step), -np.diag(step)])
    xy, visible = image_positions(np.asarray(pose)[..., None, :] + offsets, eye)
    delta = xy[..., 1:5, :] - xy[..., 5:9, :]
    jac = np.swapaxes(delta, -2, -1) * (PARAMETER_UNIT / (2 * step))
    return xy[..., 0, :], visible[..., 0, :], jac


def local_precision(jac, visible, bde_deg, noise_nm):
    """Joint covariance. Unknown translations are included in the same inverse as gaze."""
    use = np.repeat(visible, 2, axis=-1)
    jac = np.where(use[..., :, None], jac, 0)
    _, singular, vh = np.linalg.svd(jac, full_matrices=False)
    rank = np.sum(singular > np.maximum(1e-12, 1e-8 * singular[..., :1]), axis=-1)
    safe_s = np.where(rank[..., None] == 4, singular, np.inf)
    w = (noise_nm * 0.001 / safe_s)**2
    covariance = np.swapaxes(vh, -1, -2) @ (vh * w[..., :, None])
    covariance = np.where((rank == 4)[..., None, None], covariance, np.nan)
    std = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    # In the Rx(-ADE) Ry(-BDE) convention, angular displacement on the unit
    # gaze sphere has metric cos²(BDE) dADE² + dBDE² (both angles in radians).
    cb = np.cos(np.deg2rad(bde_deg))
    var0 = covariance[..., 0, 0] * cb**2
    var1 = covariance[..., 1, 1]
    cov01 = covariance[..., 0, 1] * cb
    gaze_rms = np.sqrt(var0 + var1)
    worst_axis = np.sqrt(0.5 * (var0 + var1 + np.hypot(var0 - var1, 2 * cov01)))
    translation_rms = np.hypot(std[..., 2], std[..., 3])
    return rank, singular, std, gaze_rms, worst_axis, translation_rms


def load_grid(path, channels=CHANNELS):
    with path.open("rb") as stream:
        data = pickle.load(stream)
    if data["metadata"]["lens_sha256"].lower() != LENS_SHA256:
        raise ValueError("The stored CODE V rays must use the same nominal optical prescription.")
    axes = [np.asarray(data[name]) for name in ("xde_mm", "yde_mm", "ade_deg", "bde_deg")]
    x, y, a, b = np.meshgrid(*axes, indexing="ij")
    poses = np.stack((a, b, x, y), axis=-1).reshape(-1, 4)
    codev = []
    for view, field in channels:
        key = f"{view}_f{field}"
        if np.any(data[key + "_rer"] != 0):
            raise ValueError(f"Nonzero final CODE V ray error in {key}.")
        xy = np.stack([data[f"{key}_{c}_mm"] for c in "xy"], axis=-1)
        if xy.shape != x.shape + (2,) or not np.all(np.isfinite(xy)):
            raise ValueError(f"Unexpected or missing CODE V coordinates for {key}.")
        codev.append(1000 * xy.reshape(-1, 2))
    return axes, poses, np.concatenate(codev, axis=-1)


def grid_jacobians(poses, eye):
    xy, visible, jac = [], [], []
    for start in range(0, len(poses), 256):
        batch = image_jacobian(poses[start:start+256], eye)
        for dest, part in zip((xy, visible, jac), batch):
            dest.append(part)
    return np.concatenate(xy), np.concatenate(visible), np.concatenate(jac)


def compensated_pair(angle_index, separation_arcmin, eye=Eye()):
    """Compare two gazes centered on zero. Both translations are free to differ."""
    from scipy.optimize import least_squares

    def pair(delta_translation_um):
        half = np.zeros(4)
        half[angle_index] = separation_arcmin / 120
        half[2:] = 0.0005 * delta_translation_um
        xy, visible = image_positions(np.stack((-half, half)), eye)
        if not np.all(visible):
            raise ValueError("All four spots must be visible in both comparison poses.")
        return 1000 * (xy[1] - xy[0])

    opt = least_squares(pair, [0.0, 0.0], xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x, pair(opt.x)


def gaze_distance_arcmin(first, second):
    """Great-circle separation of the two unit gaze directions."""
    def direction(p):
        a, b = np.deg2rad(p[..., 0]), np.deg2rad(p[..., 1])
        return np.stack((-np.sin(b), np.sin(a)*np.cos(b), np.cos(a)*np.cos(b)), axis=-1)

    u, v = direction(np.asarray(first)), direction(np.asarray(second))
    return 60 * np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u*v, axis=-1)))


def invert_p1(observed_um, present, grid, grid_xy, grid_visible, eye=Eye()):
    """Jointly fit ADE/BDE/XDE/YDE. Seed from measured spots on the search grid."""
    from scipy.optimize import least_squares

    use = np.repeat(present, 2)
    if use.sum() < 4:
        raise ValueError("At least four scalar observations are needed for a four-parameter pose.")
    allowed = np.all(grid_visible[:, present], axis=1)
    scores = np.sum((grid_xy[:, use] - observed_um[use])**2, axis=1)
    scores[~allowed] = np.inf
    first = np.argmin(scores)
    if not np.isfinite(scores[first]):
        raise ValueError("No initial pose has all observed glints within the aperture.")
    starts = [grid[first]]
    # Try an angularly separated hypothesis even if the closest sampled image looks good.
    separated = np.linalg.norm(grid[:, :2] - grid[first, :2], axis=1) >= 5.0
    if np.any(separated & allowed):
        starts.append(grid[np.argmin(np.where(separated, scores, np.inf))])

    best, best_cost = None, np.inf
    bounds = (grid.min(axis=0), grid.max(axis=0))
    for start in starts:
        cached_pose, residual, jacobian = None, None, None

        def evaluate(p):
            nonlocal cached_pose, residual, jacobian
            if cached_pose is None or not np.array_equal(p, cached_pose):
                xy, _, jac = image_jacobian(p, eye)
                cached_pose = p.copy()
                residual = xy[use] - observed_um[use]
                jacobian = jac[use] / PARAMETER_UNIT
            return residual, jacobian

        fit = least_squares(lambda p: evaluate(p)[0], start, jac=lambda p: evaluate(p)[1],
                            bounds=bounds, x_scale="jac", max_nfev=120,
                            ftol=1e-12, xtol=1e-12, gtol=1e-12)
        if fit.success and fit.cost < best_cost and np.all(image_positions(fit.x, eye)[1][present]):
            best, best_cost = fit.x, fit.cost
    if best is None:
        raise RuntimeError("No visible solution converged from the two image-based starts.")
    return best


def fixture_comparison(path, poses, xy, visible, noise_nm):
    """Use independently traced positions and small pose perturbations (repository fixture)."""
    with np.load(PRECISION_FIXTURE) as fixture:
        truth = fixture["poses"][:, [2, 3, 0, 1]]
        observed = fixture["obs_um"]
    if truth.shape != (24, 4) or observed.shape != (24, 16):
        raise ValueError("Expected four blocks of six CODE V poses and 16 sensor coordinates.")

    _, present = image_positions(truth)
    recovered = np.stack([invert_p1(m[:8], flags, poses, xy, visible)
                          for m, flags in zip(observed, present)])
    angle_err = gaze_distance_arcmin(recovered, truth)
    shift_err = 1000 * np.linalg.norm(recovered[:, 2:] - truth[:, 2:], axis=-1)
    print(f"Blind P1-only inverse on {len(truth)} noiseless saved poses: max gaze error"
          f" {angle_err.max():.6g} arcmin, max XY shift error {shift_err.max():.6g} µm.")

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("inputs", "ade_deg", "bde_deg", "xde_mm", "yde_mm", "centroid_sigma_nm",
                         "ade_sigma_arcmin", "bde_sigma_arcmin", "xde_sigma_um", "yde_sigma_um",
                         "gaze_rms_arcmin", "translation_rms_um", "visibility_policy"))
        for base in range(0, 24, 6):
            pose = truth[base]
            # File rows perturb X, Y, ADE, BDE by 0.5 µm or 0.5 arcmin separately.
            selected = base + np.array([3, 4, 1, 2])
            steps = (truth[selected] - pose) / PARAMETER_UNIT
            if not np.allclose(steps, np.eye(4) * 0.5):
                raise ValueError("Unexpected parameter order or perturbations in the CODE V fixture.")
            jac_all = ((observed[selected] - observed[base]) / np.diag(steps)[:, None]).T
            _, p1_visible, jac_p1 = image_jacobian(pose)
            for label, jac, mask, policy in (
                ("P1", jac_p1, p1_visible, "S4 aperture applied"),
                ("P1+P2", jac_all, np.r_[p1_visible, np.ones(4, dtype=bool)],
                 "P1 S4 aperture applied; all four P2 spots verified clear at these base poses"),
            ):
                rank, _, sd, ang, _, shift = local_precision(jac, mask, pose[1], noise_nm)
                writer.writerow((label, *pose, noise_nm, *sd, ang, shift, policy))
                print(f"Fixture {label}, {pose}: rank {rank}, angular RMS {ang:.6g} arcmin,"
                      f" translation RMS {shift:.6g} µm.")


def write_grid(path, poses, visible, rank, singular, std, gaze, worst_axis, trans, noise_nm):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ade_deg", "bde_deg", "xde_mm", "yde_mm",
                         "p1y1_f1_visible", "p1y2_f1_visible", "p1x1_f1_visible", "p1x2_f1_visible",
                         "rank", "smallest_singular_value", "centroid_sigma_nm",
                         "ade_sigma_arcmin", "bde_sigma_arcmin", "xde_sigma_um", "yde_sigma_um",
                         "gaze_rms_arcmin", "gaze_worst_axis_sigma_arcmin", "translation_rms_um",
                         "centroid_sigma_for_1_arcmin_rms_nm"))
        for i, p in enumerate(poses):
            threshold = noise_nm / gaze[i] if rank[i] == 4 else 0.0
            writer.writerow((*p, *visible[i], rank[i], singular[i, -1], noise_nm, *std[i],
                             gaze[i], worst_axis[i], trans[i], threshold))


def plot_grid(path, axes, rank, gaze, trans, noise_nm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Patch

    x, y, a, b = axes
    shape = tuple(map(len, axes))
    center = (np.flatnonzero(x == 0).item(), np.flatnonzero(y == 0).item())
    ok = rank.reshape(shape) == 4
    g, t = gaze.reshape(shape), trans.reshape(shape)
    # A worst-translation requirement exists only if all sampled shifts can be solved.
    limit = np.full(g.shape[2:], np.nan)
    complete = ok.all(axis=(0, 1))
    limit[complete] = noise_nm / np.max(g[:, :, complete], axis=(0, 1))
    panels = (
        (g[center], "Gaze at zero translation", "2D gaze RMS (arcmin)"),
        (t[center], "Translation at zero translation", "2D translation RMS (µm)"),
        (limit, "Across all nine translations", "Centroid σ for 1 arcmin gaze RMS (nm)"),
    )
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.35), constrained_layout=True)
    for ax, (values, title, units) in zip(axs, panels):
        valid = values[np.isfinite(values)]
        if valid.size:
            image = ax.pcolormesh(b, a, np.ma.masked_invalid(values), shading="nearest",
                                  cmap="viridis", norm=LogNorm(valid.min(), valid.max()))
            fig.colorbar(image, ax=ax, label=units, shrink=0.85)
        ax.set(xlabel="BDE (deg)", ylabel="ADE (deg)", title=title, aspect="equal")
        ax.set_facecolor("#d9d9d9")
    axs[2].legend(handles=[Patch(facecolor="#d9d9d9", label="Insufficient visible information")],
                  loc="lower center", bbox_to_anchor=(0.5, -0.34), fontsize=8)
    fig.suptitle(f"P1 only · {noise_nm:g} nm centroid standard deviation per coordinate")
    fig.savefig(path, format="svg")
    plt.close(fig)


def run(reference_path, output_dir, noise_nm):
    if not np.isfinite(noise_nm) or noise_nm <= 0:
        raise ValueError("Centroid noise must be positive and finite.")
    axes, poses, ref_um = load_grid(reference_path)
    eye = Eye()
    xy, visible, jac = grid_jacobians(poses, eye)
    rank, singular, std, gaze, worst_axis, trans = local_precision(jac, visible, poses[:, 1], noise_nm)
    delta_nm = 1000 * np.linalg.norm((xy - ref_um).reshape(-1, 4, 2), axis=-1)
    sel = visible & np.any(poses[:, 2:] != 0, axis=-1)[:, None]
    print(f"Translated in-aperture CODE V check ({sel.sum()} rays): XY RMS"
          f" {np.sqrt(np.mean(delta_nm[sel]**2)):.6g} nm, max {delta_nm[sel].max():.6g} nm.")
    for count in range(5):
        rows = visible.sum(axis=1) == count
        print(f"{count} spots: {rows.sum()} poses, {(rank[rows] == 4).sum()} full rank.")
    center = np.flatnonzero(np.all(poses == 0, axis=1)).item()
    ok = rank == 4
    print(f"Neutral SD (ADE/BDE arcmin, XDE/YDE µm): {std[center]}.")
    for name, values in (("gaze RMS arcmin", gaze), ("translation RMS µm", trans),
                         ("worst angular direction SD arcmin", worst_axis)):
        worst = np.nanargmax(values)
        print(f"{name}: neutral {values[center]:.6g}, full-rank median/P95/max"
              f" {np.percentile(values[ok], [50, 95, 100])}, worst pose {poses[worst]}.")
    print(f"Below one arcmin RMS: {np.sum(ok & (gaze < 1))}/{len(poses)} gaze/translation poses.")
    _, spherical_visible, spherical_jac = image_jacobian(np.zeros(4), Eye(conic=0.0))
    sphere_rank = local_precision(spherical_jac, spherical_visible, 0.0, noise_nm)[0]
    print(f"Spherical control at neutral gaze has rank {sphere_rank}/4.")
    for axis in (0, 1):
        for sep in (1.0, 10.0):
            delta_shift, diff = compensated_pair(axis, sep)
            print(f"{('ADE','BDE')[axis]} separated by {sep:g} arcmin: shift difference {delta_shift} µm,"
                  f" largest coordinate difference {np.max(np.abs(diff)):.6g} nm,"
                  f" vector difference {np.linalg.norm(diff):.6g} nm.")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_grid(output_dir / "p1_pose_precision.csv", poses, visible, rank, singular, std,
               gaze, worst_axis, trans, noise_nm)
    plot_grid(output_dir / "p1_pose_precision.svg", axes, rank, gaze, trans, noise_nm)
    fixture_comparison(output_dir / "p1_p2_pose_precision_checks.csv", poses, xy, visible, noise_nm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--noise-nm", type=float, default=DEFAULT_NOISE_NM)
    args = parser.parse_args()
    run(args.reference, args.output_dir, args.noise_nm)
