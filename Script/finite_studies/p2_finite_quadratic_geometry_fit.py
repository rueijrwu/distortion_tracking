"""Test how changing anterior corneal radius affects the F1 forward model."""

import pickle
from pathlib import Path

import matplotlib
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import least_squares, minimize_scalar

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "p2_raytrace"
RAYS = DATA / "p2_finite_quadratic_geometry_rays.pkl"
RESULT = DATA / "p2_finite_quadratic_geometry_fit.pkl"
FIGURE = ROOT / "runs/p2_finite_normal_plot/p2_finite_cornea_radius_transfer.svg"
FORWARD_FIGURE = FIGURE.with_name("p2_finite_cornea_radius_forward.svg")
NOMINAL_RADIUS = 7.77
TERM_NAMES = ("1", "u", "v", "u^2", "uv", "v^2")


def difference(xy):
    """P1 minus P2 after averaging the two views of each reflection."""
    return (xy[..., 0, :] + xy[..., 1, :] - xy[..., 2, :] - xy[..., 3, :]) / 2


def basis(offset):
    u, v = np.moveaxis(offset, -1, 0)
    return np.stack((np.ones_like(u), u, v, u * u, u * v, v * v), axis=-1)


def nominal_index(radii):
    indices = np.flatnonzero(np.isclose(radii, NOMINAL_RADIUS))
    if len(indices) != 1:
        raise ValueError("Expected one nominal 7.77 mm eye at the fixed pivot depth")
    return indices.item()


def radius_offset(model, r):
    if model == "linear_curvature":
        return 1 / r - 1 / NOMINAL_RADIUS
    return r - NOMINAL_RADIUS


def fit_radius(values, radii, train):
    """At each pose/term, anchor the Taylor-like fits at the measured nominal eye."""
    ref = values[nominal_index(radii)]
    train_delta = (values[train] - ref).reshape(np.sum(train), -1)
    estimates = {"nominal": np.broadcast_to(ref, values.shape)}
    radius_terms = {}
    for name, degree in (("linear", 1), ("linear_curvature", 1), ("quadratic", 2)):
        dr = radius_offset(name, radii)
        design = np.column_stack([dr**power for power in range(1, degree + 1)])
        slopes, _, rank, _ = np.linalg.lstsq(design[train], train_delta, rcond=None)
        if rank < degree:
            raise ValueError("Insufficient distinct training radii")
        estimates[name] = ref + (design @ slopes).reshape(values.shape)
        radius_terms[name] = slopes.reshape((degree,) + ref.shape)
    return estimates, radius_terms


def fit_spots(cal_um, shift0, nominal, anchored):
    """Use physical image-mm units for all eyes, with no eye-specific normalization."""
    mid = cal_um.mean(axis=-2) / 1000
    mids0 = mid[:, :, :, shift0]
    spots0 = cal_um[:, :, :, shift0]
    centers = mids0 if anchored else np.broadcast_to(mids0[nominal], mids0.shape)
    design = basis(mid - centers[..., None, :])
    response = cal_um
    if anchored:
        design = design[..., 1:]
        response = cal_um - spots0[..., None, :, :]
    # An incomplete four-spot sample cannot define M. Exclude that entire
    # displacement from this gaze's least-squares fit, never fill its image.
    valid = np.isfinite(cal_um).all(axis=(-2, -1))
    design = np.where(valid[..., None], design, 0.)
    if np.any(np.linalg.matrix_rank(design) != design.shape[-1]):
        raise ValueError("Degenerate quadratic midpoint design")
    flat = np.where(valid[..., None], response.reshape(response.shape[:-2] + (8,)), 0.)
    coeff = np.linalg.pinv(design) @ flat
    if anchored:
        coeff = np.concatenate((np.zeros_like(coeff[..., :1, :]), coeff), axis=-2)
    coeff = coeff.reshape(coeff.shape[:-1] + (4, 2))
    base_d = difference(spots0) if anchored else np.zeros_like(mids0)
    return coeff, centers, base_d


def affine_fit(x, y, observed):
    """One full eight-coordinate affine map, with centering and scale for the solve."""
    x, y = x.reshape(-1, 8), y.reshape(-1, 8)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    x, y = x[valid], y[valid]
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    design = np.column_stack(((x - center) / scale, np.ones(len(x))))
    coef, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
    pred = ((observed.reshape(-1, 8) - center) / scale) @ coef[:-1] + coef[-1]
    return pred.reshape(observed.shape), rank, singular


def direct_tests(cal_um, eval_um, radii, train, shift0):
    """Compare eyes on identical rays. The affine fit and test use distinct poses."""
    nominal = nominal_index(radii)
    pred, radius_terms = fit_radius(eval_um, radii, train)
    errors = {name: (value - eval_um)[~train] for name, value in pred.items()}
    ranks = {}
    # Learn one transformation from artificial training eyes only, without fitting
    # the target eye. Its response per mm of radius is affine in the nominal image.
    dr = radii[train] - NOMINAL_RADIUS
    calibration_slope = np.tensordot(dr / (dr @ dr), cal_um[train] - cal_um[nominal],
                                     axes=(0, 0))
    x = cal_um[nominal].reshape(-1, 4, 2)
    s = calibration_slope.reshape(-1, 4, 2)
    valid = np.isfinite(s).all(axis=(1, 2))
    x, s = x[valid], s[valid]
    centered = x - x.mean(axis=0)
    gain = np.sum(centered * (s - s.mean(axis=0)), axis=0) / np.sum(centered**2, axis=0)
    gain_response = (eval_um[nominal] - x.mean(axis=0)) * gain + s.mean(axis=0)
    held_dr = (radii[~train] - NOMINAL_RADIUS)[:, None, None, None]
    errors["gain_offset_prior"] = eval_um[nominal] + held_dr * gain_response - eval_um[~train]
    mapped, rank, singular = affine_fit(cal_um[nominal], calibration_slope, eval_um[nominal])
    errors["affine_from_prior"] = eval_um[nominal] + held_dr * mapped - eval_um[~train]
    ranks["affine_from_prior"] = (int(rank), singular)
    for name, calibration in (("affine_zero_slip", cal_um[:, :, :, shift0]),
                              ("affine_all_shifts", cal_um)):
        results = [affine_fit(calibration[nominal], target, eval_um[nominal])
                   for target in calibration[~train]]
        errors[name] = np.stack([row[0] for row in results]) - eval_um[~train]
        ranks[name] = [(int(row[1]), row[2]) for row in results]
    return errors, radius_terms, ranks


def radii_from_fixations(cal_um, axis, radii, train, shift0):
    """Fit a scalar effective radius from nine zero-slip known gazes, without pose shifts."""
    idx = np.array([np.flatnonzero(np.isclose(axis, v)).item() for v in (-12.5, 0, 12.5)])
    zero_slip = cal_um[:, :, :, shift0]
    fixed = zero_slip[:, idx][:, :, idx]
    ref = fixed[nominal_index(radii)]
    _, terms = fit_radius(fixed, radii, train)
    estimates = {}
    for name, slopes in terms.items():
        fitted = radii.copy()
        for eye in np.flatnonzero(~train):
            def cost(r):
                dr = radius_offset(name, r)
                pred = ref + sum(s * dr**power for power, s in enumerate(slopes, start=1))
                return np.mean((pred - fixed[eye])**2)

            result = minimize_scalar(cost, method="bounded", bounds=(min(radii[train]), max(radii[train])),
                                     options={"xatol": 1e-10})
            fitted[eye] = result.x
        estimates[name] = fitted
    return estimates


def image_prediction(fields, midpoint, outputs):
    offset = midpoint - fields[..., :2]
    base = fields[..., 2:2 + outputs]
    coeff = fields[..., 2 + outputs:].reshape(fields.shape[:-1] + (6, outputs))
    return base + np.einsum("...t,...tc->...c", basis(offset), coeff)


class GazeMap:
    def __init__(self, axis, center, base, coeff):
        self.axis = axis
        self.outputs = base.shape[-1]
        self.weights = make_interp_spline(axis, np.eye(len(axis)))
        self.fields = np.concatenate((center, base, coeff.reshape(center.shape[:2] + (-1,))), axis=-1)

    def prediction(self, gaze, midpoint):
        wa, wb = self.weights(gaze)
        fields = np.einsum("a,b,abj->j", wa, wb, self.fields)
        return image_prediction(fields, midpoint, self.outputs)

    def solve(self, xy_um):
        midpoint = xy_um.mean(axis=0) / 1000
        observed = difference(xy_um) if self.outputs == 2 else xy_um.ravel()
        grid_error = image_prediction(self.fields, midpoint, self.outputs) - observed
        cost = np.sum(grid_error**2, axis=-1)
        ij = np.unravel_index(np.argmin(cost), cost.shape)
        fit = least_squares(lambda g: self.prediction(g, midpoint) - observed,
                            self.axis[list(ij)], bounds=(self.axis[0], self.axis[-1]),
                            ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=100)
        if not fit.success:
            raise RuntimeError(f"Gaze fit failed: {fit.message}")
        return fit.x


def test_gaze_maps(axis, eyes, poses, eval_um, centers, base, coeff_models, all_spots=False):
    gaze_errors, optical_errors = {}, {}
    for name, coeff in coeff_models.items():
        gaze_rows, optical_rows = [], []
        for eye in eyes:
            if all_spots:
                terms = coeff[eye].reshape(coeff[eye].shape[:3] + (8,))
                observed = eval_um[eye].reshape(len(poses), 8)
            else:
                terms = difference(coeff[eye])
                observed = difference(eval_um[eye])
            model = GazeMap(axis, centers[eye], base[eye], terms)
            estimates = np.array([model.solve(xy) for xy in eval_um[eye]])
            predicted = np.array([model.prediction(g, xy.mean(axis=0) / 1000)
                                  for g, xy in zip(poses[:, 2:], eval_um[eye], strict=True)])
            gaze_rows.append(60 * (estimates - poses[:, 2:]))
            optical_rows.append(predicted - observed)
        gaze_errors[name] = np.stack(gaze_rows)
        optical_errors[name] = np.stack(optical_rows)
    return gaze_errors, optical_errors


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def describe_result(results):
    print("Held-out radii (mm):", results["heldout_radii_mm"])
    print("Effective radii from 9 zero-slip gazes:",
          {k: v[~results["train_geometry"]].tolist()
           for k, v in results["radii_from_nine_zero_slip_fixations_mm"].items()})
    for name, err in results["direct_spot_error_um"].items():
        d = difference(err)
        print(f"raw {name:18s}  spot RMS/max {rms(err):9.4f}/{np.max(abs(err)):9.4f} um"
              f"  D RMS/max {rms(d):9.4f}/{np.max(abs(d)):9.4f} um")
    for scheme in ("common", "anchored"):
        data = results[scheme]
        print(scheme, "linear D coefficient RMS error by term:",
              rms(data["d_coeff_errors"]["linear"], axis=(0, 1, 2, 4)))
        for name, err in data["gaze_error_arcmin"].items():
            print(f"{scheme:9s} {name:10s}  angle RMS {rms(err, (0, 1))}"
                  f"  max {np.max(abs(err), axis=(0, 1))} arcmin")


def plot(radii, train, axis, results):
    angle_index = np.flatnonzero(np.isclose(axis, 12.5)).item()
    data = results["common"]
    coeff = difference(data["spot_coeff_um"])
    ref = coeff[nominal_index(radii), angle_index, angle_index]
    slope = difference(data["radius_terms"]["linear"][0])[angle_index, angle_index]
    curv = difference(data["radius_terms"]["quadratic"])[:, angle_index, angle_index]
    dr = np.linspace(radii.min(), radii.max(), 150) - NOMINAL_RADIUS
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.9), sharex=True, layout="constrained")
    for component, row in enumerate(axes):
        for term, ax in enumerate(row, start=3):
            y = coeff[:, angle_index, angle_index, term, component]
            ax.plot(dr + NOMINAL_RADIUS, ref[term, component] + dr * slope[term, component],
                    color="#225c91", lw=1.4, label="Linear in radius")
            ax.plot(dr + NOMINAL_RADIUS, ref[term, component] + dr * curv[0, term, component]
                    + dr**2 * curv[1, term, component], color="#c06128", ls="--", lw=1.3,
                    label="Quadratic in radius")
            ax.scatter(radii[train], y[train], color="black", s=18, zorder=3, label="Training eye")
            ax.scatter(radii[~train], y[~train], facecolors="white", edgecolors="black",
                       marker="s", s=25, zorder=4, label="Held-out eye")
            ax.grid(alpha=.2)
            if component == 0:
                ax.set_title(("$u^2$", "$uv$", "$v^2$")[term - 3])
            else:
                ax.set_xlabel("Anterior radius (mm)")
            if term == 3:
                ax.set_ylabel(("$D_x$", "$D_y$")[component] + " coefficient (µm/mm²)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("P1 − P2 at ADE = BDE = 12.5°")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, format="svg")
    plt.close(fig)


def plot_forward(radii, train, poses, observations, results):
    ref = nominal_index(radii)
    measured_d = difference(observations)
    slopes = difference(results["direct_radius_terms"]["linear"][0])
    order = np.argsort(radii)
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex=True, layout="constrained")
    for angle, color in zip((0, 12.5, 25), ("#225c91", "#a5492c", "#387245"), strict=True):
        pose = np.flatnonzero(np.all(np.isclose(poses, [.37, -.63, angle, angle]), axis=1)).item()
        change = measured_d[:, pose] - measured_d[ref, pose]
        linear = (radii - NOMINAL_RADIUS)[:, None] * slopes[pose]
        for component in range(2):
            for col, values in enumerate((change, change - linear)):
                ax = axes[component, col]
                ax.plot(radii[order], values[order, component], color=color, lw=1.3,
                        label=f"ADE = BDE = {angle:g}°")
                ax.scatter(radii[train], values[train, component], c=color, s=14, zorder=3)
                ax.scatter(radii[~train], values[~train, component], edgecolors=color,
                           facecolors="white", marker="s", s=29, zorder=4)
    for c, row in enumerate(axes):
        row[0].set_ylabel(("$D_x$", "$D_y$")[c] + " shift (µm)")
        row[1].set_ylabel(("$D_x$", "$D_y$")[c] + " residual (µm)")
        for ax in row:
            ax.axhline(0, color=".6", lw=.6, zorder=0)
            ax.grid(alpha=.2)
            if c == 1:
                ax.set_xlabel("Anterior radius (mm)")
    axes[0, 0].set_title("Change from the 7.77 mm eye")
    axes[0, 1].set_title("Error after a linear radius correction")
    fig.suptitle("P1 − P2 at XDE = +0.37 mm, YDE = −0.63 mm")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    held_out = axes[0, 0].scatter([], [], marker="s", facecolors="white", edgecolors=".25")
    fig.legend(handles + [held_out], labels + ["Held-out radius"], loc="outside lower center",
               ncol=4, frameon=False)
    fig.savefig(FORWARD_FIGURE, format="svg")
    plt.close(fig)


def main():
    with RAYS.open("rb") as src:
        rays = pickle.load(src)
    geometry = np.asarray(rays["geometries_mm"], dtype=float)
    radii = geometry[:, 0]
    train = np.asarray(rays["train_geometry"], dtype=bool)
    axis = np.asarray(rays["gaze_axis_deg"], dtype=float)
    shifts = np.asarray(rays["shifts_mm"], dtype=float)
    poses = np.asarray(rays["eval_poses"], dtype=float)
    cal = np.asarray(rays["cal_xy_mm"], dtype=float) * 1000
    observations = np.asarray(rays["eval_xy_mm"], dtype=float) * 1000
    if not np.allclose(geometry[:, 1], 13.8) or not train[nominal_index(radii)]:
        raise ValueError("Expected a fixed 13.8 mm pivot and a nominal training eye")
    if cal.shape != (len(radii), len(axis), len(axis), len(shifts), 4, 2):
        raise ValueError("Unexpected calibration layout")
    if observations.shape != (len(radii), len(poses), 4, 2):
        raise ValueError("Matched evaluation poses are required at every radius")
    if not np.all(np.isfinite(cal)) or not np.all(np.isfinite(observations)):
        raise ValueError("Input contains a failed or missing ray")
    shift0 = np.flatnonzero(np.all(np.isclose(shifts, 0), axis=1)).item()
    eyes = np.flatnonzero(~train)
    errors, radius_terms, ranks = direct_tests(cal, observations, radii, train, shift0)
    inferred = radii_from_fixations(cal, axis, radii, train, shift0)
    results = {
        "geometry_mm": geometry, "train_geometry": train, "heldout_radii_mm": radii[eyes],
        "gaze_axis_deg": axis, "eval_poses": poses, "source": RAYS.name,
        "terms": TERM_NAMES, "spots": ("P11", "P12", "P21", "P22"),
        "coefficient_units": "Spot in um, image midpoint offsets u,v in mm. F1 only.",
        "radius_coordinate": "R - 7.77 in mm, or 1/R - 1/7.77 per mm for linear_curvature.",
        "direct_spot_error_um": errors, "direct_radius_terms": radius_terms,
        "affine_design_rank_and_singular_values": ranks,
        "radii_from_nine_zero_slip_fixations_mm": inferred,
    }
    for scheme in ("common", "anchored"):
        coeff, centers, base = fit_spots(cal, shift0, nominal_index(radii), scheme == "anchored")
        models, slopes = fit_radius(coeff, radii, train)
        d_coeff_errors = {name: difference((v - coeff)[eyes]) for name, v in models.items()}
        if scheme == "common":
            ref = coeff[nominal_index(radii)]
            for name, fitted in inferred.items():
                dr = radius_offset(name, fitted).reshape((-1,) + (1,) * ref.ndim)
                models[name + "_fitted_R"] = ref + sum(
                    term * dr**power for power, term in enumerate(slopes[name], start=1))
        models["own_eye"] = coeff
        gaze, optical = test_gaze_maps(axis, eyes, poses, observations, centers, base, models)
        ref_spots = cal[:, :, :, shift0].reshape(cal.shape[:3] + (8,))
        base_spots = ref_spots if scheme == "anchored" else np.zeros_like(ref_spots)
        spot_gaze, spot_optical = test_gaze_maps(axis, eyes, poses, observations, centers,
                                                 base_spots, models, all_spots=True)
        results[scheme] = {
            "spot_coeff_um": coeff, "center_mm": centers, "base_difference_um": base,
            "radius_terms": slopes, "d_coeff_errors": d_coeff_errors,
            "gaze_error_arcmin": gaze, "fixed_gaze_difference_error_um": optical,
            "four_spot_gaze_error_arcmin": spot_gaze, "four_spot_fixed_gaze_error_um": spot_optical,
        }
    plot(radii, train, axis, results)
    plot_forward(radii, train, poses, observations, results)
    pending = RESULT.with_suffix(".tmp")
    with pending.open("wb") as dst:
        pickle.dump(results, dst, protocol=pickle.HIGHEST_PROTOCOL)
    pending.replace(RESULT)
    describe_result(results)


if __name__ == "__main__":
    main()
