"""Compare measured F1 D(M) coefficients for symmetric anterior corneal radii."""

import csv
import pickle

import numpy as np

from p2_finite_quadratic_geometry_fit import DATA, FIGURE, RAYS, TERM_NAMES, difference, fit_spots, plt


NEW_RAYS = DATA / "p2_finite_quadratic_geometry_r7p54_rays.pkl"
TABLE = FIGURE.with_name("p2_finite_symmetric_radius_coefficients_by_gaze.csv")
PLOT = FIGURE.with_name("p2_finite_symmetric_radius_quadratic_terms.svg")
RADII = np.array([7.50, 7.54, 7.77, 8.00, 8.30])
LOW, REF, HIGH = 1, 2, 3
TRAIN_ENDPOINTS = [0, 4]
TARGETS = [LOW, HIGH]
UNITS = ("um", "um/mm", "um/mm", "um/mm^2", "um/mm^2", "um/mm^2")


def read_calibration():
    with RAYS.open("rb") as src:
        old = pickle.load(src)
    with NEW_RAYS.open("rb") as src:
        new = pickle.load(src)
    for key in ("lens_sha256", "view_order", "field", "coordinate_order", "pivot_mm", "conic_s4"):
        if old["metadata"][key] != new["metadata"][key]:
            raise ValueError(f"Inconsistent optical configuration for {key}")
    for key in ("gaze_axis_deg", "shifts_mm"):
        np.testing.assert_array_equal(old[key], new[key])
    cal = []
    for i, radius in enumerate(RADII):
        rays = new if i == LOW else old
        idx = np.flatnonzero(np.all(np.isclose(rays["geometries_mm"], [radius, 13.8]), axis=1)).item()
        spots = np.asarray(rays["cal_xy_mm"][idx])
        if (not np.all(np.isfinite(spots)) or np.any(rays["cal_rer"][idx])
                or not np.all(rays["cal_branch_ok"][idx]) or np.max(rays["cal_stop_mm"][idx]) > 1e-6):
            raise ValueError(f"Unverified calibration ray at R={radius}")
        cal.append(spots)
    shift0 = np.flatnonzero(np.all(old["shifts_mm"] == 0, axis=1)).item()
    return np.asarray(old["gaze_axis_deg"]), np.stack(cal), shift0


def read_coefficients():
    axis, cal, shift0 = read_calibration()
    # Use the same nominal-eye midpoint at each gaze for all five prescriptions.
    spots, _, _ = fit_spots(1000 * cal, shift0, REF, anchored=False)
    return axis, difference(spots)


def train_models(c):
    ref = c[REF]
    r = RADII[TRAIN_ENDPOINTS]
    dr = r - RADII[REF]
    dr2 = r**2 - RADII[REF]**2
    y = c[TRAIN_ENDPOINTS] - ref
    linear = np.tensordot(dr / (dr @ dr), y, axes=1)
    affine_squared = np.tensordot(dr2 / (dr2 @ dr2), y, axes=1)
    design = np.column_stack((dr, dr**2))
    polynomial = np.linalg.solve(design, y.reshape(2, -1)).reshape((2,) + ref.shape)
    return ref, linear, affine_squared, polynomial[0], polynomial[1]


def predict(radii, params):
    ref, linear, affine_squared, s, q = params
    r = np.asarray(radii).reshape((-1,) + (1,) * ref.ndim)
    dr = r - RADII[REF]
    return {
        "linear_R": ref + dr * linear,
        "proportional_R2": ref * (r / RADII[REF])**2,
        "affine_R2": ref + (r**2 - RADII[REF]**2) * affine_squared,
        "general_quadratic_R": ref + dr * (s + dr * q),
    }


def write_table(axis, c, params, predictions, *, path=TABLE, outputs=("Dx", "Dy")):
    ref, linear, affine_squared, s, q = params
    midpoint_error = (c[LOW] + c[HIGH]) / 2 - ref
    half_step = RADII[HIGH] - RADII[REF]
    symmetric_slope = (c[HIGH] - c[LOW]) / (2 * half_step)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow([
            "ade_deg", "bde_deg", "output", "image_term", "coefficient_unit",
            "measured_R7p50", "measured_R7p54", "reference_R7p77", "measured_R8p00", "measured_R8p30",
            "endpoint_mean_minus_reference", "observed_symmetric_slope_per_mm_radius",
            "observed_symmetric_q_per_mm_radius_squared", "slope_linear_R", "slope_affine_R2",
            "s_general_quadratic_R", "q_general_quadratic_R",
            *[f"{name}_prediction_minus_measured_{tag}" for name in predictions
              for tag in ("R7p54", "R8p00")],
        ])
        for ia, ade in enumerate(axis):
            for ib, bde in enumerate(axis):
                for component, output in enumerate(outputs):
                    for t, term in enumerate(TERM_NAMES):
                        key = (ia, ib, t, component)
                        writer.writerow([
                            ade, bde, output, term, UNITS[t], *c[(slice(None),) + key],
                            midpoint_error[key], symmetric_slope[key], midpoint_error[key] / half_step**2,
                            linear[key], affine_squared[key], s[key], q[key],
                            *[p[(j,) + key] - c[(eye,) + key] for p in predictions.values()
                              for j, eye in enumerate(TARGETS)],
                        ])


def plot_quadratic_terms(axis, c, params, *, path=PLOT, label="D"):
    i = np.flatnonzero(np.isclose(axis, 12.5)).item()
    selected = tuple(term[i, i] for term in params)
    r = np.linspace(RADII.min(), RADII.max(), 151)
    curves = predict(r, selected)
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.3), sharex=True, layout="constrained")
    for component, row in enumerate(axes):
        for term, ax in enumerate(row, start=3):
            y = c[:, i, i, term, component]
            for name, law_label, color, style in (
                ("linear_R", "Linear in R", "#387245", "-."),
                ("proportional_R2", "Proportional to R²", "#777777", ":"),
                ("affine_R2", "Linear in R²", "#225c91", "--"),
                ("general_quadratic_R", "General quadratic in R", "#a5492c", "-"),
            ):
                ax.plot(r, curves[name][:, term, component], color=color, ls=style, lw=1.4, label=law_label)
            ax.scatter(RADII[[0, REF, 4]], y[[0, REF, 4]], color="black", s=18,
                       zorder=3, label="Training")
            ax.scatter(RADII[TARGETS], y[TARGETS], facecolors="white", edgecolors="black", s=30,
                       marker="s", zorder=4, label="Held out")
            ax.grid(alpha=.2)
            if component == 0:
                ax.set_title(("$u^2$", "$uv$", "$v^2$")[term - 3])
            else:
                ax.set_xlabel("Anterior radius (mm)")
            if term == 3:
                ax.set_ylabel(f"{label} {('X', 'Y')[component]} coefficient (µm/mm²)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"{label} quadratic image coefficients at ADE = BDE = +12.5°")
    fig.savefig(path, format="svg")
    plt.close(fig)


def main():
    axis, c = read_coefficients()
    params = train_models(c)
    preds = predict(RADII[TARGETS], params)
    write_table(axis, c, params, preds)
    plot_quadratic_terms(axis, c, params)
    i = np.flatnonzero(np.isclose(axis, 12.5)).item()
    for output, component in enumerate(("Dx", "Dy")):
        print(component, "measured C(7.54), C(7.77), C(8.00) by image term")
        print(np.round(c[[LOW, REF, HIGH], i, i, :, output].T, 6))
    scale = np.sqrt(np.mean((c[TARGETS] - c[REF])**2, axis=(0, 1, 2)))
    for name, p in preds.items():
        error = np.sqrt(np.mean((p - c[TARGETS])**2, axis=(0, 1, 2)))
        print(name, "held-out relative RMS error (%) for u², uv, v² by Dx, Dy")
        print(np.round(100 * error[3:] / scale[3:], 4))


if __name__ == "__main__":
    main()
