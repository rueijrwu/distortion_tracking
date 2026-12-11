"""Predict the P1 chief ray of a rotated anterior conic and validate one CODE V eye.

All lengths are mm and input angles are degrees. The bench frame is the neutral
S2 eye frame, with the corneal vertex at the origin and +Z pointing into the eye.
The analytical predictor uses no traced coordinates or fitted camera scale.
"""

import argparse
import csv
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/p2_raytrace/p2_finite_eight_zoom_xyde_ade_bde_3x3x51x51.pkl"
OUTPUT = ROOT / "runs/p2_finite_normal_plot"
LENS_SHA256 = "ebc68be26ac2b82d4af184fdb1179b2b1d275b47601879a9c831edd7baeca441"
PIVOT_DEPTH_MM = 13.8
ARM_RADIUS_MM = 30.8
CAMERA_YDE_MM = 3.617758295882168
CAMERA_XDE_MM = 3.617758295882
# Each arm specifies (ade_s1_deg, bde_s1_deg, xde_s8_mm, yde_s8_mm, ade_s8_deg, bde_s8_deg).
ARM_SPECS = {
    "y1": (-35.0, 0.0, 0.0, CAMERA_YDE_MM, 35.0, 0.0),
    "y2": (35.0, 0.0, 0.0, -CAMERA_YDE_MM, -35.0, 0.0),
    "x1": (0.0, -35.0, -CAMERA_XDE_MM, 0.0, 0.0, 35.0),
    "x2": (0.0, 35.0, CAMERA_XDE_MM, 0.0, 0.0, -35.0),
}
VIEW_ANGLES_DEG = {f"p1{arm}": spec for arm, spec in ARM_SPECS.items()}
FIELD_X_MM = {1: 0.0}


@dataclass(frozen=True)
class Eye:
    radius_mm: float = 7.77
    conic: float = -0.15
    pivot_depth_mm: float = 13.8
    clear_radius_mm: float = 7.0


@dataclass(frozen=True)
class Camera:
    """A centered ideal lens in air. Row vectors are its local X,Y,Z axes in bench axes."""
    stop_xyz_mm: np.ndarray
    axes: np.ndarray
    focal_length_mm: float
    back_focal_length_mm: float
    rear_vertex_to_sensor_mm: float


@dataclass(frozen=True)
class ChiefRay:
    cornea_local_xyz_mm: np.ndarray
    stop_local_xy_mm: np.ndarray
    stop_local_direction: np.ndarray
    sensor_xy_mm: np.ndarray
    inside_clear_aperture: np.ndarray


def rotate_x(v, angle):
    x, y, z = np.moveaxis(v, -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack(np.broadcast_arrays(x, c * y - s * z, s * y + c * z), axis=-1)


def rotate_y(v, angle):
    x, y, z = np.moveaxis(v, -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack(np.broadcast_arrays(c * x + s * z, y, -s * x + c * z), axis=-1)


def outer(v):
    return v[..., :, None] * v[..., None, :]


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def reflection_point(source, stop, eye):
    """Find the front-sag stationary point of |p-source| + |p-stop| in eye axes."""
    radius, shape = eye.radius_mm, 1.0 + eye.conic
    max_rho = (0.9995 * radius / np.sqrt(shape)) if shape > 0 else np.inf
    center = np.array([0.0, 0.0, radius])
    bisector = unit(unit(source - center) + unit(stop - center))
    xy = radius * bisector[..., :2]
    if np.isfinite(max_rho):
        r0 = np.linalg.norm(xy, axis=-1, keepdims=True)
        xy = np.where(r0 > 0.85 * max_rho, xy * (0.85 * max_rho / np.maximum(r0, 1e-12)), xy)

    def path_length(xy_cand):
        rho2_c = np.sum(xy_cand * xy_cand, axis=-1)
        rad_c = radius**2 - shape * rho2_c
        valid_c = rad_c > 0
        w_c = np.sqrt(np.where(valid_c, rad_c, 1.0))
        z_c = rho2_c / (radius + w_c)
        p_c = np.concatenate((xy_cand, z_c[..., None]), axis=-1)
        val = np.linalg.norm(p_c - source, axis=-1) + np.linalg.norm(p_c - stop, axis=-1)
        return np.where(valid_c, val, np.inf)

    for _ in range(80):
        rho2 = np.sum(xy * xy, axis=-1)
        radicand = radius**2 - shape * rho2
        if np.any(radicand <= 0):
            raise ValueError("The trial point left the real front branch of the conic.")
        w = np.sqrt(radicand)
        z = rho2 / (radius + w)
        p = np.concatenate((xy, z[..., None]), axis=-1)
        sag_gradient = xy / w[..., None]
        first_form = np.eye(2) + outer(sag_gradient)
        sag_hessian = (np.eye(2) + shape * outer(sag_gradient)) / w[..., None, None]

        gradient = np.zeros_like(xy)
        hessian = np.zeros_like(first_form)
        current_len = np.zeros_like(rho2)
        for end in (source, stop):
            delta = p - end
            distance = np.linalg.norm(delta, axis=-1)
            current_len += distance
            direction = delta / distance[..., None]
            tangent = direction[..., :2] + direction[..., 2, None] * sag_gradient
            gradient += tangent
            hessian += (first_form - outer(tangent)) / distance[..., None, None]
            hessian += direction[..., 2, None, None] * sag_hessian
        if np.max(np.abs(gradient)) < 5e-14:
            break
        tr = hessian[..., 0, 0] + hessian[..., 1, 1]
        det = hessian[..., 0, 0] * hessian[..., 1, 1] - hessian[..., 0, 1] * hessian[..., 1, 0]
        lam_min = 0.5 * tr - np.sqrt(np.maximum(0.0, 0.25 * tr * tr - det))
        reg = np.maximum(0.0, 1e-6 - lam_min)
        reg_h = hessian + reg[..., None, None] * np.eye(2)
        step = np.linalg.solve(reg_h, gradient[..., None])[..., 0]
        step_scale = np.maximum(1.0, np.linalg.norm(step, axis=-1) / (0.3 * radius))
        delta = step / step_scale[..., None]
        for _ in range(30):
            cand = xy - delta
            improve = path_length(cand) <= current_len + 1e-14
            if np.all(improve):
                break
            delta = np.where(improve[..., None], delta, 0.5 * delta)
        xy = xy - delta
    else:
        raise RuntimeError("The conic reflection solve did not converge.")

    outward = unit(np.concatenate((sag_gradient, -np.ones_like(z)[..., None]), axis=-1))
    incident = unit(p - source)
    incidence = np.sum(incident * outward, axis=-1, keepdims=True)
    if np.any(incidence >= 0) or np.any(np.sum((stop - p) * outward, axis=-1) <= 0):
        raise ValueError("The source or stop lies behind the local reflecting surface.")
    reflected = incident - 2.0 * incidence * outward
    return p, reflected


def trace_chief_ray(ade_deg, bde_deg, source_xyz_mm, camera, eye=Eye(), *,
                    xde_mm=0.0, yde_mm=0.0):
    """Trace a finite source via the rotated conic and a specified stop center.

    Angles and translations broadcast. XDE/YDE move the rigid eye and its pivot
    in the fixed bench frame; the camera and source stay fixed. Coordinates
    returned at the cornea, camera stop, and sensor are in their local frames.
    Camera +Z faces the eye. All camera distances use this signed convention.
    """
    params = (eye.radius_mm, eye.conic, eye.pivot_depth_mm, eye.clear_radius_mm)
    if not np.all(np.isfinite(params)) or min(params[0], params[2], params[3]) <= 0:
        raise ValueError("Use finite eye parameters and positive radius, depth, and aperture.")
    a, b, tx, ty = np.broadcast_arrays(np.deg2rad(ade_deg), np.deg2rad(bde_deg), xde_mm, yde_mm)
    if not all(np.all(np.isfinite(value)) for value in (a, b, tx, ty)):
        raise ValueError("Gaze angles and eye translations must be finite.")
    source = np.asarray(source_xyz_mm, dtype=float)
    stop = np.asarray(camera.stop_xyz_mm, dtype=float)
    camera_axes = np.asarray(camera.axes, dtype=float)
    if source.shape != (3,) or stop.shape != (3,) or not np.all(np.isfinite([source, stop])):
        raise ValueError("The finite source and stop must each have three finite coordinates.")
    if camera_axes.shape != (3, 3) or not np.allclose(camera_axes @ camera_axes.T, np.eye(3)):
        raise ValueError("Camera axes must form an orthonormal frame.")
    pivot = np.array([0.0, 0.0, eye.pivot_depth_mm])
    moved_pivot = pivot + np.stack((tx, ty, np.zeros_like(tx)), axis=-1)

    # CODE V's local-to-bench tilt at S3 is Rx(-ADE) @ Ry(-BDE).
    def bench_to_eye(point):
        return pivot + rotate_y(rotate_x(point - moved_pivot, a), b)

    p, reflected = reflection_point(bench_to_eye(source), bench_to_eye(stop), eye)
    p_bench = moved_pivot + rotate_x(rotate_y(p - pivot, -b), -a)
    d_bench = rotate_x(rotate_y(reflected, -b), -a)
    p_camera = (p_bench - stop) @ camera_axes.T
    d_camera = d_bench @ camera_axes.T
    slopes = d_camera[..., :2] / d_camera[..., 2, None]
    stop_xy = p_camera[..., :2] - p_camera[..., 2, None] * slopes
    if np.any(d_camera[..., 2] >= 0) or np.max(np.linalg.norm(stop_xy, axis=-1)) > 1e-9:
        raise RuntimeError("The independently reflected ray missed the center of S9.")

    # MFL and MBF are signed for right-to-left propagation. The front nodal
    # center is at the stop in this ideal module. A centered ray has the same
    # slope at the rear nodal center. H' lies MBF-MFL from the rear vertex.
    rear_nodal_to_sensor_mm = (camera.rear_vertex_to_sensor_mm
                               + camera.focal_length_mm - camera.back_focal_length_mm)
    sensor_xy = rear_nodal_to_sensor_mm * slopes
    within = np.linalg.norm(p[..., :2], axis=-1) <= eye.clear_radius_mm
    return ChiefRay(p, stop_xy, d_camera, sensor_xy, within)


def arm_frames(arm_spec, field=1):
    """Finite source, source axes, and calibrated camera in the neutral S2 frame."""
    if field not in FIELD_X_MM:
        raise ValueError(f"Unsupported source field {field!r}; expected one of {tuple(FIELD_X_MM)}.")
    if isinstance(arm_spec, str):
        arm_spec = VIEW_ANGLES_DEG.get(arm_spec, ARM_SPECS.get(arm_spec))
        if arm_spec is None:
            raise KeyError(f"Unknown arm specification {arm_spec!r}.")
    elif isinstance(arm_spec, (int, float, np.floating)):
        yde_cam = CAMERA_YDE_MM if arm_spec < 0 else (-CAMERA_YDE_MM if arm_spec > 0 else 0.0)
        arm_spec = (float(arm_spec), 0.0, 0.0, yde_cam, -float(arm_spec), 0.0)
    ade_s1, bde_s1, xde_s8, yde_s8, ade_s8, bde_s8 = arm_spec
    a1, b1 = np.deg2rad(ade_s1), np.deg2rad(bde_s1)
    source_axes = rotate_y(rotate_x(np.eye(3), a1), b1)
    # SO lies 30.8 mm from S1 ("SRC_RC"), which sits at (0, 0, 13.8) in S2.
    source = (
        np.array([0.0, 0.0, PIVOT_DEPTH_MM])
        + FIELD_X_MM[field] * source_axes[0]
        - ARM_RADIUS_MM * source_axes[2]
    )
    # S8 ("CAM_RC") sits at (XDE_S8, YDE_S8, 13.8) in S2 and advances THI_S8 = -30.8 mm to S9.
    a8, b8 = np.deg2rad(ade_s8), np.deg2rad(bde_s8)
    cam_axes = rotate_x(rotate_y(np.eye(3), -b8), -a8)
    stop = np.array([xde_s8, yde_s8, PIVOT_DEPTH_MM]) - ARM_RADIUS_MM * cam_axes[2]
    camera = Camera(
        stop_xyz_mm=stop,
        axes=cam_axes,
        focal_length_mm=-5.83,
        back_focal_length_mm=-3.2,
        rear_vertex_to_sensor_mm=-5.70370497261885,
    )
    return source, source_axes, camera


def bench_geometry(arm_spec, field=1):
    """Finite source and calibrated camera in the neutral anterior-vertex frame."""
    source, _, camera = arm_frames(arm_spec, field)
    return source, camera


def predict_p1(ade_deg, bde_deg, view="p1y1", field=1, eye=Eye(), *, xde_mm=0.0, yde_mm=0.0):
    """Use the source, stop, camera module, and sensor of Lens/p2_finite.seq."""
    source, camera = bench_geometry(VIEW_ANGLES_DEG[view], field)
    return trace_chief_ray(ade_deg, bde_deg, source, camera, eye, xde_mm=xde_mm, yde_mm=yde_mm)


def fit_biometry(ade_deg, bde_deg, measured_xy_mm, initial_eye):
    """Fit R, K and pivot depth directly to observed P1 sensor positions.

    Keys of measured_xy_mm are (view, field), e.g. ("p11", 1). For each key,
    the final axis is [X,Y] in the corresponding calibrated sensor frame in mm.
    NaN represents an unobserved spot. Use a plausible initial eye for this
    local least-squares problem. Every observation is at zero translation.
    """
    from scipy.optimize import least_squares

    a, b = np.broadcast_arrays(ade_deg, bde_deg)
    samples = []
    for (view, field), xy in measured_xy_mm.items():
        xy = np.asarray(xy, dtype=float)
        if xy.shape != a.shape + (2,):
            raise ValueError("Each gaze must have a corresponding [X,Y] observation.")
        keep = np.all(np.isfinite(xy), axis=-1)
        if np.any(keep):
            samples.append((view, field, a[keep], b[keep], xy[keep]))
    if not samples or not any(np.any(aa != 0) or np.any(bb != 0)
                              for _, _, aa, bb, _ in samples):
        raise ValueError("Rotation-center depth requires measurements at nonzero gaze.")

    def image_residual_um(parameters):
        eye = Eye(*parameters, clear_radius_mm=initial_eye.clear_radius_mm)
        residuals = []
        for view, field, aa, bb, observed in samples:
            predicted = predict_p1(aa, bb, view, field, eye).sensor_xy_mm
            residuals.append((1000 * (predicted - observed)).ravel())
        return np.concatenate(residuals)

    result = least_squares(
        image_residual_um,
        (initial_eye.radius_mm, initial_eye.conic, initial_eye.pivot_depth_mm),
        bounds=([0.0, -np.inf, 0.0], [np.inf, np.inf, np.inf]),
        x_scale="jac", jac="3-point", ftol=1e-12, xtol=1e-12, gtol=1e-12,
    )
    if not result.success:
        raise RuntimeError(result.message)
    if np.linalg.matrix_rank(result.jac) < 3:
        raise ValueError("These observed gaze positions do not constrain all three parameters.")
    return Eye(*result.x, clear_radius_mm=initial_eye.clear_radius_mm)


def read_reference(path):
    with path.open("rb") as file:
        data = pickle.load(file)
    meta = data["metadata"]
    if meta["lens_sha256"].lower() != LENS_SHA256 or meta["stop_surface"] != 9:
        raise ValueError("This comparison requires the nominal S9 lens prescription.")
    shifts = []
    for axis in ("xde_mm", "yde_mm"):
        indices = np.flatnonzero(np.asarray(data[axis]) == 0.0)
        if indices.size != 1:
            raise ValueError(f"Expected a single zero in {axis}.")
        shifts.append(int(indices[0]))
    neutral = tuple(shifts)
    ade, bde = (np.asarray(data[key], dtype=float) for key in ("ade_deg", "bde_deg"))
    measured = {}
    for view in VIEW_ANGLES_DEG:
        for field in FIELD_X_MM:
            key = f"{view}_f{field}"
            xy = np.stack([data[f"{key}_{axis}_mm"][neutral] for axis in "xy"], axis=-1)
            if xy.shape != (ade.size, bde.size, 2) or not np.all(np.isfinite(xy)):
                raise ValueError(f"Unexpected shape or nonfinite image coordinates for {key}.")
            if np.any(data[f"{key}_rer"][neutral] != 0):
                raise ValueError(f"CODE V reference rays have nonzero final RER for {key}.")
            measured[view, field] = xy
    return ade, bde, measured


def write_positions(path, ade, bde, rays, reference, errors_nm):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "view", "field", "ade_deg", "bde_deg", "inside_s4_clear_aperture",
            "s4_x_mm", "s4_y_mm", "s4_z_mm", "s9_x_mm", "s9_y_mm",
            "s9_dir_x", "s9_dir_y", "s9_dir_z", "analytical_x_mm", "analytical_y_mm",
            "codev_x_mm", "codev_y_mm", "xy_error_nm",
        ))
        for k, ray in rays.items():
            view, field = k
            for i, j in np.ndindex(ade.size, bde.size):
                writer.writerow((
                    view.upper(), field, ade[i], bde[j], bool(ray.inside_clear_aperture[i, j]),
                    *ray.cornea_local_xyz_mm[i, j], *ray.stop_local_xy_mm[i, j],
                    *ray.stop_local_direction[i, j], *ray.sensor_xy_mm[i, j],
                    *reference[k][i, j], errors_nm[k][i, j],
                ))


def plot_comparison(path, ade, bde, rays, reference, max_error_nm, all_inside):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.15), constrained_layout=True)
    zero_ade = np.flatnonzero(ade == 0).item()
    zero_bde = np.flatnonzero(bde == 0).item()
    for ax, angles, idx, keys, labels, component in (
        (axes[0], bde, (zero_ade, slice(None)), [("p1x1", 1), ("p1x2", 1)], ["P1X1", "P1X2"], 0),
        (axes[1], ade, (slice(None), zero_bde), [("p1y1", 1), ("p1y2", 1)], ["P1Y1", "P1Y2"], 1),
    ):
        for key, name, color in zip(keys, labels, ("#326596", "#b65330")):
            predicted = 1000 * rays[key].sensor_xy_mm[idx][..., component]
            measured = 1000 * reference[key][idx][..., component]
            ax.plot(angles, predicted, color=color, label=f"{name} analytical")
            ax.plot(angles[::5], measured[::5], "o", ms=4.2, color=color,
                    markerfacecolor="none", label=f"{name} CODE V")
        ax.grid(color="#d9d9d9", linewidth=0.7)
        ax.legend(fontsize=8)
    axes[0].set(xlabel="BDE (deg)", ylabel="Image X (µm)", title="F1 at ADE = 0°")
    axes[1].set(xlabel="ADE (deg)", ylabel="Image Y (µm)", title="F1 at BDE = 0°")
    ax = axes[2]
    ax.set_facecolor("#e3e3e3")
    mesh = ax.pcolormesh(bde, ade, np.ma.array(max_error_nm, mask=~all_inside),
                         shading="nearest", cmap="viridis", vmin=0)
    ax.set(xlabel="BDE (deg)", ylabel="ADE (deg)", title="Analytical vs CODE V", aspect="equal")
    ax.legend(handles=[Patch(facecolor="#e3e3e3", label="One or more rays outside S4")],
              loc="lower center", bbox_to_anchor=(0.5, -0.34), fontsize=8)
    fig.colorbar(mesh, ax=ax, label="Maximum XY error (nm)", shrink=0.85)
    fig.savefig(path, format="svg")
    plt.close(fig)


def validate(reference_path, output_dir):
    ade, bde, reference = read_reference(reference_path)
    a, b = np.meshgrid(ade, bde, indexing="ij")
    rays = {k: predict_p1(a, b, *k) for k in reference}
    errors_nm = {k: 1e6 * np.linalg.norm(ray.sensor_xy_mm - reference[k], axis=-1)
                 for k, ray in rays.items()}
    errors = np.stack(list(errors_nm.values()))
    inside = np.stack([ray.inside_clear_aperture for ray in rays.values()])
    all_inside = inside.all(axis=0)
    stop_max = max(np.linalg.norm(ray.stop_local_xy_mm, axis=-1).max() for ray in rays.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    table = output_dir / "p1_finite_analytic_codev_positions.csv"
    figure = output_dir / "p1_finite_analytic_codev.svg"
    write_positions(table, ade, bde, rays, reference, errors_nm)
    plot_comparison(figure, ade, bde, rays, reference, errors.max(axis=0), all_inside)

    print(f"{a.size} gazes, {errors.size} P1 chief rays, {np.count_nonzero(~inside)} outside S4.")
    print(f"All {len(rays)} reflections fall inside S4 at {all_inside.sum()} gazes.")
    print(f"Maximum analytical stop intercept radius is {stop_max:.6g} mm.")
    for k, err in errors_nm.items():
        print(f"{k[0].upper()} F{k[1]} has XY RMS {np.sqrt(np.mean(err**2)):.6g} nm"
              f" and max {err.max():.6g} nm.")
    for label, err in (("All geometrical rays", errors), ("Inside S4", errors[inside])):
        print(f"{label} have XY RMS {np.sqrt(np.mean(err**2)):.6g} nm and max {err.max():.6g} nm.")
    view_i, i, j = np.unravel_index(np.argmax(errors), errors.shape)
    print(f"Maximum error occurs at {tuple(reference)[view_i]}, ADE {ade[i]}, BDE {bde[j]}.")

    # Recover the same prescription from an interior subset. All other gaze
    # locations remain available to check predictions of the fitted parameters.
    targets = (-20, -10, 0, 10, 20)
    selected_a = [ade[np.abs(ade - value).argmin()] for value in targets]
    selected_b = [bde[np.abs(bde - value).argmin()] for value in targets]
    selected = np.isin(a, selected_a) & np.isin(b, selected_b)
    observations = {
        k: np.where(rays[k].inside_clear_aperture[selected, None], xy[selected], np.nan)
        for k, xy in reference.items()
    }
    initial = Eye(radius_mm=8.0, conic=-0.40, pivot_depth_mm=14.5)
    recovered = fit_biometry(a[selected], b[selected], observations, initial)
    withheld_errors = []
    for k, ray in rays.items():
        held = ~selected & ray.inside_clear_aperture
        if np.any(held):
            predicted = predict_p1(a[held], b[held], *k, eye=recovered).sensor_xy_mm
            withheld_errors.extend(np.linalg.norm(predicted - reference[k][held], axis=-1) * 1e6)
    print(f"Direct physical fit to {selected.sum()} gaze targets recovered R={recovered.radius_mm:.9f} mm,"
          f" K={recovered.conic:.9f}, L={recovered.pivot_depth_mm:.9f} mm.")
    if withheld_errors:
        withheld_errors = np.asarray(withheld_errors)
        print(f"Fitted eye on {withheld_errors.size} withheld in-aperture rays has XY RMS"
              f" {np.sqrt(np.mean(withheld_errors**2)):.6g} nm and max {withheld_errors.max():.6g} nm.")
    print(table)
    print(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    validate(args.reference, args.output_dir)
