"""Compare P2 shifts at a matched +1.000 um (+1000 nm) P1 shift for 0-conic vs non-0-conic eyes.

All poses use physical 3D rigid-body coordinates relative to the glasses frame:
  pose = (alpha_deg, beta_deg, Tx_mm, Ty_mm, Tz_mm)
where (alpha, beta) rotate the rigid eye about its rotation center C_rot = (0, 0, L)
with R(alpha, beta) = Rx(alpha) @ Ry(beta), and T = (Tx, Ty, Tz) translates the rigid
eye relative to the fixed camera/LED assembly:
  x_glasses = C_rot + T + R(alpha, beta) @ (x_eye - C_rot).

Models compared (actual eye radii R1 = 7.77 mm, t = 0.55 mm, R2 = 6.40 mm, L = 13.8 mm):
  - zero_conic:    K1 = 0.0,    K2 = 0.0
  - nonzero_conic: K1 = -0.150, K2 = -0.275

Run from the repository root:
  python Script/finite_studies p1_p2_3d_pose_separation
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, least_squares

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from p1_finite_analytic_calibration import (
    Eye,
    bench_geometry,
    reflection_point,
    rotate_x,
    rotate_y,
    unit,
)
from p2_finite_direct import Cornea, hit_conic, refract

ROOT = SCRIPT_DIR.parent
CODEV_FIXTURE = ROOT / "data" / "p2_raytrace" / "p1_p2_finite_offgrid_40poses_continued.npz"
OUTPUT_DIR = ROOT / "runs" / "p1_p2_3d_pose_separation"

_ARM_ANGLES_DEG = (-60.0, -60.0, 60.0, 60.0)
_FIELDS = (1, 2, 1, 2)


def _build_rig():
    srcs, stops, cam_axes, src_axes, scales = [], [], [], [], []
    for ang_deg, field in zip(_ARM_ANGLES_DEG, _FIELDS):
        src, cam = bench_geometry(ang_deg, field)
        srcs.append(src)
        stops.append(cam.stop_xyz_mm)
        cam_axes.append(cam.axes)
        rad = np.deg2rad(ang_deg)
        c, s = np.cos(rad), np.sin(rad)
        src_axes.append([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
        scales.append(cam.rear_vertex_to_sensor_mm + cam.focal_length_mm - cam.back_focal_length_mm)
    return (
        np.asarray(srcs, dtype=float),
        np.asarray(stops, dtype=float),
        np.asarray(cam_axes, dtype=float),
        np.asarray(src_axes, dtype=float),
        np.asarray(scales, dtype=float),
    )


SRCS, STOPS, CAM_AXES, SRC_AXES, SCALES = _build_rig()

FD_STEP = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4], dtype=float)
PARAM_UNIT = np.array([1.0 / 60.0, 1.0 / 60.0, 1e-3, 1e-3, 1e-3], dtype=float)
NOISE_NM = 75.0
TARGET_P1_SHIFT_NM = 1000.0

ZERO_CONIC = Cornea(7.77, 0.0, 0.55, 6.40, 0.0)
NONZERO_CONIC = Cornea(7.77, -0.15, 0.55, 6.40, -0.275)
MODELS = (
    ("zero_conic", ZERO_CONIC),
    ("nonzero_conic", NONZERO_CONIC),
)

BASE_POSES = (
    ("neutral", np.array([0.0, 0.0, 0.0, 0.0, 0.0])),
    ("horiz_15", np.array([0.0, 15.0, 0.0, 0.0, 0.0])),
    ("vert_-15", np.array([-15.0, 0.0, 0.0, 0.0, 0.0])),
    ("oblique", np.array([-12.5, 12.5, 0.0, 0.0, 0.0])),
)


def forward_3d(poses, cornea: Cornea = NONZERO_CONIC, *, spot_mask: np.ndarray | None = None):
    """Trace P1 and P2 chief rays for rigid-body poses (..., 5) = [alpha, beta, Tx, Ty, Tz]."""
    p = np.asarray(poses, dtype=float)
    lead_shape = p.shape[:-1]
    alpha = np.deg2rad(p[..., 0])[..., None]
    beta = np.deg2rad(p[..., 1])[..., None]
    T = p[..., None, 2:5]
    pivot = np.array([0.0, 0.0, cornea.pivot_depth_mm], dtype=float)
    moved_pivot = pivot + T

    if spot_mask is not None:
        mask = np.asarray(spot_mask, dtype=bool)
        p1_idx = np.flatnonzero(mask[:4])
        p2_idx = np.flatnonzero(mask[4:])
    else:
        p1_idx = np.arange(4)
        p2_idx = np.arange(4)

    p1_xy = np.empty(lead_shape + (len(p1_idx), 2), dtype=float)
    p1_vis = np.empty(lead_shape + (len(p1_idx),), dtype=bool)
    if len(p1_idx):
        srcs1, stops1, cam1, scales1 = SRCS[p1_idx], STOPS[p1_idx], CAM_AXES[p1_idx], SCALES[p1_idx]
        src_eye1 = pivot + rotate_y(rotate_x(srcs1 - moved_pivot, -alpha), -beta)
        stop_eye1 = pivot + rotate_y(rotate_x(stops1 - moved_pivot, -alpha), -beta)
        e1 = Eye(cornea.front_radius_mm, cornea.front_conic, cornea.pivot_depth_mm, cornea.clear_radius_mm)
        p1_pt, p1_refl = reflection_point(src_eye1, stop_eye1, e1)
        d_bench = rotate_x(rotate_y(p1_refl, beta), alpha)
        d_cam = np.einsum("cij,...cj->...ci", cam1, d_bench)
        p1_xy = scales1[:, None] * (d_cam[..., :2] / d_cam[..., 2:3])
        p1_vis = np.linalg.norm(p1_pt[..., :2], axis=-1) <= cornea.clear_radius_mm

    p2_xy = np.empty(lead_shape + (len(p2_idx), 2), dtype=float)
    p2_vis = np.empty(lead_shape + (len(p2_idx),), dtype=bool)
    if len(p2_idx):
        srcs2, stops2 = SRCS[p2_idx], STOPS[p2_idx]
        cam2, s_axes2, scales2 = CAM_AXES[p2_idx], SRC_AXES[p2_idx], SCALES[p2_idx]
        src_eye2 = pivot + rotate_y(rotate_x(srcs2 - moved_pivot, -alpha), -beta)
        stop_eye2 = pivot + rotate_y(rotate_x(stops2 - moved_pivot, -alpha), -beta)

        v_back = np.array([0.0, 0.0, cornea.thickness_mm], dtype=float)
        e2_seed = Eye(cornea.back_radius_mm, cornea.back_conic, cornea.pivot_depth_mm - cornea.thickness_mm)
        _, p2_refl0 = reflection_point(src_eye2 - v_back, stop_eye2 - v_back, e2_seed)
        d0_bench = rotate_x(rotate_y(p2_refl0, beta), alpha)
        d0_cam = np.einsum("cij,...cj->...ci", cam2, d0_bench)
        slopes = d0_cam[..., :2] / d0_cam[..., 2:3]

        def p2_miss(sl):
            local = unit(np.concatenate((sl, np.ones_like(sl[..., :1])), axis=-1))
            d_b = np.einsum("cji,...cj->...ci", cam2, local)
            d_e = rotate_y(rotate_x(d_b, -alpha), -beta)
            p6, n6 = hit_conic(stop_eye2, d_e, cornea.front_radius_mm, cornea.front_conic, 0.0)
            inw = refract(d_e, n6, 1.0 / cornea.index)
            p5, n5 = hit_conic(p6, inw, cornea.back_radius_mm, cornea.back_conic, cornea.thickness_mm)
            refl = inw - 2.0 * np.sum(inw * n5, axis=-1, keepdims=True) * n5
            p4, n4 = hit_conic(p5, refl, cornea.front_radius_mm, cornea.front_conic, 0.0)
            out_b = rotate_x(rotate_y(refract(refl, n4, cornea.index), beta), alpha)
            out_s = np.einsum("cij,...cj->...ci", s_axes2, out_b)
            p4_b = moved_pivot + rotate_x(rotate_y(p4 - pivot, beta), alpha)
            tgt = np.einsum("cij,...cj->...ci", s_axes2, srcs2 - p4_b)
            dist = tgt[..., 2] / out_s[..., 2]
            if np.any(dist <= 0.0):
                raise ValueError("Emerging P2 ray points away from the LED plane.")
            miss = out_s[..., :2] * dist[..., None] - tgt[..., :2]
            r4 = np.linalg.norm(p4[..., :2], axis=-1)
            r5 = np.linalg.norm(p5[..., :2], axis=-1)
            return miss, (r4 <= cornea.clear_radius_mm) & (r5 <= cornea.clear_radius_mm)

        h = 1e-6
        converged = False
        for _ in range(15):
            miss, p2_vis = p2_miss(slopes)
            if np.max(np.linalg.norm(miss, axis=-1)) < 1e-11:
                converged = True
                break
            j0 = (p2_miss(slopes + np.array([h, 0.0]))[0] - miss) / h
            j1 = (p2_miss(slopes + np.array([0.0, h]))[0] - miss) / h
            slopes = slopes - np.linalg.solve(np.stack((j0, j1), axis=-1), miss[..., None])[..., 0]
        if not converged:
            raise RuntimeError("P2 chief-ray Newton shooting did not converge.")
        p2_xy = scales2[:, None] * slopes

    return np.concatenate((p1_xy, p2_xy), axis=-2), np.concatenate((p1_vis, p2_vis), axis=-1)


def jacobian_3d(pose5, cornea: Cornea = NONZERO_CONIC):
    """Central-difference Jacobian in sensor um per [1 arcmin alpha, 1 arcmin beta, 1 um Tx, Ty, Tz]."""
    p = np.asarray(pose5, dtype=float)
    offsets = np.vstack((np.zeros(5), np.diag(FD_STEP), -np.diag(FD_STEP)))
    xy_b, vis_b = forward_3d(p[None, :] + offsets, cornea)
    delta_um = 1000.0 * (xy_b[1:6] - xy_b[6:11])
    jac = np.moveaxis(delta_um, 0, -1) * (PARAM_UNIT / (2.0 * FD_STEP))
    return xy_b[0], vis_b[0], jac


def local_5dof_gaze_rms(jac_um: np.ndarray, visible: np.ndarray, beta_deg: float, noise_nm: float = NOISE_NM) -> float:
    """Local 5-DOF 2D gaze RMS (arcmin) with Tx, Ty, Tz free at equal coordinate noise."""
    use = np.repeat(np.asarray(visible, dtype=bool), 2)
    J = jac_um.reshape(16, 5)[use]
    if J.shape[0] < 5:
        return float("nan")
    _, s, vh = np.linalg.svd(J, full_matrices=False)
    if np.sum(s > max(1e-12, 1e-8 * s[0])) < 5:
        return float("inf")
    cov = ((noise_nm * 1e-3) ** 2) * ((vh.T / (s**2)) @ vh)
    cb2 = float(np.cos(np.deg2rad(beta_deg)) ** 2)
    return float(np.sqrt(cb2 * cov[0, 0] + cov[1, 1]))


def solve_single_param_for_p1_shift(
    base_pose: np.ndarray,
    cornea: Cornea,
    param_idx: int,
    sensor_axis: int,
    target_nm: float = TARGET_P1_SHIFT_NM,
) -> tuple[float, np.ndarray]:
    """Solve via brentq for exact parameter step (arcmin or um) moving Cam 1 F1 P1 by target_nm."""
    xy0, _, jac = jacobian_3d(base_pose, cornea)
    slope_nm_per_unit = 1000.0 * jac[0, sensor_axis, param_idx]
    est = target_nm / slope_nm_per_unit
    scale = PARAM_UNIT[param_idx]

    def f(val_unit: float) -> float:
        p = base_pose.copy()
        p[param_idx] += val_unit * scale
        xy1, _ = forward_3d(p, cornea, spot_mask=np.array([True] + [False] * 7))
        return float((xy1[0, sensor_axis] - xy0[0, sensor_axis]) * 1e6 - target_nm)

    lo, hi = sorted((0.0, 1.5 * est))
    for _ in range(8):
        if f(lo) * f(hi) <= 0.0:
            break
        lo = min(lo, 2.0 * est) if est < 0 else lo
        hi = max(hi, 2.0 * est) if est > 0 else hi
        est *= 1.5
    step_unit = float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))
    p_sol = base_pose.copy()
    p_sol[param_idx] += step_unit * scale
    xy_sol, _ = forward_3d(p_sol, cornea)
    d_nm = (xy_sol - xy0) * 1e6
    return step_unit, d_nm


def run_codev_check() -> dict:
    with np.load(CODEV_FIXTURE) as data:
        poses_cv = data["poses"]
        xy_cv = data["xy_mm"]
        vis_cv = data["visible"]
    poses5 = np.column_stack((-poses_cv[:, 0], -poses_cv[:, 1], poses_cv[:, 2], poses_cv[:, 3], np.zeros(len(poses_cv))))
    xy_pred, vis_pred = forward_3d(poses5, NONZERO_CONIC)
    vis_matches = int(np.sum(vis_pred == vis_cv))
    err_nm = 1e6 * np.linalg.norm(xy_pred - xy_cv, axis=-1)
    p1_err = err_nm[:, :4][vis_cv[:, :4]]
    p2_err = err_nm[:, 4:][vis_cv[:, 4:]]
    res = {
        "rays_checked": int(vis_cv.size),
        "visibility_matches": vis_matches,
        "p1_max_nm": float(np.max(p1_err)),
        "p1_rms_nm": float(np.sqrt(np.mean(p1_err**2))),
        "p2_max_nm": float(np.max(p2_err)),
        "p2_rms_nm": float(np.sqrt(np.mean(p2_err**2))),
    }
    assert vis_matches == int(vis_cv.size), f"CODE V visibility mismatch: {res}"
    assert res["p1_max_nm"] < 0.01 and res["p2_max_nm"] < 0.01, f"CODE V error too large: {res}"
    return res


def run_experiment1_single_condition(output_dir: Path) -> list[dict]:
    """Experiment 1: Single-parameter +1000.0 nm P1 shift on Cam 1 F1 (0-conic vs non-0-conic)."""
    specs = (
        ("X", 0, "Tx", 2, "um"),
        ("X", 0, "beta", 1, "arcmin"),
        ("Y", 1, "Ty", 3, "um"),
        ("Y", 1, "Tz", 4, "um"),
        ("Y", 1, "alpha", 0, "arcmin"),
    )
    rows: list[dict] = []
    for model_name, cornea in MODELS:
        for pose_name, base in BASE_POSES:
            p2_primary_by_param: dict[str, float] = {}
            pose_rows: list[dict] = []
            for axis_name, axis_idx, param_name, param_idx, unit_name in specs:
                step, d_nm = solve_single_param_for_p1_shift(base, cornea, param_idx, axis_idx)
                p2_primary = float(d_nm[4, axis_idx])
                p2_primary_by_param[param_name] = p2_primary
                pose_rows.append({
                    "model": model_name,
                    "pose": pose_name,
                    "target_axis": axis_name,
                    "condition": param_name,
                    "input_unit": unit_name,
                    "input_step": step,
                    "cam1_f1_dP1_x_nm": float(d_nm[0, 0]),
                    "cam1_f1_dP1_y_nm": float(d_nm[0, 1]),
                    "cam1_f1_dP2_x_nm": float(d_nm[4, 0]),
                    "cam1_f1_dP2_y_nm": float(d_nm[4, 1]),
                    "cam2_f1_dP1_x_nm": float(d_nm[2, 0]),
                    "cam2_f1_dP1_y_nm": float(d_nm[2, 1]),
                    "cam2_f1_dP2_x_nm": float(d_nm[6, 0]),
                    "cam2_f1_dP2_y_nm": float(d_nm[6, 1]),
                    "p2_gap_vs_matching_rot_nm": float("nan"),
                })
            for row in pose_rows:
                cond = row["condition"]
                if cond == "Tx":
                    row["p2_gap_vs_matching_rot_nm"] = p2_primary_by_param["beta"] - p2_primary_by_param["Tx"]
                elif cond == "beta":
                    row["p2_gap_vs_matching_rot_nm"] = p2_primary_by_param["beta"] - p2_primary_by_param["Tx"]
                elif cond == "Ty":
                    row["p2_gap_vs_matching_rot_nm"] = p2_primary_by_param["alpha"] - p2_primary_by_param["Ty"]
                elif cond == "Tz":
                    row["p2_gap_vs_matching_rot_nm"] = p2_primary_by_param["alpha"] - p2_primary_by_param["Tz"]
                elif cond == "alpha":
                    row["p2_gap_vs_matching_rot_nm"] = p2_primary_by_param["alpha"] - p2_primary_by_param["Ty"]
            rows.extend(pose_rows)

    csv_path = output_dir / "single_condition_p1_1um.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_experiment2_matched_3d_translation(output_dir: Path) -> list[dict]:
    """Experiment 2: Rotation vs best-matching 3D translation (Tx, Ty, Tz) at fixed +1000.0 nm P1 shift."""
    rot_specs = (
        ("beta_X", 1, 0, "X"),
        ("alpha_Y", 0, 1, "Y"),
    )
    p1_mask = np.array([True, True, True, True, False, False, False, False])
    rows: list[dict] = []

    for model_name, cornea in MODELS:
        for pose_name, base in BASE_POSES:
            xy0, vis0, jac0 = jacobian_3d(base, cornea)
            gaze_rms_5dof = local_5dof_gaze_rms(jac0, vis0, base[1], NOISE_NM)

            for rot_label, rot_idx, axis_idx, axis_name in rot_specs:
                step_arcmin, d_rot_nm = solve_single_param_for_p1_shift(base, cornea, rot_idx, axis_idx)
                xy_rot = xy0 + d_rot_nm * 1e-6

                # 1) Best 3D translation (Tx, Ty, Tz) matching ALL 4 P1 spots simultaneously.
                def p1_resid(dT_mm):
                    cand = base.copy()
                    cand[2:5] += dT_mm
                    xy_c, _ = forward_3d(cand, cornea, spot_mask=p1_mask)
                    return ((xy_c - xy_rot[:4]) * 1e6).ravel()

                fit_p1 = least_squares(p1_resid, np.zeros(3), bounds=(-2.0, 2.0), x_scale=1e-3, ftol=1e-14, xtol=1e-14, gtol=1e-14)
                assert fit_p1.success
                cand_p1 = base.copy()
                cand_p1[2:5] += fit_p1.x
                xy_tr_p1, _ = forward_3d(cand_p1, cornea)
                d_tr_nm = (xy_tr_p1 - xy0) * 1e6

                p1_max_mismatch = float(np.max(np.abs(d_rot_nm[:4] - d_tr_nm[:4])))
                if model_name == "zero_conic":
                    assert p1_max_mismatch < 1e-3, (
                        f"Expected exact 0.00 nm P1 match for zero_conic, got {p1_max_mismatch:.4g} nm"
                    )

                p2_cam1_rot = float(d_rot_nm[4, axis_idx])
                p2_cam1_tr = float(d_tr_nm[4, axis_idx])
                p2_cam2_rot = float(d_rot_nm[6, axis_idx])
                p2_cam2_tr = float(d_tr_nm[6, axis_idx])
                p2_all4_l2_gap = float(np.linalg.norm(d_rot_nm[4:] - d_tr_nm[4:]))

                # 2) Also compute best 3D translation across all 16 coordinates for exact 16-coord SNR vs 75 nm noise.
                def all16_resid(dT_mm):
                    cand = base.copy()
                    cand[2:5] += dT_mm
                    xy_c, _ = forward_3d(cand, cornea)
                    return ((xy_c - xy_rot) * 1e6).ravel()

                fit_all = least_squares(all16_resid, fit_p1.x, bounds=(-2.0, 2.0), x_scale=1e-3, ftol=1e-14, xtol=1e-14, gtol=1e-14)
                assert fit_all.success
                full16_resid_l2 = float(np.linalg.norm(fit_all.fun))

                rows.append({
                    "model": model_name,
                    "pose": pose_name,
                    "rotation_axis": rot_label,
                    "target_axis": axis_name,
                    "rot_step_arcmin": step_arcmin,
                    "match_Tx_um": float(1000.0 * fit_p1.x[0]),
                    "match_Ty_um": float(1000.0 * fit_p1.x[1]),
                    "match_Tz_um": float(1000.0 * fit_p1.x[2]),
                    "p1_max_mismatch_nm": p1_max_mismatch,
                    "cam1_f1_dP2_rot_nm": p2_cam1_rot,
                    "cam1_f1_dP2_3dT_nm": p2_cam1_tr,
                    "cam1_f1_dP2_gap_nm": p2_cam1_rot - p2_cam1_tr,
                    "cam2_f1_dP2_rot_nm": p2_cam2_rot,
                    "cam2_f1_dP2_3dT_nm": p2_cam2_tr,
                    "cam2_f1_dP2_gap_nm": p2_cam2_rot - p2_cam2_tr,
                    "p2_all4_l2_gap_nm": p2_all4_l2_gap,
                    "full16_resid_l2_nm": full16_resid_l2,
                    "snr_vs_75nm": full16_resid_l2 / NOISE_NM,
                    "local_5dof_gaze_rms_arcmin": gaze_rms_5dof,
                })

    csv_path = output_dir / "matched_all_p1_3d_translation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_experiment3_gaze_sweep(output_dir: Path) -> tuple[list[dict], dict]:
    """Experiment 3: Sweep -25 to +25 deg for 0-conic vs non-0-conic and save SVG plot."""
    angles = np.linspace(-25.0, 25.0, 51)
    rows: list[dict] = []
    plot_data: dict[str, dict] = {}

    for model_name, cornea in MODELS:
        plot_data[model_name] = {
            "angles": angles,
            "beta_p2x_rot": np.full_like(angles, np.nan),
            "beta_p2x_tx": np.full_like(angles, np.nan),
            "beta_p2_l2_gap": np.full_like(angles, np.nan),
            "alpha_p2_l2_gap": np.full_like(angles, np.nan),
            "beta_gaze_rms": np.full_like(angles, np.nan),
            "alpha_gaze_rms": np.full_like(angles, np.nan),
        }

        for sweep_axis, rot_idx in (("beta", 1), ("alpha", 0)):
            for i, ang in enumerate(angles):
                pose = np.zeros(5, dtype=float)
                pose[rot_idx] = ang
                _, vis, jac = jacobian_3d(pose, cornea)  # (8, 2, 5) in um per unit
                gaze_rms = local_5dof_gaze_rms(jac, vis, pose[1], NOISE_NM)

                vis_p1 = vis[:4]
                vis_p2 = vis[4:]
                use_p1 = np.repeat(vis_p1, 2)
                use_p2 = np.repeat(vis_p2, 2)

                # Local sensitivity columns in nm per unit
                j_p1_rot = 1000.0 * jac[:4, :, rot_idx].reshape(8)[use_p1]
                j_p2_rot = 1000.0 * jac[4:, :, rot_idx].reshape(8)[use_p2]
                j_p1_T = 1000.0 * jac[:4, :, 2:5].reshape(8, 3)[use_p1]
                j_p2_T = 1000.0 * jac[4:, :, 2:5].reshape(8, 3)[use_p2]

                # Normalize rotation step so RMS across visible P1 coordinates = 1000.0 nm (always non-singular).
                p1_rms_per_unit = float(np.sqrt(np.mean(j_p1_rot**2))) if len(j_p1_rot) else np.nan
                p2_l2_gap_rms_norm = float("nan")
                p2_rms_gap_rms_norm = float("nan")
                if np.isfinite(p1_rms_per_unit) and p1_rms_per_unit > 1e-6 and len(j_p1_rot) >= 3 and len(j_p2_rot) >= 2:
                    step_rms = TARGET_P1_SHIFT_NM / p1_rms_per_unit
                    d_p1_rot = step_rms * j_p1_rot
                    d_p2_rot = step_rms * j_p2_rot
                    dT_match = np.linalg.lstsq(j_p1_T, d_p1_rot, rcond=None)[0]
                    d_p2_tr = j_p2_T @ dT_match
                    diff_p2 = d_p2_rot - d_p2_tr
                    p2_l2_gap_rms_norm = float(np.linalg.norm(diff_p2))
                    p2_rms_gap_rms_norm = float(np.sqrt(np.mean(diff_p2**2)))

                cam1_f1_p2x_rot = float("nan")
                cam1_f1_p2x_tx = float("nan")
                if sweep_axis == "beta" and vis[0] and vis[4]:
                    s_p1x_rot = 1000.0 * jac[0, 0, 1]
                    s_p1x_tx = 1000.0 * jac[0, 0, 2]
                    if abs(s_p1x_rot) > 1.0 and abs(s_p1x_tx) > 1.0:
                        cam1_f1_p2x_rot = float((TARGET_P1_SHIFT_NM / s_p1x_rot) * 1000.0 * jac[4, 0, 1])
                        cam1_f1_p2x_tx = float((TARGET_P1_SHIFT_NM / s_p1x_tx) * 1000.0 * jac[4, 0, 2])
                    plot_data[model_name]["beta_p2x_rot"][i] = cam1_f1_p2x_rot
                    plot_data[model_name]["beta_p2x_tx"][i] = cam1_f1_p2x_tx
                    plot_data[model_name]["beta_p2_l2_gap"][i] = p2_l2_gap_rms_norm
                    plot_data[model_name]["beta_gaze_rms"][i] = gaze_rms
                elif sweep_axis == "alpha":
                    plot_data[model_name]["alpha_p2_l2_gap"][i] = p2_l2_gap_rms_norm
                    plot_data[model_name]["alpha_gaze_rms"][i] = gaze_rms

                rows.append({
                    "model": model_name,
                    "sweep_axis": sweep_axis,
                    "angle_deg": float(ang),
                    "visible_p1": int(vis_p1.sum()),
                    "visible_p2": int(vis_p2.sum()),
                    "cam1_f1_p2x_for_1um_p1x_beta_nm": cam1_f1_p2x_rot,
                    "cam1_f1_p2x_for_1um_p1x_Tx_nm": cam1_f1_p2x_tx,
                    "cam1_f1_p2x_gap_nm": cam1_f1_p2x_rot - cam1_f1_p2x_tx,
                    "all_p2_l2_gap_for_1um_p1_rms_nm": p2_l2_gap_rms_norm,
                    "all_p2_rms_gap_for_1um_p1_rms_nm": p2_rms_gap_rms_norm,
                    "local_5dof_gaze_rms_arcmin": gaze_rms,
                })

    csv_path = output_dir / "gaze_sweep_p1_1um.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Generate 2-panel SVG figure comparing 0-conic (dashed) vs non-0-conic (solid).
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    c_rot, c_tr, c_alpha = "#0072B2", "#D55E00", "#009E73"
    for model_name, ls, lbl_suffix in (("nonzero_conic", "-", "non-0 conic"), ("zero_conic", "--", "0 conic")):
        d = plot_data[model_name]
        ax1.plot(d["angles"], d["beta_p2x_rot"], color=c_rot, ls=ls, lw=2.0, label=f"beta rotation ({lbl_suffix})")
        ax1.plot(d["angles"], d["beta_p2x_tx"], color=c_tr, ls=ls, lw=2.0, label=f"Tx translation ({lbl_suffix})")
        ax2.plot(d["angles"], d["beta_p2_l2_gap"], color=c_rot, ls=ls, lw=2.0, label=f"beta vs 3D T ({lbl_suffix})")
        ax2.plot(d["angles"], d["alpha_p2_l2_gap"], color=c_alpha, ls=ls, lw=2.0, label=f"alpha vs 3D T ({lbl_suffix})")

    ax1.axhline(1000.0, color="#666666", ls=":", lw=1.1, label="P1 shift = 1000 nm")
    ax1.set(
        title="Cam 1 F1: P2 X shift when P1 X shifts +1000 nm",
        xlabel="Horizontal eye rotation beta (deg)",
        ylabel="Corresponding P2 X shift (nm)",
        xlim=(-25, 25),
    )
    ax1.grid(color="#DCDCDC", lw=0.7)
    ax1.legend(fontsize=8.2, loc="best")

    ax2.axhline(NOISE_NM, color="#333333", ls=":", lw=1.2, label="75 nm coordinate noise")
    ax2.set(
        title="All visible P2 gap when 3D T matches 1000 nm RMS P1",
        xlabel="Eye rotation angle (deg)",
        ylabel="||dP2(rot) - dP2(3D T)||_2 (nm)",
        xlim=(-25, 25),
        ylim=(0, None),
    )
    ax2.grid(color="#DCDCDC", lw=0.7)
    ax2.legend(fontsize=8.2, loc="best")

    fig.suptitle("Matched 1 um P1 shift: P2 separation for 0-conic vs non-0-conic eye models", fontweight="bold")
    svg_path = output_dir / "p2_shift_per_1um_p1.svg"
    fig.savefig(svg_path, format="svg")
    plt.close(fig)

    # Compact sweep summary stats
    sweep_summary = {}
    for model_name in ("zero_conic", "nonzero_conic"):
        d = plot_data[model_name]
        gap_x = d["beta_p2x_rot"] - d["beta_p2x_tx"]
        sweep_summary[model_name] = {
            "beta_cam1_p2x_gap_min_nm": float(np.nanmin(gap_x)),
            "beta_cam1_p2x_gap_max_nm": float(np.nanmax(gap_x)),
            "beta_all_p2_l2_gap_min_nm": float(np.nanmin(d["beta_p2_l2_gap"])),
            "beta_all_p2_l2_gap_max_nm": float(np.nanmax(d["beta_p2_l2_gap"])),
            "alpha_all_p2_l2_gap_min_nm": float(np.nanmin(d["alpha_p2_l2_gap"])),
            "alpha_all_p2_l2_gap_max_nm": float(np.nanmax(d["alpha_p2_l2_gap"])),
            "beta_5dof_gaze_rms_range_arcmin": [float(np.nanmin(d["beta_gaze_rms"])), float(np.nanmax(d["beta_gaze_rms"]))],
            "alpha_5dof_gaze_rms_range_arcmin": [float(np.nanmin(d["alpha_gaze_rms"])), float(np.nanmax(d["alpha_gaze_rms"]))],
        }
    return rows, sweep_summary


def main():
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in (
        "geometry_ablation.csv",
        "tz_vibration_bias_4dof_vs_5dof.csv",
        "blind_5dof_monte_carlo.csv",
        "noise_sensitivity_sweep.csv",
    ):
        stale_path = OUTPUT_DIR / stale
        if stale_path.exists():
            stale_path.unlink()

    print("Validating 3D rigid-body forward raytracer against 40 held-out CODE V poses...", flush=True)
    codev = run_codev_check()
    print(
        f"  PASS: {codev['visibility_matches']}/{codev['rays_checked']} visible match, "
        f"P1 max {codev['p1_max_nm']:.5f} nm, P2 max {codev['p2_max_nm']:.5f} nm",
        flush=True,
    )

    print("\nExperiment 1: Single-condition +1000.0 nm P1 shift on Cam 1 F1 (0-conic vs non-0-conic)", flush=True)
    exp1 = run_experiment1_single_condition(OUTPUT_DIR)
    print("\nCalibrated eye neutral-pose +1.0000 um Cam 1 P1 shift table (um, Field 1):", flush=True)
    for row in exp1:
        if row["model"] == "nonzero_conic" and row["pose"] == "neutral":
            ax = "x" if row["target_axis"] == "X" else "y"
            c1_p1 = row[f"cam1_f1_dP1_{ax}_nm"] / 1000.0
            c1_p2 = row[f"cam1_f1_dP2_{ax}_nm"] / 1000.0
            c2_p1 = row[f"cam2_f1_dP1_{ax}_nm"] / 1000.0
            c2_p2 = row[f"cam2_f1_dP2_{ax}_nm"] / 1000.0
            print(
                f"  {row['condition']:5s} ({row['target_axis']}) | input={row['input_step']:+8.4f} {row['input_unit']:6s} | "
                f"Cam1 P1={c1_p1:+7.4f} P2={c1_p2:+7.4f} um | Cam2 P1={c2_p1:+7.4f} P2={c2_p2:+7.4f} um",
                flush=True,
            )
    print("\n0-conic vs non-0-conic neutral-pose summary (nm):", flush=True)
    for row in exp1:
        if row["pose"] == "neutral":
            print(
                f"  {row['model']:13s} | {row['target_axis']} | {row['condition']:5s}={row['input_step']:+7.3f} {row['input_unit']:6s} | "
                f"Cam1 P1=({row['cam1_f1_dP1_x_nm']:+7.1f},{row['cam1_f1_dP1_y_nm']:+7.1f}) "
                f"P2=({row['cam1_f1_dP2_x_nm']:+7.1f},{row['cam1_f1_dP2_y_nm']:+7.1f}) | "
                f"Cam2 P2=({row['cam2_f1_dP2_x_nm']:+7.1f},{row['cam2_f1_dP2_y_nm']:+7.1f}) | gap={row['p2_gap_vs_matching_rot_nm']:+6.1f} nm",
                flush=True,
            )

    print("\nExperiment 2: Rotation vs best-matching 3D translation (Tx, Ty, Tz) at +1000.0 nm P1 shift", flush=True)
    exp2 = run_experiment2_matched_3d_translation(OUTPUT_DIR)
    for row in exp2:
        print(
            f"  {row['model']:13s} | {row['pose']:8s} | {row['rotation_axis']:7s} ({row['rot_step_arcmin']:+6.3f}') | "
            f"3D T=({row['match_Tx_um']:+6.2f},{row['match_Ty_um']:+6.2f},{row['match_Tz_um']:+5.2f}) um | "
            f"max|dP1|={row['p1_max_mismatch_nm']:5.2f} nm | "
            f"Cam1 P2: rot={row['cam1_f1_dP2_rot_nm']:+7.1f} vs T={row['cam1_f1_dP2_3dT_nm']:+7.1f} (gap={row['cam1_f1_dP2_gap_nm']:+6.1f} nm) | "
            f"||dP2||={row['p2_all4_l2_gap_nm']:6.1f} nm | 5DOF={row['local_5dof_gaze_rms_arcmin']:.3f}'",
            flush=True,
        )

    print("\nExperiment 3: Sweeping -25 to +25 deg and writing SVG figure...", flush=True)
    _, sweep_summary = run_experiment3_gaze_sweep(OUTPUT_DIR)
    for model_name, stats in sweep_summary.items():
        print(
            f"  {model_name:13s} | beta Cam1 P2 X gap: {stats['beta_cam1_p2x_gap_min_nm']:.1f}..{stats['beta_cam1_p2x_gap_max_nm']:.1f} nm | "
            f"beta 4-spot ||dP2||: {stats['beta_all_p2_l2_gap_min_nm']:.1f}..{stats['beta_all_p2_l2_gap_max_nm']:.1f} nm | "
            f"alpha 4-spot ||dP2||: {stats['alpha_all_p2_l2_gap_min_nm']:.1f}..{stats['alpha_all_p2_l2_gap_max_nm']:.1f} nm",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "elapsed_seconds": elapsed,
        "codev_validation": codev,
        "experiment1_neutral_rows": [r for r in exp1 if r["pose"] == "neutral"],
        "experiment2_matched_3d_translation": exp2,
        "experiment3_gaze_sweep_summary": sweep_summary,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.2f} s. Outputs written to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
