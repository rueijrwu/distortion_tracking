"""Trace a small radius-only geometry calibration and validation set."""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

from p2_finite_raytrace import LENS, ROOT, run_macro
from p2_finite_normal_xyde_raytrace import read_pickle, write_pickle


OUTPUT = ROOT / "data/p2_raytrace/p2_finite_quadratic_geometry_rays.pkl"
RUN_ROOT = ROOT / "runs"
RADIUS_TRAIN_MM = (7.50, 7.77, 8.30)
RADIUS_HOLDOUT_MM = (7.64, 8.00)
PIVOT_MM = 13.8
CONIC = -0.15
GAZE_AXIS_DEG = np.linspace(-25.0, 25.0, 9)
SHIFT_AXIS_MM = np.array([-1.0, 0.0, 1.0])
SHIFTS_MM = np.array([(x, y) for x in SHIFT_AXIS_MM for y in SHIFT_AXIS_MM])
EVAL_SHIFT_MM = np.array([(-0.72, 0.44), (0.37, -0.63), (-0.46, -0.78), (0.83, 0.57)])
EVAL_ANGLE_DEG = np.array(
    [(a, b) for a in (-25.0, -12.5, 0.0, 12.5, 25.0)
     for b in (-25.0, -12.5, 0.0, 12.5, 25.0)]
    + [(-21.875, 9.375), (-9.375, -15.625), (3.125, 21.875),
       (15.625, -3.125), (21.875, 15.625)], dtype=np.float64)
EVAL_POSES = np.array(
    [(x, y, a, b) for a, b in EVAL_ANGLE_DEG for x, y in EVAL_SHIFT_MM], dtype=np.float64
)
GEOMETRIES_MM = np.array([(r, PIVOT_MM) for r in RADIUS_TRAIN_MM]
                         + [(r, PIVOT_MM) for r in RADIUS_HOLDOUT_MM], dtype=np.float64)
TRAIN_GEOMETRY = np.array([True] * len(RADIUS_TRAIN_MM) + [False] * len(RADIUS_HOLDOUT_MM))
STOP_TOLERANCE_MM = 1e-6
READBACK_TOLERANCE = 1e-9
N_CHANNELS = 4  # Z1..Z4, F1; P11/P12/P21/P22


def _measurement_lines(zoom: int, kind_expr: str, geom_expr: str, id_expr: str,
                       ai_expr: str, bi_expr: str, ade_expr: str, bde_expr: str,
                       initialize: bool = False) -> list[str]:
    """Emit one status/stop-checked F1 trace and its 21-column row."""
    ray, aim = f"R1 F1 Z{zoom}", f"W1 Z{zoom} F1"
    lines = ["^status == 999", "^ok == 0", "^ix == 0", "^iy == 0",
             "^dx == 0", "^dy == 0", "^rho == 0"]
    if initialize:
        lines += [f"RSI {ray}"]
    else:
        lines += ["IF ^pathok = 1", f"CRA {aim} 0 0 ^sx ^sy", f"RSI {ray}"]
    lines += ["^status == (RER)", "IF ^status = 0",
              f"^dx == (x {ray} s9)", f"^dy == (y {ray} s9)",
              "^rho == SQRT(^dx*^dx + ^dy*^dy)",
              f"^ix == (x {ray} si)", f"^iy == (y {ray} si)",
              f"^sx == (x {ray} s1)", f"^sy == (y {ray} s1)",
              "IF ^rho <= 1e-6", "^ok == 1", "ELSE", "^pathok == 0", "END IF",
              "ELSE", "^pathok == 0", "END IF"]
    if not initialize:
        lines += [f"DEL CRA {aim}", "END IF"]
    lines += [
        "^rx == (xde s\"RC\")", "^ry == (yde s\"RC\")",
        "^ra == (ade s\"RC\")", "^rb == (bde s\"RC\")",
        'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 21)
        + f'" {kind_expr} {geom_expr} {id_expr} {ai_expr} {bi_expr} {zoom} 1'
        + ' ^rx ^ry ^ra ^rb ^status ^ok ^pathok ^ix ^iy ^sx ^sy ^dx ^dy ^rho',
    ]
    return lines


def make_macro(rows: Path, geometry_rows: Path) -> str:
    """Build one MacroPLUS bulk run with continued seeds and explicit checks."""
    lines = [
        "LCL NUM ^g ^s ^z ^rad ^depth ^neg ^train ^geomok ^err ^sg",
        "LCL NUM ^kind ^id ^ai ^bi ^status ^ok ^pathok ^rho ^dx ^dy ^ix ^iy ^sx ^sy ^csx ^csy ^rsx ^rsy",
        "LCL NUM ^xsh ^ysh ^ade ^bde ^dir ^h ^j ^t ^step ^nstep ^ea ^eb ^rx ^ry ^ra ^rb",
        "LCL NUM ^r4 ^k4 ^r5 ^k5 ^t2 ^t3 ^src ^cam",
        f'OPE NEW U^1 "{rows}"',
        f'OPE NEW U^2 "{geometry_rows}"',
        "OUT N",
        f"FOR ^g 0 {len(GEOMETRIES_MM) - 1} 1",
    ]
    for gi, (radius, pivot) in enumerate(GEOMETRIES_MM):
        lines += [f"IF ^g = {gi}", f"^rad == {radius:.12g}", f"^depth == {pivot:.12g}",
                  f"^train == {1 if TRAIN_GEOMETRY[gi] else 0}", "END IF"]
    lines += ["RDY S4 ^rad", f"K S4 {CONIC:.12g}", "THI S2 ^depth", "^neg == -^depth", "THI S3 ^neg",
              "^geomok == 1"]
    # Record and check the intended S4/S5 geometry in every zoom before tracing.
    for zoom in range(1, 5):
        lines += [f"^r4 == (rdy s4 z{zoom})", f"^k4 == (k s4 z{zoom})",
                  f"^r5 == (rdy s5 z{zoom})", f"^k5 == (k s5 z{zoom})",
                  f"^t2 == (thi s2 z{zoom})", f"^t3 == (thi s3 z{zoom})",
                  f"^src == (ade s1 z{zoom})", f"^cam == (ade s8 z{zoom})"]
        s5_radius = "^rad" if zoom <= 2 else "6.4"
        s5_conic = f"{CONIC:.12g}" if zoom <= 2 else "-0.275"
        for variable, expected in (("^r4", "^rad"), ("^r5", s5_radius),
                                   ("^k4", f"{CONIC:.12g}"), ("^k5", s5_conic),
                                   ("^t2", "^depth"), ("^t3", "^neg")):
            lines += [f"^err == {variable} - ({expected})",
                      "IF ^err > 1e-9", "^geomok == 0", "END IF",
                      "IF ^err < -1e-9", "^geomok == 0", "END IF"]
        lines.append(
            'WRI U^2 Q"' + " ".join(["'3e.22e'"] * 12)
            + f'" ^g {zoom} ^rad ^depth ^r4 ^k4 ^t2 ^t3 ^r5 ^k5 ^src ^cam'
        )
    lines += ["IF ^geomok = 0", "CLO U^1", "CLO U^2", "OUT Y", "RTN", "END IF"]

    # Calibration: for each shift and channel, seed at neutral, follow ADE
    # branches from zero, and sweep BDE out from each ADE row's neutral seed.
    lines += ["FOR ^s 0 8 1"]
    for si, (x, y) in enumerate(SHIFTS_MM):
        lines += [f"IF ^s = {si}", f"^xsh == {x:.12g}", f"^ysh == {y:.12g}", "END IF"]
    lines += ['XDE S"RC" ^xsh', 'YDE S"RC" ^ysh', 'ADE S"RC" 0', 'BDE S"RC" 0']
    for zoom in range(1, 5):
        lines += ['ADE S"RC" 0', 'BDE S"RC" 0', "^pathok == 1", "^sx == 0", "^sy == 0"]
        lines += _measurement_lines(zoom, "0", "^g", "^s", "4", "4", "0", "0", initialize=True)
        lines += ["^csx == ^sx", "^csy == ^sy"]
        # ADE=0 row, BDE=0 already recorded; trace BDE +/- nodes.
        lines += ["FOR ^dir -1 1 2", "^sx == ^csx", "^sy == ^csy", "FOR ^j 1 4 1",
                  "^ai == 4", "^bi == 4 + ^dir*^j", 'ADE S"RC" 0', 'BDE S"RC" (^dir*^j*6.25)']
        lines += _measurement_lines(zoom, "0", "^g", "^s", "^ai", "^bi", "0", "(^dir*^j*6.25)")
        lines += ["END FOR", "END FOR", "FOR ^sg -1 1 2", "^sx == ^csx", "^sy == ^csy",
                  "FOR ^h 1 4 1", 'ADE S"RC" (^sg*^h*6.25)', 'BDE S"RC" 0']
        lines += ["^ai == 4 + ^sg*^h"]
        lines += _measurement_lines(zoom, "0", "^g", "^s", "^ai", "4", "(^sg*^h*6.25)", "0")
        lines += ["^rsx == ^sx", "^rsy == ^sy", "FOR ^dir -1 1 2", "^sx == ^rsx", "^sy == ^rsy",
                  "FOR ^j 1 4 1", "^ai == 4 + ^sg*^h", "^bi == 4 + ^dir*^j",
                  'ADE S"RC" (^sg*^h*6.25)', 'BDE S"RC" (^dir*^j*6.25)']
        lines += _measurement_lines(zoom, "0", "^g", "^s", "^ai", "^bi",
                                    "(^sg*^h*6.25)", "(^dir*^j*6.25)")
        lines += ["END FOR", "^sx == ^rsx", "^sy == ^rsy", "END FOR", "END FOR", "END FOR"]
    lines += ["END FOR"]  # shift loop

    # Evaluate the identical 120-pose table at every geometry. Each requested
    # pose is approached from the same-translation neutral S1 seed on a straight
    # ADE/BDE path with <=3.125-degree intervals.
    lines += ["FOR ^t 0 119 1"]
    for ti, pose in enumerate(EVAL_POSES):
        x, y, ade, bde = pose
        nstep = max(1, int(np.ceil(max(abs(ade), abs(bde)) / 3.125)))
        lines += [f"IF ^t = {ti}", f"^xsh == {x:.12g}", f"^ysh == {y:.12g}",
                  f"^ea == {ade:.12g}", f"^eb == {bde:.12g}", f"^nstep == {nstep}", "END IF"]
    lines += ['XDE S"RC" ^xsh', 'YDE S"RC" ^ysh', 'ADE S"RC" 0', 'BDE S"RC" 0']
    for zoom in range(1, 5):
        lines += ['ADE S"RC" 0', 'BDE S"RC" 0', "^pathok == 1", "^sx == 0", "^sy == 0"]
        # Seed from neutral ray at this exact translation.
        lines += [f"RSI R1 F1 Z{zoom}", "^status == (RER)", "^ok == 0", "^dx == 0", "^dy == 0", "^rho == 0",
                  "IF ^status = 0", f"^dx == (x R1 F1 Z{zoom} S9)", f"^dy == (y R1 F1 Z{zoom} S9)",
                  "^rho == SQRT(^dx*^dx + ^dy*^dy)", "IF ^rho <= 1e-6",
                  f"^sx == (x R1 F1 Z{zoom} S1)", f"^sy == (y R1 F1 Z{zoom} S1)", "^ok == 1",
                  "ELSE", "^pathok == 0", "END IF", "ELSE", "^pathok == 0", "END IF",
                  "^csx == ^sx", "^csy == ^sy", "^sx == ^csx", "^sy == ^csy", "^ix == 0", "^iy == 0",
                  "^status == 999", "^ok == 0", "FOR ^step 1 ^nstep 1", "IF ^pathok = 1",
                  "^ade == ^ea*^step/^nstep", "^bde == ^eb*^step/^nstep",
                  'ADE S"RC" ^ade', 'BDE S"RC" ^bde', f"CRA W1 Z{zoom} F1 0 0 ^sx ^sy",
                  f"RSI R1 F1 Z{zoom}", "^status == (RER)", "^ok == 0",
                  "IF ^status = 0", f"^dx == (x R1 F1 Z{zoom} S9)", f"^dy == (y R1 F1 Z{zoom} S9)",
                  "^rho == SQRT(^dx*^dx + ^dy*^dy)", "IF ^rho <= 1e-6",
                  f"^ix == (x R1 F1 Z{zoom} SI)", f"^iy == (y R1 F1 Z{zoom} SI)",
                  f"^sx == (x R1 F1 Z{zoom} S1)", f"^sy == (y R1 F1 Z{zoom} S1)", "^ok == 1",
                  "ELSE", "^pathok == 0", "END IF", "ELSE", "^pathok == 0", "END IF",
                  f"DEL CRA W1 Z{zoom} F1", "END IF", "END FOR",
                  "^kind == 1", "^ai == -1", "^bi == -1", "^id == ^t",
                  f"^z == {zoom}", "^rx == (xde s\"RC\")", "^ry == (yde s\"RC\")",
                  "^ra == (ade s\"RC\")", "^rb == (bde s\"RC\")",
                  'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 21)
                  + f'" ^kind ^g ^id ^ai ^bi {zoom} 1 ^rx ^ry ^ra ^rb ^status ^ok ^pathok ^ix ^iy ^sx ^sy ^dx ^dy ^rho']
    lines += ["END FOR", "END FOR", "CLO U^1", "CLO U^2", "OUT Y", "RTN", ""]
    return "\n".join(lines)


def _validate_and_unpack(rows_path: Path, geometry_path: Path, lens_hash: str) -> dict:
    table = np.loadtxt(rows_path, ndmin=2)
    geom_table = np.loadtxt(geometry_path, ndmin=2)
    ncal = len(GEOMETRIES_MM) * len(SHIFTS_MM) * len(GAZE_AXIS_DEG) ** 2 * N_CHANNELS
    neval = len(GEOMETRIES_MM) * len(EVAL_POSES) * N_CHANNELS
    if table.shape != (ncal + neval, 21) or not np.isfinite(table).all():
        raise ValueError(f"Trace output incomplete or nonfinite: {table.shape}, expected {(ncal+neval,21)}")
    if geom_table.shape != (len(GEOMETRIES_MM) * N_CHANNELS, 12) or not np.isfinite(geom_table).all():
        raise ValueError(f"Geometry readback table incomplete: {geom_table.shape}")
    for row in geom_table:
        g, z = map(int, row[:2])
        r, pivot = GEOMETRIES_MM[g]
        expected = np.array([r, CONIC, pivot, -pivot,
                             r if z <= 2 else 6.4,
                             CONIC if z <= 2 else -0.275])
        if (np.max(np.abs(row[2:4] - np.array([r, pivot])) > READBACK_TOLERANCE)
                or np.max(np.abs(row[4:10] - expected)) > READBACK_TOLERANCE):
            raise ValueError(f"Geometry readback mismatch at geometry {g}, zoom {z}: {row}")

    cal_shape = (len(GEOMETRIES_MM), 9, 9, len(SHIFTS_MM), N_CHANNELS)
    cal_xy = np.full(cal_shape + (2,), np.nan)
    cal_rer = np.full(cal_shape, 999, dtype=np.int32)
    cal_pathok = np.zeros(cal_shape, dtype=np.int8)
    cal_stop = np.full(cal_shape, np.nan)
    eval_xy = np.full((len(GEOMETRIES_MM), len(EVAL_POSES), N_CHANNELS, 2), np.nan)
    eval_rer = np.full((len(GEOMETRIES_MM), len(EVAL_POSES), N_CHANNELS), 999, dtype=np.int32)
    eval_pathok = np.zeros_like(eval_rer, dtype=np.int8)
    eval_stop = np.full(eval_rer.shape, np.nan)
    seen = np.zeros(table.shape[0], dtype=bool)
    max_readback_error = 0.0
    for row_i, row in enumerate(table):
        kind, g, idx, ai, bi, z, field = map(int, row[:7])
        if not (0 <= g < len(GEOMETRIES_MM) and 1 <= z <= N_CHANNELS and field == 1):
            raise ValueError(f"Invalid record indices: {row[:7]}")
        actual_pose = row[7:11]
        status, ok, pathok = map(int, row[11:14])
        ix, iy, sx, sy, dx, dy, rho = row[14:21]
        if kind == 0:
            if not (0 <= idx < len(SHIFTS_MM) and 0 <= ai < 9 and 0 <= bi < 9):
                raise ValueError(f"Invalid calibration indices: {row[:7]}")
            expected_pose = (*SHIFTS_MM[idx], GAZE_AXIS_DEG[ai], GAZE_AXIS_DEG[bi])
            loc = (g, ai, bi, idx, z-1)
            if cal_rer[loc] != 999:
                raise ValueError(f"Duplicate calibration record: {loc}")
            cal_xy[loc] = (ix, iy); cal_rer[loc] = status; cal_pathok[loc] = pathok; cal_stop[loc] = rho
        elif kind == 1:
            if not (0 <= idx < len(EVAL_POSES) and ai == -1 and bi == -1):
                raise ValueError(f"Invalid evaluation indices: {row[:7]}")
            expected_pose = EVAL_POSES[idx]
            loc = (g, idx, z-1)
            if eval_rer[loc] != 999:
                raise ValueError(f"Duplicate evaluation record: {loc}")
            eval_xy[loc] = (ix, iy); eval_rer[loc] = status; eval_pathok[loc] = pathok; eval_stop[loc] = rho
        else:
            raise ValueError(f"Unknown row kind {kind}")
        delta = float(np.max(np.abs(actual_pose - expected_pose)))
        max_readback_error = max(max_readback_error, delta)
        if delta > READBACK_TOLERANCE:
            raise ValueError(f"Pose readback mismatch row {row_i}: {delta}")
        if status != 0 or ok != 1 or pathok != 1 or rho > STOP_TOLERANCE_MM:
            raise ValueError(f"Ray/branch/stop check failed row {row_i}: rer={status}, ok={ok}, path={pathok}, stop={rho}")
        if not np.isfinite([ix, iy, sx, sy, dx, dy, rho]).all():
            raise ValueError(f"Nonfinite ray values row {row_i}")
        seen[row_i] = True
    if not seen.all() or np.isnan(cal_xy).any() or np.isnan(eval_xy).any():
        raise ValueError("Missing calibration or evaluation rays")
    if np.any(cal_rer) or np.any(eval_rer) or not np.all(cal_pathok == 1) or not np.all(eval_pathok == 1):
        raise ValueError("Status or branch validation failed")
    if max(float(cal_stop.max()), float(eval_stop.max())) > STOP_TOLERANCE_MM:
        raise ValueError("Stop residual exceeds tolerance")

    result = {
        "geometries_mm": GEOMETRIES_MM.copy(), "train_geometry": TRAIN_GEOMETRY.copy(),
        "gaze_axis_deg": GAZE_AXIS_DEG.copy(), "shifts_mm": SHIFTS_MM.copy(),
        "cal_xy_mm": cal_xy, "cal_rer": cal_rer, "cal_branch_ok": cal_pathok,
        "cal_stop_mm": cal_stop, "eval_poses": EVAL_POSES.copy(),
        "eval_xy_mm": eval_xy, "eval_rer": eval_rer,
        "eval_branch_ok": eval_pathok, "eval_stop_mm": eval_stop,
        "geometry_readbacks": geom_table,
        "metadata": {
            "lens": LENS.relative_to(ROOT).as_posix(), "lens_sha256": lens_hash,
            "array_axes_cal": ("geometry", "ade_deg", "bde_deg", "shift", "view", "xy"),
            "view_order": ("P11", "P12", "P21", "P22"), "field": 1,
            "coordinate_order": ("x", "y"), "pivot_mm": PIVOT_MM,
            "conic_s4": CONIC, "surface_commands": ('RDY S4 R', 'K S4 -0.15', 'THI S2 L', 'THI S3 -L'),
            "calibration_angles": "full 9x9 Cartesian ADE/BDE grid",
            "calibration_shifts": "XDE-major Cartesian product of -1,0,+1 mm",
            "evaluation_order": "30 angle pairs (25 Cartesian grid then five off-grid), each with four shifts",
            "same_evaluation_poses_for_every_geometry": True,
            "trace_method": "single MacroPLUS session, CRA S1 continuation",
            "stop_surface": 9, "stop_tolerance_mm": STOP_TOLERANCE_MM,
            "pose_readback_tolerance": READBACK_TOLERANCE,
            "max_pose_readback_error": max_readback_error,
            "max_cal_stop_mm": float(cal_stop.max()), "max_eval_stop_mm": float(eval_stop.max()),
            "geometry_readback_columns": ("geometry", "zoom", "requested_radius", "requested_pivot",
                "r4", "k4", "t2", "t3", "r5", "k5", "source_ade", "camera_ade"),
        },
    }
    return result


def _compare_nominal(result: dict) -> dict[str, float]:
    baseline_path = ROOT / "data/p2_raytrace/p2_finite_four_zoom_xyde_ade_bde_3x3x51x51.pkl"
    baseline = read_pickle(baseline_path)
    i = int(np.flatnonzero(np.isclose(result["geometries_mm"][:, 0], 7.77, atol=0, rtol=0))[0])
    deltas = {}
    cal_axis_idx = np.array([0, 4, 8])
    old_axis_idx = np.array([0, 25, 50])
    for z, name in enumerate(("p11", "p12", "p21", "p22")):
        for c, coord in enumerate(("x", "y")):
            old = baseline[f"{name}_f1_{coord}_mm"]
            deltas_on_common_nodes = []
            for si, (x, y) in enumerate(SHIFTS_MM):
                xi = int(np.flatnonzero(baseline["xde_mm"] == x)[0])
                yi = int(np.flatnonzero(baseline["yde_mm"] == y)[0])
                old_slice = old[xi, yi][np.ix_(old_axis_idx, old_axis_idx)]
                new_slice = result["cal_xy_mm"][i, :, :, si, z, c][np.ix_(cal_axis_idx, cal_axis_idx)]
                deltas_on_common_nodes.append(np.max(np.abs(new_slice - old_slice)))
            delta = float(np.max(deltas_on_common_nodes))
            deltas[f"{name}_f1_{coord}"] = delta
    return deltas


def _check_no_large_adjacent_jumps(result: dict) -> dict[str, float]:
    maxima = {}
    for gi, radius in enumerate(GEOMETRIES_MM[:, 0]):
        for z, name in enumerate(("p11", "p12", "p21", "p22")):
            arr = result["cal_xy_mm"][gi, :, :, :, z]
            dade = np.linalg.norm(np.diff(arr, axis=0), axis=-1)
            dbde = np.linalg.norm(np.diff(arr, axis=1), axis=-1)
            maxima[f"R{radius:.2f}_{name}_ADE_step_mm"] = float(dade.max())
            maxima[f"R{radius:.2f}_{name}_BDE_step_mm"] = float(dbde.max())
    return maxima


def main() -> None:
    import argparse
    from p2_finite_quadratic_geometry_retry import repair_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius-only", type=float,
                        help="trace one positive radius into a separate single-eye artifact")
    args = parser.parse_args()
    global GEOMETRIES_MM, TRAIN_GEOMETRY, OUTPUT
    if args.radius_only is not None:
        if not np.isfinite(args.radius_only) or args.radius_only <= 0:
            parser.error("--radius-only must be a finite positive radius in millimeters")
        GEOMETRIES_MM = np.array([(args.radius_only, PIVOT_MM)], dtype=np.float64)
        TRAIN_GEOMETRY = np.array([bool(np.any(args.radius_only == np.asarray(RADIUS_TRAIN_MM)))],
                                  dtype=bool)
        radius_tag = format(args.radius_only, ".12g").replace(".", "p").replace("-", "m")
        OUTPUT = ROOT / f"data/p2_raytrace/p2_finite_quadratic_geometry_r{radius_tag}_rays.pkl"
        if OUTPUT.exists():
            raise FileExistsError(f"Refusing to overwrite existing subset artifact: {OUTPUT}")

    lens_hash = hashlib.sha256(LENS.read_bytes()).hexdigest()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="p2_quadratic_geometry_", dir=RUN_ROOT))
    rows, geometry_rows, macro = directory / "rays.txt", directory / "geometry.txt", directory / "geometry.seq"
    text = make_macro(rows, geometry_rows)
    macro.write_text(text, encoding="ascii")
    ray_count = (len(GEOMETRIES_MM) * len(SHIFTS_MM) * 9 * 9 * N_CHANNELS
                 + len(GEOMETRIES_MM) * len(EVAL_POSES) * N_CHANNELS)
    print(f"Tracing {len(GEOMETRIES_MM)} radii at L={PIVOT_MM:g} mm; "
          f"{ray_count:,} requested branch-checked F1 rays plus continuation", flush=True)
    print(f"Macro size {macro.stat().st_size:,} bytes; artifacts retained under {directory}", flush=True)
    run_macro(macro)
    rows_for_validation, recovery = repair_rows(rows, geometry_rows, directory, run_macro,
                                                geometries_mm=GEOMETRIES_MM)
    result = _validate_and_unpack(rows_for_validation, geometry_rows, lens_hash)
    result["metadata"]["recovery"] = recovery
    result["metadata"]["trace_method"] = (
        "single MacroPLUS session with CRA S1 continuation and explicit finite-object F1-to-stop recovery"
        if recovery.get("explicit")
        else "single MacroPLUS session, CRA S1 continuation"
    )
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Source lens changed during collection")
    deltas = _compare_nominal(result) if len(GEOMETRIES_MM) > 1 else {}
    if deltas:
        result["metadata"]["nominal_overlap_max_abs_delta_mm"] = deltas
    jumps = _check_no_large_adjacent_jumps(result)
    result["metadata"]["max_adjacent_image_steps_mm"] = jumps
    if deltas and max(deltas.values()) > 1e-6:
        raise ValueError(f"Nominal-radius overlap differs from existing joint table: {deltas}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush(); os.fsync(stream.fileno())
        saved = read_pickle(temporary)
        if saved["metadata"] != result["metadata"]:
            raise ValueError("Output pickle metadata failed round-trip")
        for key in result.keys() - {"metadata"}:
            if not np.array_equal(saved[key], result[key], equal_nan=True):
                raise ValueError(f"Output pickle array failed round-trip: {key}")
        os.replace(temporary, OUTPUT)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    checked = read_pickle(OUTPUT)
    print(f"Verified {OUTPUT}", flush=True)
    print(f"cal_xy_mm={checked['cal_xy_mm'].shape}; eval_xy_mm={checked['eval_xy_mm'].shape}; "
          f"all RER=0, branches and stops passed; max stop {max(checked['cal_stop_mm'].max(), checked['eval_stop_mm'].max()):.9g} mm", flush=True)
    print(f"Nominal overlap max deltas (mm): {deltas}", flush=True)
    print(f"Max adjacent image steps (mm): {jumps}", flush=True)


if __name__ == "__main__":
    main()
