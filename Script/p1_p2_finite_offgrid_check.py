"""Blind validation of the calibrated P1/P2 estimator at new finite-source CODE V poses."""

import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import qmc

from p1_finite_analytic_calibration import OUTPUT
from p1_finite_pose_precision import PRECISION_FIXTURE, gaze_distance_arcmin, local_precision
from p1_p2_finite_calibration import (BACK_CHANNELS, FRONT_CHANNELS, Cornea,
                                      fit_reference_eye, native_spots, pose_jacobian)
from p2_finite_native import make_tracker


ROOT = Path(__file__).resolve().parents[1]
LENS = ROOT / "Lens/p2_finite.seq"
DEFAULT_AIM_FIXTURE = ROOT / "data/p2_raytrace/p1_p2_finite_eight_zoom_offgrid_40poses.npz"
FIXTURE = DEFAULT_AIM_FIXTURE.with_name("p1_p2_finite_eight_zoom_offgrid_40poses_continued.npz")
CHANNELS = FRONT_CHANNELS + BACK_CHANNELS
ZOOM_BY_VIEW = {view: idx for idx, (view, _) in enumerate(CHANNELS, 1)}
CLEAR_RADIUS_MM = 7.0
POSE_NAMES = ("ade_deg", "bde_deg", "xde_mm", "yde_mm")
SEED = 20261208


def validation_design():
    """Space-filling poses plus both sides of four prior-model aperture transitions."""
    unit = qmc.Sobol(d=4, scramble=True, seed=SEED).random_base2(5)
    broad = qmc.scale(unit, [-25, -25, -1, -1], [25, 25, 1, 1])
    targeted = []
    for a_sign in (-1, 1):
        for b_sign in (-1, 1):
            a_abs = np.linspace(.37, 24.87, 99)
            path = np.column_stack((a_abs * a_sign, np.full_like(a_abs, 24.63 * b_sign),
                                    np.full_like(a_abs, .93 * b_sign),
                                    np.full_like(a_abs, -.94 * a_sign)))
            _, visible = native_spots(path, Cornea())
            n_front = len(FRONT_CHANNELS)
            front_count = visible[:, :n_front].sum(axis=1)
            crossing = np.flatnonzero(front_count[:-1] > front_count[1:])
            if not len(crossing):
                raise RuntimeError("No P1 aperture transition on the prescribed edge path.")
            i = crossing[0]
            targeted.extend((path[max(0, i - 2)], path[min(len(path) - 1, i + 3)]))
    poses = np.round(np.vstack((broad, targeted)), 7)
    old_gazes = np.empty((0, 2))
    if PRECISION_FIXTURE.is_file():
        with np.load(PRECISION_FIXTURE) as old:
            old_gazes = old["poses"][:, [2, 3]]
    # Both angles are fractional, so these pairs also exclude the full 1-degree grid.
    if (len(np.unique(poses[:, :2], axis=0)) != len(poses)
            or np.any(np.isclose(poses[:, :2], np.round(poses[:, :2]), atol=1e-8, rtol=0))
            or np.any(np.all(poses[:, None, :2] == old_gazes[None, :, :], axis=2))):
        raise ValueError("The validation directions must be new and distinct.")
    return poses, np.array(["spread"] * len(broad) + ["aperture"] * len(targeted))


def write_matrices(output_dir, poses, groups):
    with (output_dir / "p1_p2_joint_offgrid_design.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("pose_id", "group", *POSE_NAMES))
        for i, (p, group) in enumerate(zip(poses, groups), 1):
            writer.writerow((i, group, *p))
    _, _, jac = pose_jacobian(np.zeros(4), Cornea())
    with (output_dir / "p1_p2_joint_neutral_sensitivity.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("view", "field", "sensor_axis", "um_per_ade_arcmin", "um_per_bde_arcmin",
                         "um_per_xde_um", "um_per_yde_um"))
        for (view, field), spot in zip(CHANNELS, jac):
            for axis, row in zip(("X", "Y"), spot):
                writer.writerow((view, field, axis, *row))


def make_trace_macro(poses, rows, *, continue_from_neutral=False):
    """Trace every zoom and field, using stop-centered continuation from neutral when requested."""
    lines = ["LCL NUM ^i ^ta ^tb ^tx ^ty ^pa ^pb ^px ^py ^ca ^cb ^cx ^cy",
             "LCL NUM ^r ^bad ^retry ^k ^dx ^dy ^q ^u ^v ^x4 ^y4 ^x5 ^y5 ^sx ^sy ^has",
             f'OPE NEW U^1 "{rows}"', "OUT N", f"FOR ^i 1 {len(poses)} 1"]
    for i, (a, b, x, y) in enumerate(poses, 1):
        lines += [f"IF ^i = {i}", f"^ta == {a:.7f}", f"^tb == {b:.7f}",
                  f"^tx == {x:.7f}", f"^ty == {y:.7f}", "END IF"]
    def move(a, b, x, y):
        return [f'XDE S"RC" {x}', f'YDE S"RC" {y}', f'ADE S"RC" {a}', f'BDE S"RC" {b}']

    lines += move("^ta", "^tb", "^tx", "^ty")
    write = 'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 11) + '" '
    for view, field in CHANNELS:
        z = ZOOM_BY_VIEW[view]
        ray = f"r1 f{field} z{z}"
        aim = f"W1 Z{z} F{field}"
        trace = [f"RSI {ray}", "^r == (RER)", "^bad == 1", "^dx == 0", "^dy == 0",
                 "IF ^r = 0", f"^dx == (x {ray} s9)", f"^dy == (y {ray} s9)",
                 "^q == ^dx*^dx + ^dy*^dy", "IF ^q > 1e-12", "^bad == 1", "ELSE",
                 "^bad == 0", f"^sx == (x {ray} s1)", f"^sy == (y {ray} s1)",
                 "END IF", "END IF"]
        first = ["^bad == 1"] if continue_from_neutral else [*trace]
        lines += ["^retry == 0", "^has == 0", "^sx == 0", "^sy == 0", *first,
                  "IF ^bad = 1", "^retry == 1", "^has == 0", "^sx == 0", "^sy == 0", "FOR ^k 0 8 1",
                  "^ca == ^ta*^k/8", "^cb == ^tb*^k/8", "^cx == ^tx*^k/8", "^cy == ^ty*^k/8",
                  *move("^ca", "^cb", "^cx", "^cy"),
                  "IF ^has = 1", f"CRA {aim} 0 0 ^sx ^sy", "END IF",
                  *trace,
                  "IF ^has = 1", f"DEL CRA {aim}", "END IF",
                  "IF ^bad = 0", "^has == 1", "END IF",
                  "END FOR", "END IF", "^u == 0", "^v == 0", "^x4 == 0", "^y4 == 0",
                  "^x5 == 0", "^y5 == 0", "IF ^bad = 0", f"^u == (x {ray} si)",
                  f"^v == (y {ray} si)", f"^x4 == (x {ray} s4)", f"^y4 == (y {ray} s4)",
                  f"^x5 == (x {ray} s5)", f"^y5 == (y {ray} s5)", "END IF",
                  '^pa == (ade s"RC")', '^pb == (bde s"RC")',
                  '^px == (xde s"RC")', '^py == (yde s"RC")',
                  write + f"^i {z} {field} ^pa ^pb ^px ^py ^r ^dx ^dy ^retry",
                  write + f"^i {z} {field} ^u ^v ^x4 ^y4 ^x5 ^y5 ^sx ^sy"]
    return "\n".join(lines + ["END FOR", "CLO U^1", "OUT Y", "RTN", ""])


def acquire(poses, groups, destination, *, continue_from_neutral=False, scratch=None):
    from p2_finite_raytrace import run_macro

    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / "runs/p2_joint" if scratch is None else scratch
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        rows = Path(directory) / "r.txt"
        macro = Path(directory) / "offgrid.seq"
        macro.write_text(make_trace_macro(poses, rows, continue_from_neutral=continue_from_neutral),
                         encoding="ascii")
        run_macro(macro)
        data = np.loadtxt(rows).reshape(len(poses), len(CHANNELS), 2, 11)
    h, rays = data[:, :, 0], data[:, :, 1]
    expected = np.array([[(i, ZOOM_BY_VIEW[v], f) for v, f in CHANNELS]
                         for i in range(1, len(poses) + 1)])
    if not np.array_equal(h[:, :, :3], expected) or not np.array_equal(rays[:, :, :3], expected):
        raise ValueError("Incomplete or out-of-order CODE V channel IDs.")
    if not np.allclose(h[:, :, 3:7], poses[:, None, :], atol=3e-7, rtol=0):
        raise ValueError("CODE V pose readbacks differ from the requested pose matrix.")
    rer = h[:, :, 7].astype(int)
    stop_xy = h[:, :, 8:10]
    traced = (rer == 0) & (np.linalg.norm(stop_xy, axis=-1) <= 1e-6)
    xy = np.where(traced[:, :, None], rays[:, :, 3:5], np.nan)
    s4, s5 = rays[:, :, 5:7], rays[:, :, 7:9]
    # The front reflects P1. P2 refracts at the front and reflects at the back.
    # These physical surfaces both have CIR 7.0; the return front S6 has no CIR.
    n_front = len(FRONT_CHANNELS)
    visible = traced & (np.linalg.norm(s4, axis=-1) <= CLEAR_RADIUS_MM)
    visible[:, n_front:] &= np.linalg.norm(s5[:, n_front:], axis=-1) <= CLEAR_RADIUS_MM
    with TemporaryDirectory(dir=destination.parent) as directory:
        tmp = Path(directory) / destination.name
        np.savez_compressed(tmp, poses=poses, groups=groups, readback=h[:, :, 3:7], xy_mm=xy,
                            rer=rer, stop_xy_mm=stop_xy, retried=h[:, :, 10].astype(bool),
                            traced=traced, visible=visible, s4_xy_mm=s4, s5_xy_mm=s5,
                            from_neutral=continue_from_neutral,
                            s1_xy_mm=rays[:, :, 9:11], seed=SEED, channels=np.array(
                                [f"{name}/F{f}" for name, f in CHANNELS]),
                            lens_sha256=hashlib.sha256(LENS.read_bytes()).hexdigest())
        tmp.replace(destination)
    print(f"CODE V recorded {traced.sum()}/{traced.size} chief rays, {visible.sum()} in aperture,"
          f" {int(h[:, :, 10].sum())} used continuation.", flush=True)


def check_one_pose(args):
    i, cornea, truth, observed, visible, sigma_nm, trials, backend = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
    tracker = make_tracker(cornea, backend)
    results = []
    for trial in range(trials + 1):
        xy = observed if trial == 0 else observed + rng.normal(0, sigma_nm * 1e-6, observed.shape)
        try:
            fit = tracker.estimate(np.where(visible[:, None], xy, np.nan))
        except (RuntimeError, ValueError) as exc:
            results.append((trial, str(exc), *[np.nan] * 7))
            continue
        angle = gaze_distance_arcmin(fit.pose[None, :], truth[None, :])[0]
        shift = 1000 * np.linalg.norm(fit.pose[2:] - truth[2:])
        results.append((trial, "ok", *fit.pose, angle, shift, fit.residual_rms_um))
    return results


def score(fixture, output_dir, noise_nm, trials, workers, *, cornea=None, backend="python"):
    if trials < 1 or workers < 1 or not np.isfinite(noise_nm) or noise_nm <= 0:
        raise ValueError("Use positive noise, trial count, and worker count.")
    poses, groups = validation_design()
    with np.load(fixture) as data:
        if (str(data["lens_sha256"]) != hashlib.sha256(LENS.read_bytes()).hexdigest()
                or not np.array_equal(data["poses"], poses)
                or not np.array_equal(data["groups"], groups)
                or not np.array_equal(data["channels"], [f"{v}/F{f}" for v, f in CHANNELS])):
            raise ValueError("The stored lens, pose design, or spot layout has changed.")
        xy, visible, traced = data["xy_mm"], data["visible"], data["traced"]
    if cornea is None:
        cornea = fit_reference_eye()
    if backend == "native":
        with make_tracker(cornea, backend) as tracker:
            model_xy, model_clear, j = map(np.stack, zip(*(tracker.linearize(p) for p in poses)))
    else:
        model_xy, model_clear, j = pose_jacobian(poses, cornea)
    comparable = traced & visible & model_clear
    distance_nm = 1e6 * np.linalg.norm(xy - model_xy, axis=-1)
    n_front = len(FRONT_CHANNELS)
    for label, sl in (("P1", slice(0, n_front)), ("P2", slice(n_front, len(CHANNELS)))):
        common = comparable[:, sl]
        error = distance_nm[:, sl][common]
        mismatch = np.sum(traced[:, sl] & (visible[:, sl] != model_clear[:, sl]))
        print(f"{label} shared visible spots {error.size}, sensor 2D RMS {np.sqrt(np.mean(error**2)):.6g} nm,"
              f" max {error.max():.6g} nm, aperture disagreements {mismatch}.", flush=True)
    rank, _, _, gaze_rms, _, shift_rms = local_precision(
        j.reshape(len(poses), 2 * len(CHANNELS), 4), visible, poses[:, 1], noise_nm
    )
    args = [(i, cornea, pose, obs, mask, noise_nm, trials, backend)
            for i, (pose, obs, mask) in enumerate(zip(poses, xy, visible), 1)]
    if workers == 1:
        outcomes = list(map(check_one_pose, args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(check_one_pose, args))
    pose_file = output_dir / "p1_p2_joint_offgrid_results.csv"
    trial_file = output_dir / "p1_p2_joint_offgrid_trials.csv"
    with pose_file.open("w", newline="") as pf, trial_file.open("w", newline="") as tf:
        ps, ts = csv.writer(pf), csv.writer(tf)
        ps.writerow(("pose_id", "group", *POSE_NAMES, "visible_p1", "visible_p2", "rank",
                     "centroid_noise_nm", "predicted_gaze_rms_arcmin", "predicted_translation_rms_um",
                     "noiseless_status", "noiseless_gaze_error_arcmin", "noiseless_translation_error_um",
                     "noisy_trials", "noisy_solved", "noisy_gaze_rms_arcmin", "noisy_translation_rms_um",
                     "noisy_below_one_arcmin"))
        ts.writerow(("pose_id", "group", "trial_zero_is_noiseless", "status",
                     *["estimated_" + k for k in POSE_NAMES], "gaze_error_arcmin",
                     "translation_error_um", "sensor_residual_rms_um"))
        for i, results in enumerate(outcomes):
            for row in results:
                ts.writerow((i + 1, groups[i], *row))
            ok = [row for row in results[1:] if row[1] == "ok"]
            ae = np.array([r[6] for r in ok])
            te = np.array([r[7] for r in ok])
            ps.writerow((i + 1, groups[i], *poses[i], visible[i, :n_front].sum(), visible[i, n_front:].sum(),
                         rank[i], noise_nm, gaze_rms[i], shift_rms[i], results[0][1], *results[0][6:8],
                         trials, len(ok), np.sqrt(np.mean(ae**2)) if len(ok) else np.nan,
                         np.sqrt(np.mean(te**2)) if len(ok) else np.nan, np.sum(ae < 1)))
    with (output_dir / "validation_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("group", "commanded_poses", "noiseless_poses_recovered", "noise_nm_per_coordinate",
                         "frames_attempted", "frames_recovered", "pooled_gaze_rms_arcmin",
                         "pooled_translation_rms_um", "max_gaze_error_arcmin", "max_translation_error_um"))
        for group in ("spread", "aperture", "all"):
            inside = np.arange(len(groups)) if group == "all" else np.flatnonzero(groups == group)
            ok0 = sum(outcomes[i][0][1] == "ok" for i in inside)
            good = [row for i in inside for row in outcomes[i][1:] if row[1] == "ok"]
            attempted = len(inside) * trials
            print(f"{group}: {ok0}/{len(inside)} noiseless four-state fits,"
                  f" {len(good)}/{attempted} noisy fits.", flush=True)
            metrics = ("", "", "", "")
            if good:
                ae = np.array([r[6] for r in good])
                te = np.array([r[7] for r in good])
                metrics = (np.sqrt(np.mean(ae**2)), np.sqrt(np.mean(te**2)), ae.max(), te.max())
                print(f"  Gaze RMS {metrics[0]:.4f} arcmin, max {metrics[2]:.4f};"
                      f" translation RMS {metrics[1]:.4f} µm, max {metrics[3]:.4f};"
                      f" {np.sum(ae < 1)} gaze errors below 1 arcmin,"
                      f" {np.sum(te < 1)} translations below 1 µm, {np.sum((ae < 1) & (te < 1))} both.",
                      flush=True)
            writer.writerow((group, len(inside), ok0, noise_nm, attempted, len(good), *metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--default-aim", action="store_true",
                        help="Check the initial default-aim branches before enforcing neutral continuity.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--noise-nm", type=float, default=100)
    parser.add_argument("--noise-trials", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    opts = parser.parse_args()
    fixture = opts.fixture or (DEFAULT_AIM_FIXTURE if opts.default_aim else FIXTURE)
    suffix = "default_aim" if opts.default_aim else "continued"
    output = opts.output_dir or OUTPUT / f"noise_{opts.noise_nm:g}nm_{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    design, labels = validation_design()
    write_matrices(output, design, labels)
    if not fixture.exists():
        acquire(design, labels, fixture, continue_from_neutral=not opts.default_aim)
    score(fixture, output, opts.noise_nm, opts.noise_trials, opts.workers)
