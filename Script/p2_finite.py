"""Calibrate, predict, track, or validate the finite-source P1/P2 eye model.

All spot coordinates are sensor millimetres. A pose is ADE and BDE in degrees,
then XDE and YDE in millimetres relative to the rigid camera/LED frame.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from p1_p2_finite_calibration import (BACK_CHANNELS, FRONT_CHANNELS, Cornea,
                                      calibrate_cornea, fit_reference_eye, measured_channels, native_spots)
from p2_finite_native import (BiconicCornea, NativeTracker, default_rig_config, make_tracker,
                              model_backend, read_calibration, rig_to_dict, select_backend)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "p2_finite"
MODEL = OUTPUT / "calibrated_cornea.json"
LENS = ROOT / "Lens" / "p2_finite.seq"
CHANNELS = FRONT_CHANNELS + BACK_CHANNELS
SPOT_NAMES = tuple(f"{view}/F{field}" for view, field in CHANNELS)
POSE_FIELDS = ("ade_deg", "bde_deg", "xde_mm", "yde_mm")
NOISE_NM = 75.0


def lens_hash():
    return hashlib.sha256(LENS.read_bytes()).hexdigest()


def save_model(path, cornea, source):
    """Persist all physical parameters and identify the calibrated instrument."""
    path = Path(path)
    rig = default_rig_config()
    payload = {"version": 1, "lens_sha256": lens_hash(), "spots": SPOT_NAMES,
               "rig": rig_to_dict(rig), "cornea": asdict(cornea), "calibration_source": source}
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def load_model(path):
    params = read_calibration(path, expected_lens_sha256=lens_hash(), allow_biconic=True)
    return BiconicCornea(**params) if "ade_depth_mm" in params else Cornea(**params)


def load_measurements(path, *, calibration=False):
    """Read labeled raw spots, with optional detection masks and known calibration gazes."""
    with np.load(path, allow_pickle=False) as data:
        xy = np.asarray(data["xy_mm"], dtype=float)
        n_spots = len(SPOT_NAMES)
        if xy.ndim != 3 or xy.shape[1:] != (n_spots, 2) or len(xy) == 0:
            raise ValueError(f"xy_mm must contain at least one frame with {n_spots} X/Y pairs.")
        if "channels" in data and data["channels"].tolist() != list(SPOT_NAMES):
            raise ValueError(f"Expected spot order {', '.join(SPOT_NAMES)}.")
        valid = np.all(np.isfinite(xy), axis=-1)
        if "visible" in data:
            visible = data["visible"]
            if visible.shape != valid.shape or visible.dtype != bool:
                raise ValueError(f"visible must be a boolean array of shape (frames, {n_spots}).")
            valid &= visible
        angles = np.asarray(data["gaze_deg"], dtype=float) if calibration else None
    if calibration and (angles.shape != (len(xy), 2) or not np.all(np.isfinite(angles))):
        raise ValueError("gaze_deg must supply two finite angles for each calibration frame.")
    return np.where(valid[..., None], xy, np.nan), angles


def calibrate(path=None):
    if path is None:
        return fit_reference_eye(reference_file()), "25 known zero-translation CODE V fixations"
    xy, angles = load_measurements(path, calibration=True)
    p1, p2 = measured_channels(xy, np.all(np.isfinite(xy), axis=-1))
    return calibrate_cornea(angles[:, 0], angles[:, 1], p1, p2, Cornea()), path.name


def reference_file():
    from p1_finite_analytic_calibration import REFERENCE
    generated = OUTPUT / REFERENCE.name
    return generated if generated.is_file() else REFERENCE


def validation_file():
    from p1_p2_finite_offgrid_check import FIXTURE
    generated = OUTPUT / FIXTURE.name
    return generated if generated.is_file() else FIXTURE


def track(model, frames, destination, noise_nm, backend="auto", use_previous=False):
    if not np.isfinite(noise_nm) or noise_nm < 0:
        raise ValueError("Centroid noise must be a finite nonnegative SD in nm.")
    xy, _ = load_measurements(frames)
    backend = select_backend(backend)
    estimator = make_tracker(model, backend)
    previous = None
    count = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        with staged.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("frame", "status", "visible_spots", *POSE_FIELDS, "sensor_residual_rms_um",
                             "predicted_gaze_rms_arcmin", "predicted_translation_rms_um"))
            for index, frame in enumerate(xy):
                visible = int(np.all(np.isfinite(frame), axis=1).sum())
                try:
                    result = estimator.estimate(frame, initial_pose=previous, centroid_noise_nm=noise_nm)
                except (ValueError, RuntimeError) as exc:
                    previous = None
                    writer.writerow((index, str(exc), visible, *[""] * 7))
                    continue
                writer.writerow((index, "ok", visible, *result.pose, result.residual_rms_um,
                                 result.gaze_rms_arcmin, result.translation_rms_um))
                if use_previous:
                    previous = result.pose
                count += 1
        staged.replace(destination)
    print(f"Estimated {count}/{len(xy)} frames with the {backend} backend. {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    cal = actions.add_parser("calibrate", help="Fit anterior and posterior biometry at known zero-shift gazes.")
    cal.add_argument("measurements", type=Path, nargs="?", help="NPZ with xy_mm and gaze_deg. The default uses the saved reference.")
    cal.add_argument("--model-name", default=MODEL.name, help="JSON filename for this calibration.")
    predict = actions.add_parser("predict", help="Print the eight predicted native sensor spots for a pose.")
    predict.add_argument("pose", type=float, nargs=4, metavar="VALUE", help="ADE BDE XDE YDE")
    predict.add_argument("--model", type=Path, default=MODEL)
    tracking = actions.add_parser("track", help="Jointly estimate ADE, BDE, XDE, and YDE for each frame.")
    tracking.add_argument("measurements", type=Path, help="NPZ with xy_mm and optional visible mask.")
    tracking.add_argument("--model", type=Path, default=MODEL)
    tracking.add_argument("--noise-nm", type=float, default=NOISE_NM)
    tracking.add_argument("--use-previous", action="store_true",
                          help="Try the last successful estimate for ordered frames. Reacquire after a lost frame.")
    check = actions.add_parser("validate", help="Run blind noisy inversions on the saved independent CODE V poses.")
    check.add_argument("--model", type=Path, help="Score this calibration against nominal CODE V observations. The default fits the nominal reference.")
    check.add_argument("--noise-nm", type=float, default=NOISE_NM)
    check.add_argument("--trials", type=int, default=12, help="Independent noisy frames per pose.")
    check.add_argument("--workers", type=int, default=4)
    for command in (predict, tracking, check):
        command.add_argument("--backend", choices=("auto", "native", "python"), default="auto",
                             help="auto uses the shared library when available.")
    trace = actions.add_parser("trace", help="Acquire a reference or held-out dataset with CODE V.")
    trace.add_argument("dataset", choices=("reference", "validation"))
    bench = actions.add_parser("benchmark", help="Measure individual native tracking calls through Python.")
    bench.add_argument("--model", type=Path, default=MODEL)
    bench.add_argument("--frames", type=int, default=1024, help="Frames per blind, continuous, and abrupt series.")
    bench.add_argument("--noise-nm", type=float, default=NOISE_NM)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == "calibrate":
        name = Path(args.model_name)
        if name.name != args.model_name or name.suffix.lower() != ".json":
            parser.error("--model-name must be a JSON filename within the finite run folder.")
        model, source = calibrate(args.measurements)
        model_file = OUTPUT / name
        save_model(model_file, model, source)
        print(json.dumps(asdict(model), indent=2))
        print(model_file)
    elif args.action == "predict":
        model = load_model(args.model)
        if model_backend(model, args.backend) == "native":
            with NativeTracker(model) as tracker:
                xy, visible = tracker.predict(args.pose)
        else:
            xy, visible = native_spots(np.array(args.pose), model)
        print("spot,x_mm,y_mm,visible")
        for name, (x, y), clear in zip(SPOT_NAMES, xy, visible):
            print(f"{name},{x:.12g},{y:.12g},{int(clear)}")
    elif args.action == "track":
        track(load_model(args.model), args.measurements, OUTPUT / "poses.csv", args.noise_nm,
              backend=args.backend, use_previous=args.use_previous)
    elif args.action == "validate":
        from p1_p2_finite_offgrid_check import score
        model, source = (load_model(args.model), str(args.model)) if args.model else calibrate()
        fixture = validation_file()
        print(f"Nominal CODE V observations: {fixture}\nCalibration: {source}", flush=True)
        backend = select_backend(args.backend)
        directory = OUTPUT / "native_validation" if backend == "native" else OUTPUT
        directory.mkdir(parents=True, exist_ok=True)
        score(fixture, directory, args.noise_nm, args.trials, args.workers, cornea=model, backend=backend)
    elif args.action == "benchmark":
        from p2_finite_benchmark import benchmark
        benchmark(load_model(args.model), validation_file(), OUTPUT / "native_benchmark",
                  count=args.frames, noise_nm=args.noise_nm)
    elif args.dataset == "reference":
        from p2_finite_joint_raytrace import OUTPUT as GRID, main as trace_grid
        trace_grid(output=OUTPUT / GRID.name, runs=OUTPUT)
    else:
        from p1_p2_finite_offgrid_check import FIXTURE, acquire, validation_design
        poses, groups = validation_design()
        acquire(poses, groups, OUTPUT / FIXTURE.name, continue_from_neutral=True, scratch=OUTPUT)


if __name__ == "__main__":
    main()
