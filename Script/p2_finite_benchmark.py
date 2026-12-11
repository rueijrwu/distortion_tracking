"""Measure individual Python-to-native tracking calls with a fixed calibrated eye."""

import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from p1_p2_finite_calibration import native_spots
from p1_finite_pose_precision import gaze_distance_arcmin
from p2_finite_native import NativeTracker


def benchmark(cornea, fixture, output, count=1024, noise_nm=75., seed=20261209):
    if count < 32 or not np.isfinite(noise_nm) or noise_nm <= 0:
        raise ValueError("Use at least 32 frames and a positive finite centroid SD in nm.")
    rng = np.random.default_rng(seed)
    with np.load(fixture, allow_pickle=False) as data:
        reference_xy = data["xy_mm"]
        reference_visible = data["visible"]
        reference_poses = data["poses"]
        spread = np.flatnonzero(data["groups"] == "spread")
        edges = np.flatnonzero(data["groups"] == "aperture")

    def noisy(xy, visible):
        return np.where(visible[..., None], xy + rng.normal(0, noise_nm*1e-6, xy.shape), np.nan)

    # Each recorded pose is sampled in fresh random order with fresh sensor noise.
    ids = np.concatenate([rng.permutation(spread) for _ in range(1 + count // len(spread))])[:count]
    blind_xy = noisy(reference_xy[ids], reference_visible[ids])
    # Known continuous truth is for generating observations and scoring only.
    t = np.arange(count) * .013
    path = np.stack((15*np.sin(t), 17*np.sin(.63*t+.2), .45*np.cos(.37*t),
                     .55*np.sin(.89*t-.6)), axis=1)
    motion_xy, motion_visible = native_spots(path, cornea)
    # A detector occasionally drops a labeled spot in this trajectory.
    for i in range(0, count, 7):
        motion_visible[i, (i//7) % motion_visible.shape[1]] = False
    motion_xy = noisy(motion_xy, motion_visible)
    cut_ids = [int(spread[0])]
    for _ in range(1, count):
        last = reference_poses[cut_ids[-1], :2]
        far = spread[np.linalg.norm(reference_poses[spread, :2]-last, axis=1) > 18]
        cut_ids.append(int(rng.choice(far)))
    cut_xy = noisy(reference_xy[cut_ids], reference_visible[cut_ids])
    edge_ids = np.resize(edges, count // 2)
    edge_xy = noisy(reference_xy[edge_ids], reference_visible[edge_ids])
    start = perf_counter_ns()
    tracker = NativeTracker(cornea)
    setup_ms = (perf_counter_ns()-start)/1e6
    print(f"Native handle and model lookup initialization {setup_ms:.3f} ms", flush=True)
    # Warm the functions and code pages with frames excluded from timing.
    warm_xy = noisy(reference_xy[spread[:8]], reference_visible[spread[:8]])
    for xy in warm_xy:
        tracker.estimate(xy, centroid_noise_nm=noise_nm)

    records = []
    def measure(label, frames, truth, use_previous):
        previous = None
        for xy, pose in zip(frames, truth):
            before = perf_counter_ns()
            try:
                fit = tracker.estimate(xy, initial_pose=previous, centroid_noise_nm=noise_nm)
            except (ValueError, RuntimeError) as exc:
                duration = (perf_counter_ns()-before)/1000
                records.append((label, duration, str(exc), False, 0, np.nan, np.nan))
                previous = None
                continue
            duration = (perf_counter_ns()-before)/1000
            records.append((label, duration, "ok", fit.used_previous, fit.iterations,
                            float(gaze_distance_arcmin(fit.pose, pose)),
                            1000*np.linalg.norm(fit.pose[2:] - pose[2:])))
            if use_previous:
                previous = fit.pose

    try:
        measure("blind", blind_xy, reference_poses[ids], False)
        measure("continuous", motion_xy, path, True)
        measure("abrupt_change", cut_xy, reference_poses[cut_ids], True)
        measure("aperture", edge_xy, reference_poses[edge_ids], False)
    finally:
        tracker.close()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "frame_latency.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("series", "call_us", "status", "used_previous", "iterations",
                         "gaze_error_arcmin", "translation_error_um"))
        writer.writerows(records)
    with (output / "latency_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("series", "status", "n", "previous_used", "median_us", "p95_us",
                         "p99_us", "max_us", "within_1ms", "setup_ms", "noise_nm", "seed"))
        for label in ("blind", "continuous", "abrupt_change", "aperture"):
            for ok in (True, False):
                selected = [r for r in records if r[0] == label and (r[2] == "ok") == ok]
                if not selected:
                    continue
                values = np.array([r[1] for r in selected])
                median, p95, p99 = np.percentile(values, [50, 95, 99])
                within = int((values <= 1000).sum())
                status = "ok" if ok else "rejected"
                writer.writerow((label, status, len(values), sum(r[3] for r in selected),
                                 median, p95, p99, values.max(), within, setup_ms, noise_nm, seed))
                print(f"{label} {status}: median {median:.1f}, p95 {p95:.1f}, p99 {p99:.1f},"
                      f" max {values.max():.1f} µs; {within}/{len(values)} within 1 ms.", flush=True)
