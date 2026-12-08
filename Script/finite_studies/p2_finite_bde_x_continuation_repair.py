"""Repair only paired BDE image-X discontinuities using local CRA continuation."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from uuid import uuid4

import numpy as np

from p2_finite_four_zoom_bde_x_raytrace import (
    CHANNELS,
    LENS,
    NAMES,
    OUTPUT,
    ROOT,
    run_macro,
)
from p2_finite_normal_xyde_raytrace import write_pickle


EDGE_CUTOFF_MM = 0.001
STOP_TOLERANCE_MM = 1e-6
GUARD_TOLERANCE_MM = 1e-6
CONTINUITY_TOLERANCE_MM = 0.001


def detect_ranges(data: dict) -> list[dict]:
    """Pair >1 µm edges per channel/YDE; suspect indices are left+1 through right."""
    yde = np.asarray(data["yde_mm"], dtype=np.float64)
    bde = np.asarray(data["bde_deg"], dtype=np.float64)
    ranges = []
    for zoom, field, _ in CHANNELS:
        name = f"{NAMES[zoom - 1]}_f{field}"
        key = f"{name}_x_mm"
        values = np.asarray(data[key], dtype=np.float64)
        if values.shape != (yde.size, bde.size) or not np.isfinite(values).all():
            raise ValueError(f"Invalid finite grid for {key}: {values.shape}")
        status = np.asarray(data[f"{name}_rer"])
        if status.shape != values.shape:
            raise ValueError(f"Invalid RER shape for {name}")
        for row, trace in enumerate(values):
            edge_indices = np.flatnonzero(np.abs(np.diff(trace)) > EDGE_CUTOFF_MM)
            if edge_indices.size % 2:
                raise ValueError(
                    f"Unpaired jump edges for {name}, YDE={yde[row]:g}: {edge_indices.tolist()}"
                )
            initial_status = data.get(f"{name}_initial_rer")
            for left, right in edge_indices.reshape(-1, 2):
                start, stop, guard = int(left + 1), int(right), int(right + 1)
                if start > stop or left < 0 or guard >= bde.size:
                    raise ValueError(f"Invalid paired range {name} row={row}: {left}, {right}")
                if np.any(status[row, start:stop + 1] != 0):
                    raise ValueError(f"Current RER failure overlaps {name} row={row} {start}:{stop}")
                if initial_status is not None and np.any(initial_status[row, start:stop + 1] != 0):
                    raise ValueError(f"Prior retry overlaps {name} row={row} {start}:{stop}")
                ranges.append({
                    "channel": name,
                    "key": key,
                    "zoom": int(zoom),
                    "field": int(field),
                    "row": int(row),
                    "left": int(left),
                    "start": start,
                    "stop": stop,
                    "guard": guard,
                })
    return ranges


def repair_macro(rows_path: Path, ranges: list[dict], yde: np.ndarray, bde: np.ndarray) -> tuple[str, int]:
    """Trace each default anchor, then only its bounded suspect interval and guard."""
    lines = [
        "LCL NUM ^job ^row ^i ^a ^y ^stage ^rer ^tx ^ty ^xmm ^sx ^sy",
        f'OPE NEW U^1 "{rows_path}"',
        "OUT N",
        'XDE S"RC" 0',
        'ADE S"RC" 0',
    ]
    record_count = 0

    def write_record(job: int) -> None:
        nonlocal record_count
        fmt = " ".join(["'3e.22e'"] * 10)
        lines.append(
            f'WRI U^1 Q"{fmt}" ^job ^row ^i ^stage ^rer ^tx ^ty ^xmm ^sx ^sy'
        )
        record_count += 1

    for job_id, item in enumerate(ranges):
        zoom, field = item["zoom"], item["field"]
        row, left, start, stop, guard = (
            item["row"], item["left"], item["start"], item["stop"], item["guard"]
        )
        selector = f"R1 F{field} Z{zoom}"
        aim = f"W1 Z{zoom} F{field}"
        lines.extend([
            f"^job == {job_id}",
            f"^row == {row}",
            f'^y == {yde[row]:.12g}',
            f'YDE S"RC" ^y',
            f"^i == {left}",
            f"^a == {bde[left]:.12g}",
            'BDE S"RC" ^a',
            f"RSI {selector}",
            "^stage == 0",
            f"^rer == (RER)",
            "^tx == 0",
            "^ty == 0",
            "^xmm == 0",
            "^sx == 0",
            "^sy == 0",
            "IF ^rer = 0",
            f"^tx == (x {selector} s9)",
            f"^ty == (y {selector} s9)",
            f"^xmm == (x {selector} si)",
            f"^sx == (x {selector} s1)",
            f"^sy == (y {selector} s1)",
            "END IF",
        ])
        write_record(job_id)
        for idx in range(start, stop + 1):
            lines.extend([
                f"^i == {idx}",
                f"^a == {bde[idx]:.12g}",
                'BDE S"RC" ^a',
                f"CRA {aim} 0 0 ^sx ^sy",
                f"RSI {selector}",
                "^stage == 1",
                f"^rer == (RER)",
                "^tx == 0",
                "^ty == 0",
                "^xmm == 0",
                "IF ^rer = 0",
                f"^tx == (x {selector} s9)",
                f"^ty == (y {selector} s9)",
                f"^xmm == (x {selector} si)",
                f"^sx == (x {selector} s1)",
                f"^sy == (y {selector} s1)",
                "END IF",
            ])
            write_record(job_id)
            lines.append(f"DEL CRA {aim}")
        lines.extend([
            f"^i == {guard}",
            f"^a == {bde[guard]:.12g}",
            'BDE S"RC" ^a',
            f"CRA {aim} 0 0 ^sx ^sy",
            f"RSI {selector}",
            "^stage == 2",
            f"^rer == (RER)",
            "^tx == 0",
            "^ty == 0",
            "^xmm == 0",
            "IF ^rer = 0",
            f"^tx == (x {selector} s9)",
            f"^ty == (y {selector} s9)",
            f"^xmm == (x {selector} si)",
            "END IF",
        ])
        write_record(job_id)
        lines.append(f"DEL CRA {aim}")
    lines.extend(["CLO U^1", "OUT Y", "RTN", ""])
    return "\n".join(lines), record_count


def main() -> None:
    original_bytes = OUTPUT.read_bytes()
    original_hash = hashlib.sha256(original_bytes).hexdigest()
    data = pickle.loads(original_bytes)
    lens_hash = hashlib.sha256(LENS.read_bytes()).hexdigest()
    if data["metadata"].get("lens_sha256") != lens_hash:
        raise ValueError("Lens checksum differs from the BDE X pickle")
    if data["metadata"].get("aiming") != "Default trace with stop-centered CRA retries on failed entries only":
        raise ValueError(f"Unexpected BDE aiming metadata: {data['metadata'].get('aiming')!r}")
    yde = np.asarray(data["yde_mm"], dtype=np.float64)
    bde = np.asarray(data["bde_deg"], dtype=np.float64)
    if not np.array_equal(yde, np.linspace(-1.0, 1.0, 21)) or not np.array_equal(
        bde, np.linspace(-30.0, 30.0, 6001)
    ):
        raise ValueError("Unexpected BDE/YDE grids")
    ranges = detect_ranges(data)
    sample_count = sum(item["stop"] - item["start"] + 1 for item in ranges)
    if len(ranges) != 136 or sample_count != 228:
        raise ValueError(f"Unexpected 1 µm paired audit: {len(ranges)} runs, {sample_count} samples")
    print(
        f"Selective continuation: {len(ranges)} bounded ranges, {sample_count} samples; "
        f"seed each at its preceding known-good BDE, guard at right+1.",
        flush=True,
    )
    folder = ROOT / "runs/p2_finite_four_zoom_yde_bde_x"
    folder.mkdir(parents=True, exist_ok=True)
    macro = folder / f"continuation_{uuid4().hex}.seq"
    rows = macro.with_suffix(".txt")
    try:
        commands, expected_records = repair_macro(rows, ranges, yde, bde)
        macro.write_text(commands, encoding="ascii")
        run_macro(macro)
        table = np.loadtxt(rows, dtype=np.float64, ndmin=2)
    finally:
        macro.unlink(missing_ok=True)
        rows.unlink(missing_ok=True)
    if table.shape != (expected_records, 10) or not np.isfinite(table).all():
        raise ValueError(f"Expected {(expected_records, 10)} finite repair rows, got {table.shape}")

    patched = 0
    max_stop_offset = max_continuity_step = max_guard_delta = 0.0
    proposed: list[tuple[str, int, int, float]] = []
    records: dict[int, dict[tuple[int, int], tuple]] = {}
    for job_id, item in enumerate(ranges):
        records[job_id] = {}
    for record in table:
        job_id, row, idx, stage, rer, tx, ty, xmm, sx, sy = record
        if any(float(v) != int(v) for v in (job_id, row, idx, stage, rer)):
            raise ValueError(f"Noninteger repair identifiers/status: {record}")
        job_id, row, idx, stage, rer = map(int, (job_id, row, idx, stage, rer))
        if job_id < 0 or job_id >= len(ranges):
            raise ValueError(f"Invalid job index: {job_id}")
        item = ranges[job_id]
        if row != item["row"] or stage not in (0, 1, 2):
            raise ValueError(f"Repair row/job mismatch: {record}")
        if stage == 0 and idx != item["left"]:
            raise ValueError(f"Anchor index mismatch: {record}")
        if stage == 2 and idx != item["guard"]:
            raise ValueError(f"Guard index mismatch: {record}")
        if stage == 1 and not (item["start"] <= idx <= item["stop"]):
            raise ValueError(f"Repair value outside suspect interval: {record}")
        key = (stage, idx)
        if key in records[job_id]:
            raise ValueError(f"Duplicate (stage,index) for job {job_id}: {key}")
        records[job_id][key] = (rer, tx, ty, xmm, sx, sy)

    for job_id, item in enumerate(ranges):
        key = item["key"]
        values = data[key]
        row, left, start, stop, guard = (
            item["row"], item["left"], item["start"], item["stop"], item["guard"]
        )
        per = records[job_id]
        expected_keys = {(0, left), (2, guard)} | {(1, i) for i in range(start, stop + 1)}
        if set(per) != expected_keys:
            raise ValueError(f"Incomplete stage/index records for {key} row={row} range={start}:{stop}")
        anchor = per[(0, left)]
        exit_ray = per[(2, guard)]
        if anchor[0] != 0 or exit_ray[0] != 0:
            raise ValueError(f"RER failure at a guard for {key} row={row} range={start}:{stop}")
        for label, ray, baseline_index in (("anchor", anchor, left), ("exit", exit_ray, guard)):
            rer, tx, ty, xmm, sx, sy = ray
            offset = float(np.hypot(tx, ty))
            max_stop_offset = max(max_stop_offset, offset)
            if offset > STOP_TOLERANCE_MM:
                raise ValueError(
                    f"Stop not centered at {label}: {key} YDE={yde[row]:g} "
                    f"BDE={bde[baseline_index]:g}, offset={offset:g} mm"
                )
            delta = abs(float(xmm) - float(values[row, baseline_index]))
            if label == "exit":
                max_guard_delta = max(max_guard_delta, delta)
            if delta > GUARD_TOLERANCE_MM:
                raise ValueError(
                    f"Guard mismatch at {label}: {key} YDE={yde[row]:g} "
                    f"BDE={bde[baseline_index]:g}, delta={delta:g} mm"
                )
        trial = []
        for idx in range(left, guard + 1):
            if idx == left:
                trial.append(float(anchor[3]))
            elif idx == guard:
                trial.append(float(exit_ray[3]))
            else:
                rer, tx, ty, xmm, sx, sy = per[(1, idx)]
                if rer != 0:
                    raise ValueError(
                        f"RER failure at {key} YDE={yde[row]:g} BDE={bde[idx]:g}: {rer}"
                    )
                offset = float(np.hypot(tx, ty))
                max_stop_offset = max(max_stop_offset, offset)
                if offset > STOP_TOLERANCE_MM:
                    raise ValueError(
                        f"Stop not centered at {key} YDE={yde[row]:g} BDE={bde[idx]:g}: {offset:g} mm"
                    )
                trial.append(float(xmm))
                proposed.append((key, row, idx, float(xmm)))
        steps = np.abs(np.diff(np.asarray(trial)))
        local_max = float(steps.max(initial=0.0))
        max_continuity_step = max(max_continuity_step, local_max)
        if local_max > CONTINUITY_TOLERANCE_MM:
            raise ValueError(
                f"Discontinuity remains across {key} YDE={yde[row]:g} "
                f"BDE={bde[left]:g}..{bde[guard]:g}: {local_max*1000:.3f} µm"
            )

    # Patch only the 228 bounded suspect values after all 136 ranges pass validation.
    for key, row, idx, value in proposed:
        if value != data[key][row, idx]:
            data[key][row, idx] = value
            patched += 1
    if OUTPUT.read_bytes() != original_bytes:
        raise RuntimeError("BDE pickle changed during the continuation repair")
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Lens changed during the continuation repair")
    data["metadata"]["aiming"] = "Default trace with localized CRA continuation repair of paired BDE jumps"
    data["metadata"]["continuation_repair"] = {
        "edge_cutoff_mm": EDGE_CUTOFF_MM,
        "ranges_validated": len(ranges),
        "samples_retraced": sample_count,
        "samples_patched": patched,
        "stop_tolerance_mm": STOP_TOLERANCE_MM,
        "guard_tolerance_mm": GUARD_TOLERANCE_MM,
        "continuity_tolerance_mm": CONTINUITY_TOLERANCE_MM,
    }
    write_pickle(OUTPUT, data)
    with OUTPUT.open("rb") as stream:
        saved = pickle.load(stream)
    if saved["metadata"].get("aiming") != data["metadata"]["aiming"]:
        raise ValueError("Published metadata mismatch")
    for key, row, idx, value in proposed:
        if saved[key][row, idx] != value:
            raise ValueError(f"Published repair mismatch for {key} row={row} index={idx}")
    print(
        f"Patched {patched}/{sample_count} affected values across {len(ranges)} ranges; "
        f"max stop offset={max_stop_offset*1000:.6g} µm; "
        f"max guard delta={max_guard_delta*1000:.6g} µm; "
        f"max repaired adjacent step={max_continuity_step*1000:.6g} µm.",
        flush=True,
    )
    for zoom, field, _ in CHANNELS:
        name = f"{NAMES[zoom - 1]}_f{field}"
        rer = np.asarray(saved[name + "_rer"])
        print(f"{name}: {int(np.count_nonzero(rer))} final RER failures", flush=True)
    print(f"Verified {OUTPUT}; source SHA256 {original_hash}", flush=True)


if __name__ == "__main__":
    main()
