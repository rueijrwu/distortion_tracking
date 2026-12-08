"""Retry only failed BDE image-X rays, preserving the original default trace."""

import hashlib
import pickle
from uuid import uuid4

import numpy as np

from p2_finite_four_zoom_bde_x_raytrace import CHANNELS, LENS, NAMES, OUTPUT, ROOT, run_macro, write_pickle


def retry_macro(data, rows, jobs):
    lines = ["LCL NUM ^i ^j ^a ^sx ^sy ^v ^r ^ok ^dx ^dy ^k",
             f'OPE NEW U^1 "{rows}"', "OUT N", 'XDE S"RC" 0', 'ADE S"RC" 0']
    for zoom, field, _ in CHANNELS:
        key = f"{NAMES[zoom - 1]}_f{field}"
        ray = f"R1 F{field} Z{zoom}"
        aim = f"W1 Z{zoom} F{field}"
        lines.extend(["^sx == 0", "^sy == 0"])
        for j, y in enumerate(data["yde_mm"]):
            failed = np.flatnonzero(data[key + "_rer"][j])
            if not failed.size:
                continue
            lines.append(f'YDE S"RC" {y:.12g}')
            for group in np.split(failed, np.where(np.diff(failed) != 1)[0] + 1):
                jobs.extend((key, j, i) for i in group)
                lines.extend([f"FOR ^i {group[0]} {group[-1]} 1",
                              "^a == -30.0 + ^i*0.01", 'BDE S"RC" ^a',
                              "^ok == 0", "^v == 0"])
                # First use the last recovered S1 intercept of this field/zoom.
                # Alternate launch guesses keep the target fixed at the stop center.
                seeds = [("^sx", "^sy"), ("0", "0"), ("2", "0"), ("-2", "0"),
                         ("0", "3"), ("0", "-3"), ("3", "3"), ("3", "-3"),
                         ("-3", "3"), ("-3", "-3")]
                for x, yseed in seeds:
                    lines.extend(["IF ^ok = 0", f"CRA {aim} 0 0 {x} {yseed}", f"RSI {ray}",
                                  "^r == (RER)", "IF ^r = 0", f"^dx == (x {ray} s9)",
                                  f"^dy == (y {ray} s9)", "IF (^dx*^dx + ^dy*^dy) < 1e-12",
                                  f"^v == (x {ray} si)", f"^sx == (x {ray} s1)",
                                  f"^sy == (y {ray} s1)", "^ok == 1", "END IF", "END IF",
                                  f"DEL CRA {aim}", "END IF"])
                fmt = " ".join(["'3e.22e'"] * 7)
                lines.extend([f'WRI U^1 Q"{fmt}" {zoom} {field} {j} ^i ^ok ^r ^v', "END FOR"])
    return "\n".join(lines + ["CLO U^1", "OUT Y", "RTN", ""])


def main():
    original_bytes = OUTPUT.read_bytes()
    data = pickle.loads(original_bytes)
    lens_hash = data["metadata"]["lens_sha256"]
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise ValueError("Lens differs from the original sweep")
    folder = ROOT / "runs/p2_finite_four_zoom_yde_bde_x"
    folder.mkdir(parents=True, exist_ok=True)
    macro = folder / f"repair_{uuid4().hex}.seq"
    rows = macro.with_suffix(".txt")
    jobs = []
    commands = retry_macro(data, rows, jobs)
    if not jobs:
        print("No failed rays")
        return
    print(f"Retrying {len(jobs)} failed rays", flush=True)
    try:
        macro.write_text(commands, encoding="ascii")
        run_macro(macro)
        table = np.loadtxt(rows, ndmin=2)
    finally:
        macro.unlink(missing_ok=True)
        rows.unlink(missing_ok=True)
    if table.shape != (len(jobs), 7) or not np.isfinite(table).all():
        raise ValueError("Incomplete retry table")
    for (key, j, i), (zoom, field, jr, ir, ok, rer, value) in zip(jobs, table):
        if (key, j, i) != (f"{NAMES[int(zoom)-1]}_f{int(field)}", jr, ir):
            raise ValueError("Retry row mismatch")
        if ok == 1 and rer == 0:
            data[key + "_x_mm"][j, i] = value
            data[key + "_rer"][j, i] = 0
    baseline = pickle.loads(original_bytes)
    for zoom, field, _ in CHANNELS:
        key = f"{NAMES[zoom-1]}_f{field}"
        initial = baseline[key + "_rer"]
        data.setdefault(key + "_initial_rer", initial.copy())
        good = initial == 0
        np.testing.assert_array_equal(data[key + "_x_mm"][good], baseline[key + "_x_mm"][good])
        print(key, "remaining failures", np.count_nonzero(data[key + "_rer"]))
    if OUTPUT.read_bytes() != original_bytes or hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Input changed during recovery")
    data["metadata"]["aiming"] = "Default trace with stop-centered CRA retries on failed entries only"
    write_pickle(OUTPUT, data)
    print(f"Verified {OUTPUT}")


if __name__ == "__main__":
    main()
