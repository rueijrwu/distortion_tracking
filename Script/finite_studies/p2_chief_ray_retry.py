"""Retry failed finite-lens chief rays using traced surface-1 intercepts."""

from uuid import uuid4

import numpy as np


def recover(result, channels, directory, run_macro, coord="y", rotation="ade"):
    yde, angle = result["yde_mm"], result[f"{rotation}_deg"]
    job = directory / f"retry_{uuid4().hex}.seq"
    output = job.with_suffix(".txt")
    lines = ["LCL NUM ^sx ^sy ^v ^rer ^ok ^dx ^dy",
             f'OPE NEW U^1 "{output}"', "OUT N", 'XDE S"RC" 0',
             ('ADE S"RC" 0' if rotation == "bde" else 'BDE S"RC" 0')]
    failures = []
    for zoom, field, name in channels:
        key = f"{name}_f{field}"
        status = result[f"{key}_rer"]
        result[f"{key}_initial_rer"] = status.copy()
        for j, i in np.argwhere(status != 0):
            candidates = []
            good_angles = np.flatnonzero(status[j] == 0)
            before = good_angles[good_angles < i]
            after = good_angles[good_angles > i]
            if before.size:
                candidates.append((j, before[-1]))
            good_rows = np.flatnonzero(status[:, i] == 0)
            candidates.extend((k, i) for k in sorted(good_rows, key=lambda k: abs(j-k)))
            if after.size:
                candidates.append((j, after[0]))
            selector = f"R1 F{field} Z{zoom}"
            aim = f"W1 Z{zoom} F{field}"
            lines.extend(["^ok == 0", "^v == 0", f"^rer == {status[j,i]}"])
            for k, m in candidates:
                lines.extend(["IF ^ok = 0", f'YDE S"RC" {yde[k]:.12g}',
                              f'{rotation.upper()} S"RC" {angle[m]:.12g}', f"RSI {selector}",
                              "IF (RER) = 0", f"^sx == (x {selector} s1)",
                              f"^sy == (y {selector} s1)",
                              f'YDE S"RC" {yde[j]:.12g}', f'{rotation.upper()} S"RC" {angle[i]:.12g}',
                              f"CRA {aim} 0 0 ^sx ^sy", f"RSI {selector}", "^rer == (RER)",
                              "IF ^rer = 0", f"^dx == (x {selector} s9)",
                              f"^dy == (y {selector} s9)",
                              "IF (^dx*^dx + ^dy*^dy) < 1e-12",
                              f"^v == ({coord} {selector} si)", "^ok == 1", "END IF", "END IF",
                              f"DEL CRA {aim}", "END IF", "END IF"])
            lines.append(f'''WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e'" {len(failures)} ^ok ^rer ^v''')
            failures.append((key, j, i))
    if not failures:
        return
    job.write_text("\n".join(lines + ["CLO U^1", "OUT Y", "RTN", ""]), encoding="ascii")
    try:
        run_macro(job)
        rows = np.loadtxt(output, ndmin=2)
        if rows.shape != (len(failures), 4) or not np.isfinite(rows).all():
            raise ValueError("Incomplete recovery macro output")
        for n, (key, j, i) in enumerate(failures):
            index, success, rer, value = rows[n]
            if index != n:
                raise ValueError("Recovery row index mismatch")
            if success == 1 and rer == 0:
                result[f"{key}_{coord}_mm"][j, i] = value
                result[f"{key}_rer"][j, i] = 0
    finally:
        job.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
