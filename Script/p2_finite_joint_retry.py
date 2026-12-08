"""Recover selected failed rays in a joint XDE/YDE/ADE/BDE sweep.

The caller supplies the already-open result arrays and a ``run_macro`` callback.
Only points that pass both the CODE V residual and a measured stop-radius check
are copied back into the result.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np


def _candidates(target, good, limit=24):
    """Use four nearest same-translation angles, then nearby translations."""
    ix, iy, ia, ib = target
    points = np.argwhere(good)
    points = points[np.any(points != np.asarray(target), axis=1)]
    if not points.size:
        return []
    translation = np.abs(points[:, 0] - ix) + np.abs(points[:, 1] - iy)
    angular = np.abs(points[:, 2] - ia) + np.abs(points[:, 3] - ib)
    same = translation == 0
    same_points = points[same]
    chosen = [tuple(map(int, p)) for p in same_points[np.argsort(angular[same], kind="stable")[:4]]]
    other = points[~same]
    order = np.lexsort((angular[~same], translation[~same]))
    chosen.extend(tuple(map(int, p)) for p in other[order[:max(0, limit-len(chosen))]])
    return chosen


def recover_joint(result, seeds, max_stop, directory, run_macro, candidates=None):
    """Retry failed targets in place using validated neighboring S1 intercepts.

    Args:
        result: Mapping containing axes and per-channel ``*_x_mm``,
            ``*_y_mm`` and ``*_rer`` arrays with shape (nx, ny, na, nb).
        seeds: Mapping from channel key (for example ``p11_f1``) to S1
            intercept arrays with shape (nx, ny, na, nb, 2).
        max_stop: Mapping from channel key to measured stop-radius arrays in mm.
        directory: Directory for temporary MacroPLUS input and output files.
        run_macro: Callable accepting the generated macro path.
        candidates: Optional mapping channel key -> iterable of four-index
            target tuples. When omitted, every nonzero-RER target is considered.

    Returns a mapping with attempted/recovered counts and unrecovered targets.
    Only verified successful rows modify the supplied ``result`` arrays.
    """
    axes = [np.asarray(result[k]) for k in ("xde_mm", "yde_mm", "ade_deg", "bde_deg")]
    shape = tuple(axis.size for axis in axes)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    job = folder / f"joint_retry_{uuid4().hex}.seq"
    output = job.with_suffix(".txt")
    tasks = []
    lines = ["LCL NUM ^n ^ok ^rer ^x ^y ^sx ^sy ^dx ^dy ^rho",
             f'OPE NEW U^1 "{output}"', "OUT N", 'XDE S"RC" 0',
             'YDE S"RC" 0', 'ADE S"RC" 0', 'BDE S"RC" 0']

    channel_keys = sorted(set(seeds) & set(max_stop))
    for key in channel_keys:
        prefix, field_text = key.split("_f", 1)
        if prefix not in ("p11", "p12", "p21", "p22") or field_text not in ("1", "2"):
            raise ValueError(f"Unrecognized channel key: {key}")
        zoom, field = ("p11", "p12", "p21", "p22").index(prefix) + 1, int(field_text)
        status = np.asarray(result[f"{key}_rer"])
        seed_array = np.asarray(seeds[key])
        stop_array = np.asarray(max_stop[key])
        if status.shape != shape or seed_array.shape != shape + (2,) or stop_array.shape != shape:
            raise ValueError(f"Invalid array shape for {key}")
        good = ((status == 0) & np.isfinite(seed_array).all(axis=-1)
                & np.isfinite(stop_array) & (stop_array <= 1e-6))
        if candidates is None:
            targets = [tuple(map(int, idx)) for idx in np.argwhere(status != 0)]
        else:
            targets = [tuple(map(int, idx)) for idx in candidates.get(key, ())]
        for target in targets:
            if len(target) != 4 or any(i < 0 or i >= n for i, n in zip(target, shape)):
                raise ValueError(f"Invalid target index for {key}: {target}")
            ix, iy, ia, ib = target
            sources = _candidates(target, good)
            if not sources:
                continue
            n = len(tasks)
            ray, aim = f"R1 F{field} Z{zoom}", f"W1 Z{zoom} F{field}"
            lines.extend(["^ok == 0", "^rer == 999", "^rho == 999",
                          "^x == 0", "^y == 0", "^sx == 0", "^sy == 0"])
            for sx, sy, sa, sb in sources:
                sxv, syv = seed_array[sx, sy, sa, sb]
                lines.extend(["IF ^ok = 0",
                    f'XDE S"RC" {axes[0][ix]:.12g}', f'YDE S"RC" {axes[1][iy]:.12g}',
                    f'ADE S"RC" {axes[2][ia]:.12g}', f'BDE S"RC" {axes[3][ib]:.12g}',
                    f"CRA W1 Z{zoom} F{field} 0 0 {sxv:.17g} {syv:.17g}",
                    f"RSI {ray}", "^rer == (RER)", "IF ^rer = 0",
                    f"^dx == (x {ray} s9)", f"^dy == (y {ray} s9)",
                    "^rho == SQRTF(^dx*^dx + ^dy*^dy)",
                    "IF ^rho <= 1e-6", f"^x == (x {ray} si)", f"^y == (y {ray} si)",
                    f"^sx == (x {ray} s1)", f"^sy == (y {ray} s1)",
                    "^ok == 1", "END IF", "END IF", f"DEL CRA {aim}", "END IF"])
            lines.append(f'''WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e'" {n} ^ok ^rer ^x ^y ^rho ^sx ^sy''')
            tasks.append((key, target))

    if not tasks:
        return {"attempted": 0, "recovered": 0, "unrecovered": []}
    try:
        job.write_text("\n".join(lines + ["CLO U^1", "OUT Y", "RTN", ""]), encoding="ascii")
        run_macro(job)
        table = np.loadtxt(output, ndmin=2)
        if table.shape != (len(tasks), 8) or not np.isfinite(table).all():
            raise ValueError(f"Incomplete or nonfinite joint retry output: {table.shape}")
        unrecovered = []
        recovered = 0
        for row, (key, target) in zip(table, tasks):
            index, ok, rer, x, y, rho, sx, sy = row
            if index != len(unrecovered) + recovered:
                raise ValueError("Joint retry output row index mismatch")
            if ok == 1 and rer == 0 and rho <= 1e-6:
                result[f"{key}_x_mm"][target] = x
                result[f"{key}_y_mm"][target] = y
                result[f"{key}_rer"][target] = 0
                seeds[key][target] = (sx, sy)
                max_stop[key][target] = rho
                recovered += 1
            else:
                unrecovered.append((key, target, float(rer), float(rho)))
        return {"attempted": len(tasks), "recovered": recovered, "unrecovered": unrecovered}
    finally:
        job.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
