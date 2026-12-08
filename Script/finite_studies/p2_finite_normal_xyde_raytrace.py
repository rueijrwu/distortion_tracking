"""Trace P1/P2 image Y for biaxial RC translation at each eye rotation."""

import hashlib

import numpy as np

import p2_finite_normal_raytrace as original
import p2_finite_normal_yde_raytrace as sweep
from p2_finite_trace_io import read_pickle, write_pickle


OUTPUT = original.OUTPUT.with_name("p2_finite_normal_xyde_raytrace_21x21x6001.pkl")
CHECKPOINTS = original.ROOT / "runs/p2_finite_normal_xyde_raytrace"
XDE_MM = np.linspace(-1.0, 1.0, 21)


def main():
    yde, ade = sweep.YDE_MM, sweep.ADE_DEG
    shape = (len(XDE_MM), len(yde), len(ade))
    lens_hash = hashlib.sha256(original.LENS.read_bytes()).hexdigest()
    baseline = read_pickle(sweep.OUTPUT)
    if (baseline["metadata"]["lens_sha256"] != lens_hash
            or baseline["metadata"]["expressions"] != original.EXPRESSIONS
            or not np.array_equal(baseline["yde_mm"], yde)
            or not np.array_equal(baseline["ade_deg"], ade)):
        raise ValueError("YDE baseline lens, expressions or grids differ")
    for name in original.EXPRESSIONS:
        if baseline[name].shape != shape[1:] or not np.isfinite(baseline[name]).all():
            raise ValueError(f"Invalid baseline for {name}")
    result = {name: np.empty(shape) for name in original.EXPRESSIONS}
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    zero = np.flatnonzero(XDE_MM == 0).item()
    deltas = {}
    # Check the reference slice before spending time on the off-axis slices.
    for i in [zero, *(j for j in range(len(XDE_MM)) if j != zero)]:
        x = float(XDE_MM[i])
        macro = sweep.sweep_macro(Path("rows.txt"), x)
        signature = {"lens_sha256": lens_hash, "xde_mm": x,
                     "macro_sha256": hashlib.sha256(macro.encode("ascii")).hexdigest()}
        path = CHECKPOINTS / f"x{i:02d}_{lens_hash[:12]}_{signature['macro_sha256'][:12]}.pkl"
        if hashlib.sha256(original.LENS.read_bytes()).hexdigest() != lens_hash:
            raise RuntimeError("Lens changed during the sweep")
        if path.exists():
            tile = read_pickle(path)
            if tile["metadata"] != signature:
                raise ValueError(f"Checkpoint metadata mismatch at {path}")
            print(f"Loaded verified checkpoint for XDE={x:+.1f} mm", flush=True)
        else:
            print(f"Tracing XDE={x:+.1f} mm, 21 YDE values × 6001 rotations", flush=True)
            tile = sweep.collect(x)
            if hashlib.sha256(original.LENS.read_bytes()).hexdigest() != lens_hash:
                raise RuntimeError("Lens changed during collection")
            tile["metadata"] = signature
        for name in original.EXPRESSIONS:
            if tile[name].shape != shape[1:] or not np.isfinite(tile[name]).all():
                raise ValueError(f"Invalid {name} at XDE={x}")
            if i == zero:
                deltas[name] = float(np.max(np.abs(tile[name] - baseline[name])))
                if deltas[name] > original.DIRECT_TOLERANCE_MM:
                    raise ValueError(f"XDE=0 baseline discrepancy for {name}: {deltas[name]} mm")
            result[name][i] = tile[name]
        if not path.exists():
            write_pickle(path, tile)
        print(f"Completed XDE={x:+.1f} mm", flush=True)

    result.update(xde_mm=XDE_MM, yde_mm=yde, ade_deg=ade, metadata={
        "array_axes": ("xde_mm", "yde_mm", "ade_deg"),
        "lens": original.LENS.relative_to(original.ROOT).as_posix(),
        "lens_sha256": lens_hash,
        "translation_commands": ('XDE S"RC"', 'YDE S"RC"'),
        "gaze_command": 'ADE S"RC"',
        "expressions": original.EXPRESSIONS,
        "trace_method": "MacroPLUS",
        "baseline": sweep.OUTPUT.relative_to(original.ROOT).as_posix(),
        "zero_xde_max_abs_delta_mm": deltas,
    })
    write_pickle(OUTPUT, result)
    print(f"Verified {OUTPUT}; XDE=0 baseline differences (mm): {deltas}", flush=True)


if __name__ == "__main__":
    main()
