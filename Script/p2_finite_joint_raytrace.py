"""Trace image X and Y over the joint RC translation and rotation grid in CODE V."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from p2_finite_joint_retry import recover_joint
from p2_finite_raytrace import LENS, ROOT, run_macro
from p2_finite_trace_io import CHANNELS, NAMES, write_pickle


OUTPUT = ROOT / "data/p2_raytrace/p2_finite_eight_zoom_xyde_ade_bde_3x3x51x51.pkl"
RUNS = ROOT / "runs/p2_joint"
OFFSETS = np.arange(-1, 2, dtype=float)
ANGLES = np.arange(-25, 26, dtype=float)
AXES = ("xde_mm", "yde_mm", "ade_deg", "bde_deg")
SHAPE = (len(OFFSETS), len(OFFSETS), len(ANGLES), len(ANGLES))
STOP_TOLERANCE_MM = 1e-6


def make_macro(rows):
    half = len(ANGLES) // 2
    declarations, reset, trace = [], [], []
    # For each channel, keep the last seed, the seed on BDE=0 for the
    # current ADE, and the seed at ADE=BDE=0 for the current translation.
    for z, f, name in CHANNELS:
        selector = f"r1 f{f} z{z}"
        aim = f"W1 Z{z} F{f}"
        declarations.extend(f"LCL NUM ^{p}x{name} ^{p}y{name} ^{p}h{name}"
                            for p in ("", "b", "o"))
        reset.extend(f"^{p}{v}{name} == 0" for p in ("", "b", "o") for v in "xyh")
        trace.extend([
            "IF ^ib = 0",
            *[f"^{v}{name} == ^b{v}{name}" for v in "xyh"],
            f"IF ^ia = {half + 1}",
            *[f"^{v}{name} == ^o{v}{name}" for v in "xyh"],
            "END IF", "END IF",
            f"IF ^ib = {half + 1}",
            *[f"^{v}{name} == ^b{v}{name}" for v in "xyh"],
            "END IF",
            f"IF ^h{name} = 1", f"CRA {aim} 0 0 ^x{name} ^y{name}", "END IF",
            f"RSI {selector}", "^r == (RER)", "^u == 0", "^v == 0", "^q == 0",
            "IF ^r = 0",
            f"^dx == (x {selector} s9)", f"^dy == (y {selector} s9)",
            "^q == ^dx*^dx + ^dy*^dy",
            "IF ^q > 1e-12", "^r == -1", "ELSE",
            f"^u == (x {selector} si)", f"^v == (y {selector} si)",
            f"^x{name} == (x {selector} s1)", f"^y{name} == (y {selector} s1)",
            "END IF", "END IF",
            f"IF ^h{name} = 1", f"DEL CRA {aim}", "END IF",
            "IF ^r = 0", f"^h{name} == 1", "END IF",
            "IF ^ib = 0",
            *[f"^b{v}{name} == ^{v}{name}" for v in "xyh"],
            "IF ^ia = 0",
            *[f"^o{v}{name} == ^{v}{name}" for v in "xyh"],
            "END IF", "END IF",
            'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 12)
            + f'" ^px ^py ^pa ^pb {z} {f} ^r ^u ^v ^x{name} ^y{name} ^q',
        ])
    return "\n".join([
        "LCL NUM ^ix ^iy ^ia ^ib ^a ^b ^px ^py ^pa ^pb ^r ^u ^v ^q ^dx ^dy",
        *declarations, f'OPE NEW U^1 "{rows}"', "OUT N",
        "FOR ^ix -1 1 1", 'XDE S"RC" ^ix',
        "FOR ^iy -1 1 1", 'YDE S"RC" ^iy', *reset,
        '^px == (xde s"RC")', '^py == (yde s"RC")',
        f"FOR ^ia 0 {2*half} 1", "^a == ^ia", f"IF ^ia > {half}",
        f"^a == {half} - ^ia", "END IF", 'ADE S"RC" ^a', '^pa == (ade s"RC")',
        f"FOR ^ib 0 {2*half} 1", "^b == ^ib", f"IF ^ib > {half}",
        f"^b == {half} - ^ib", "END IF", 'BDE S"RC" ^b', '^pb == (bde s"RC")',
        *trace, "END FOR", "END FOR", "END FOR", "END FOR", "CLO U^1", "OUT Y", "RTN", "",
    ])


def unpack(rows):
    table = np.loadtxt(rows, ndmin=2)
    expected = int(np.prod(SHAPE)) * len(CHANNELS)
    if table.shape != (expected, 12) or not np.isfinite(table).all():
        raise ValueError(f"Incomplete or nonfinite CODE V output: {table.shape}")
    result = dict(zip(AXES, (OFFSETS, OFFSETS.copy(), ANGLES, ANGLES.copy())))
    seeds, stop = {}, {}
    for channel, (z, f, _) in enumerate(CHANNELS):
        block = table[channel::len(CHANNELS)]
        np.testing.assert_array_equal(block[:, 4:6], np.tile([z, f], (len(block), 1)))
        indices = []
        for axis, values in enumerate(result[k] for k in AXES):
            index = np.searchsorted(values, block[:, axis])
            np.testing.assert_array_equal(values[index], block[:, axis])
            indices.append(index)
        flat = np.ravel_multi_index(tuple(indices), SHAPE)
        order = np.argsort(flat)
        np.testing.assert_array_equal(flat[order], np.arange(len(block)))
        grid = block[order].reshape(*SHAPE, 12)
        key = f"{NAMES[z-1]}_f{f}"
        status = grid[..., 6].astype(int)
        result[key + "_rer"] = status
        result[key + "_initial_rer"] = status.copy()
        for column, coord in ((7, "x"), (8, "y")):
            result[f"{key}_{coord}_mm"] = np.where(status == 0, grid[..., column], np.nan)
        seeds[key] = grid[..., 9:11].copy()
        stop[key] = np.sqrt(grid[..., 11])
    return result, seeds, stop


def main(output=OUTPUT, runs=RUNS):
    lens_hash = hashlib.sha256(LENS.read_bytes()).hexdigest()
    runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=runs) as tmp:
        directory = Path(tmp)
        rows, macro = directory / "r.txt", directory / "joint.seq"
        macro.write_text(make_macro(rows), encoding="ascii")
        n_poses = int(np.prod(SHAPE))
        print(f"Tracing {n_poses:,} joint poses ({n_poses * len(CHANNELS):,} chief rays)", flush=True)
        run_macro(macro)
        result, seeds, stop = unpack(rows)
        recover_joint(result, seeds, stop, directory, run_macro)
    for key, residual in stop.items():
        if (np.any(result[key + "_rer"]) or not np.isfinite(residual).all()
                or residual.max() > STOP_TOLERANCE_MM):
            raise RuntimeError(f"Unresolved chief rays for {key}")
        for coord in "xy":
            if not np.isfinite(result[f"{key}_{coord}_mm"]).all():
                raise RuntimeError(f"Missing image {coord.upper()} for {key}")
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Lens changed during the sweep")
    result["metadata"] = {
        "lens": LENS.relative_to(ROOT).as_posix(), "lens_sha256": lens_hash,
        "array_axes": AXES, "zoom_to_image": dict(enumerate(NAMES, 1)),
        "trace_method": "MacroPLUS RSI R1 per field and zoom, image X and Y from same ray",
        "aiming": "Previous S1 intercept; both angles swept from zero outward",
        "stop_surface": 9, "stop_tolerance_mm": STOP_TOLERANCE_MM,
        "max_stop_residual_mm": max(float(r.max()) for r in stop.values()),
        "initial_status": "CODE V RER, or -1 for stop centering outside tolerance",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_pickle(output, result)
    print(f"Verified {output}", flush=True)


if __name__ == "__main__":
    main()
