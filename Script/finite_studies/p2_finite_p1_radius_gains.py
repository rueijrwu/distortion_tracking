"""Test the anterior radius, pivot depth, conic, and gaze dependence of local P1 gains."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from p2_finite_normal_xyde_raytrace import write_pickle
from p2_finite_raytrace import LENS, ROOT, run_macro


OUTPUT = ROOT / "data/p2_raytrace/p2_finite_p1_radius_gains.pkl"
# Radius and pivot distance in mm, conic constant, central ADE and BDE in degrees.
CASES = [(r, 13.8, -0.15, 0, 0) for r in (7.50, 7.77, 8.00, 8.30)] + [
    (8, 12.8, -0.15, 0, 0), (8, 14.8, -0.15, 0, 0),
    (8, 13.8, 0.0, 0, 0), (8, 13.8, -0.30, 0, 0),
    (8, 13.8, -0.15, 15, 0), (8, 13.8, -0.15, 0, 15),
]
STEPS = (0.01, 0.005)  # mm along XDE/YDE and degrees along ADE/BDE
POSE_NAMES = ("xde", "yde", "ade", "bde")
OFFSETS = np.array([np.zeros(4)] + [sign*h*np.eye(4)[i]
                   for h in STEPS for i in range(4) for sign in (-1, 1)])
CHANNELS = [(z, f) for z in (1, 2) for f in (1, 2)]


def make_macro(rows):
    lines = ["LCL NUM ^g ^p ^n ^lo ^rad ^depth ^cc ^ac ^bc ^t",
             "LCL NUM ^tx ^ty ^a ^b ^rx ^ry ^ra ^rb ^r ^ix ^iy ^dx ^dy ^q"]
    for z, f in CHANNELS:
        lines.append(f"LCL NUM ^h{z}{f} ^sx{z}{f} ^sy{z}{f}")
    lines += [f'OPE NEW U^1 "{rows}"', "OUT N", f"FOR ^g 0 {len(CASES)-1} 1"]
    for i, (rad, depth, cc, ac, bc) in enumerate(CASES):
        lines += [f"IF ^g = {i}", f"^rad == {rad}", f"^depth == {depth}",
                  f"^cc == {cc}", f"^ac == {ac}", f"^bc == {bc}",
                  f"^n == {max(abs(ac), abs(bc))}", "END IF"]
    lines += ["RDY S4 ^rad", "K S4 ^cc", "THI S2 ^depth", "^lo == -^depth", "THI S3 ^lo"]
    lines += [f"^h{z}{f} == 0" for z, f in CHANNELS]
    lines += ["^lo == -^n", f"FOR ^p ^lo {len(OFFSETS)-1} 1", "^tx == 0", "^ty == 0",
              "^a == ^ac", "^b == ^bc", "IF ^p < 0", "^t == (^n + ^p)/^n",
              "^a == ^ac*^t", "^b == ^bc*^t", "END IF"]
    for j, offset in enumerate(OFFSETS[1:], 1):
        k = int(np.flatnonzero(offset).item())
        var = ("tx", "ty", "a", "b")[k]
        lines += [f"IF ^p = {j}", f"^{var} == ^{var} + ({offset[k]:g})", "END IF"]
    lines += ['XDE S"RC" ^tx', 'YDE S"RC" ^ty', 'ADE S"RC" ^a', 'BDE S"RC" ^b',
              '^rx == (xde s"RC")', '^ry == (yde s"RC")', '^ra == (ade s"RC")', '^rb == (bde s"RC")']
    fmt = 'WRI U^1 Q"' + ' '.join(["'3e.22e'"] * 12) + '"'
    for z, f in CHANNELS:
        ray, aim, ch = f"r1 f{f} z{z}", f"W1 Z{z} F{f}", f"{z}{f}"
        lines += [f"IF ^h{ch} = 1", f"CRA {aim} 0 0 ^sx{ch} ^sy{ch}", "END IF",
                  f"RSI {ray}", "^r == (RER)", "^ix == 0", "^iy == 0", "^q == 0",
                  "IF ^r = 0", f"^ix == (x {ray} si)", f"^iy == (y {ray} si)",
                  f"^dx == (x {ray} s9)", f"^dy == (y {ray} s9)", "^q == ^dx*^dx + ^dy*^dy",
                  f"^sx{ch} == (x {ray} s1)", f"^sy{ch} == (y {ray} s1)", "END IF",
                  f"IF ^h{ch} = 1", f"DEL CRA {aim}", "END IF",
                  f"IF ^r = 0", f"^h{ch} == 1", "END IF", "IF ^p >= 0",
                  f"{fmt} ^g ^p {z} {f} ^rx ^ry ^ra ^rb ^r ^ix ^iy ^q",
                  f"{fmt} ^g ^p {z} {f} (rdy s4 z{z}) (k s4 z{z}) (thi s2 z{z}) (thi s3 z{z})"
                  f" (rdy s5 z{z}) (k s5 z{z}) (ade s1 z{z}) (ade s8 z{z})", "END IF"]
    return "\n".join(lines + ["END FOR", "END FOR", "CLO U^1", "OUT Y", "RTN", ""])


def main():
    lens_hash = hashlib.sha256(LENS.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="p1_gain_") as folder:
        job = Path(folder) / "gain.seq"
        rows = job.with_suffix(".txt")
        job.write_text(make_macro(rows), encoding="ascii")
        run_macro(job)
        table = np.loadtxt(rows, ndmin=2)
    shape = (len(CASES), len(OFFSETS), len(CHANNELS))
    if table.shape != (2 * np.prod(shape), 12) or not np.isfinite(table).all():
        raise ValueError(f"Incomplete CODE V trace: {table.shape}")
    trace, geom = (table[i::2].reshape(*shape, 12) for i in (0, 1))
    np.testing.assert_array_equal(trace[..., :4], geom[..., :4])
    for i, (rad, depth, cc, ac, bc) in enumerate(CASES):
        for j, (z, f) in enumerate(CHANNELS):
            expected_idx = np.column_stack((np.full(len(OFFSETS), i), np.arange(len(OFFSETS)),
                                            np.full(len(OFFSETS), z), np.full(len(OFFSETS), f)))
            np.testing.assert_array_equal(trace[i, :, j, :4], expected_idx)
            np.testing.assert_allclose(trace[i, :, j, 4:8], OFFSETS + [0, 0, ac, bc], atol=1e-10, rtol=0)
            tilt = -60 if z == 1 else 60
            expected_geometry = [rad, cc, depth, -depth, rad, cc, tilt, tilt]
            np.testing.assert_allclose(geom[i, :, j, 4:] - expected_geometry, 0, atol=1e-10)
    if trace[..., 8].any() or np.max(trace[..., 11]) > 1e-12:
        raise ValueError("Failed chief ray or excessive stop residual")
    pos = trace[..., 9:11].copy()
    delta = pos[:, 1:].reshape(len(CASES), len(STEPS), 4, 2, len(CHANNELS), 2)
    deriv = (delta[:, :, :, 1] - delta[:, :, :, 0]) / (2*np.array(STEPS)[None, :, None, None, None])
    mean = deriv.mean(axis=3)
    ratio = np.stack((mean[:, :, 0, 0]/mean[:, :, 3, 0], mean[:, :, 1, 1]/mean[:, :, 2, 1]), axis=-1)
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Input lens changed during ray tracing")
    write_pickle(OUTPUT, dict(
        cases=np.array(CASES), offsets=OFFSETS, steps=np.array(STEPS), image_xy_mm=pos,
        geometry=geom[:, 0, :, 4:].copy(), rer=trace[..., 8].astype(int),
        stop_residual_mm=np.sqrt(trace[..., 11]), jacobian=deriv, mean_ratio_deg_per_mm=ratio,
        metadata=dict(lens_sha256=lens_hash, channels=CHANNELS, case_columns=("radius_mm", "pivot_mm", "conic", "ade_deg", "bde_deg"),
                      pose_axes=POSE_NAMES, jacobian_axes=("case", "step", "pose_axis", "channel", "image_axis"),
                      geometry_columns=("r4","k4","t2","t3","r5","k5","source_ade","camera_ade"),
                      ratio_columns=("dX_dXDE / dX_dBDE", "dY_dYDE / dY_dADE"))))
    print("R, pivot, K, ADE, BDE | X/XDE X/BDE Y/YDE Y/ADE (um per mm or degree) | gain ratios (deg/mm)")
    for i, case in enumerate(CASES):
        slopes = mean[i, -1, (0, 3, 1, 2), (0, 0, 1, 1)] * 1000
        print(case, np.round(slopes, 5), np.round(ratio[i, -1], 6))
    print("Max ratio change on halving step (deg/mm):", np.abs(ratio[:, 0]-ratio[:, 1]).max())
    print("Verified", OUTPUT)


if __name__ == "__main__":
    main()
