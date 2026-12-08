"""Collect both field intercepts at each zoom, RC translation, and rotation."""

import argparse
import hashlib
from uuid import uuid4

import numpy as np

from p2_finite_raytrace import GAZE_COUNT, LENS, ROOT, run_macro
from p2_finite_trace_io import CHANNELS, NAMES, write_pickle
from p2_chief_ray_retry import recover


OUTPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_21x6001.pkl"


def sweep_macro(rows, coord="y", yde_step=1, rotation="ade"):
    trace = []
    declarations = []
    initialize = []
    variables = " ".join(f"^{name}" for _, _, name in CHANNELS)
    statuses = " ".join(f"^s{name}" for _, _, name in CHANNELS)
    for zoom, field, name in CHANNELS:
        aim = f"W1 Z{zoom} F{field}"
        declarations.append(f"LCL NUM ^x{name} ^y{name} ^cx{name} ^cy{name} ^h{name} ^c{name}")
        initialize.append(f"^h{name} == 0")
        trace.extend([
            f"IF ^i = {GAZE_COUNT // 2 + 1}",
            f"^h{name} == ^c{name}",
            f"^x{name} == ^cx{name}",
            f"^y{name} == ^cy{name}",
            "END IF",
            f"IF ^h{name} = 1",
            f"CRA {aim} 0 0 ^x{name} ^y{name}",
            "END IF",
            f"RSI R1 F{field} Z{zoom}",
            f"^s{name} == (RER)",
            f"IF ^s{name} = 0",
            f"^{name} == ({coord} r1 f{field} z{zoom} si)",
            f"^x{name} == (x r1 f{field} z{zoom} s1)",
            f"^y{name} == (y r1 f{field} z{zoom} s1)",
            "ELSE",
            f"^{name} == 0",
            "END IF",
            f"IF ^h{name} = 1",
            f"DEL CRA {aim}",
            "END IF",
            f"IF ^s{name} = 0",
            f"^h{name} == 1",
            "END IF",
            "IF ^i = 0",
            f"^c{name} == ^h{name}",
            f"^cx{name} == ^x{name}",
            f"^cy{name} == ^y{name}",
            "END IF",
        ])
    return "\n".join([
        f"LCL NUM ^i ^j ^a ^y {variables}",
        f"LCL NUM {statuses}",
        *declarations,
        f'OPE NEW U^1 "{rows}"',
        "OUT N",
        'XDE S"RC" 0',
        ('ADE S"RC" 0' if rotation == "bde" else 'BDE S"RC" 0'),
        f"FOR ^j 0 20 {yde_step}",
        "^y == (^j - 10)/10.0",
        'YDE S"RC" ^y',
        *initialize,
        f"FOR ^i 0 {GAZE_COUNT - 1} 1",
        "^a == ^i*0.01",
        f"IF ^i > {GAZE_COUNT // 2}",
        f"^a == -(^i - {GAZE_COUNT // 2})*0.01",
        "END IF",
        f'{rotation.upper()} S"RC" ^a',
        *trace,
        'WRI U^1 Q"' + " ".join(["'3e.22e'"] * (2 + len(CHANNELS)))
        + f'" (yde s"RC") ({rotation} s"RC") {variables}',
        'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 10)
        + f'" ^y ^a {statuses}',
        "END FOR", "END FOR", "CLO U^1", "OUT Y", "RTN", "",
    ])


def main(three_offset_x=False, three_offset_bde_y=False):
    lens_hash = hashlib.sha256(LENS.read_bytes()).hexdigest()
    coord = "x" if three_offset_x else "y"
    rotation = "bde" if three_offset_bde_y else "ade"
    yde_step = 10 if three_offset_x or three_offset_bde_y else 1
    output = OUTPUT
    if yde_step == 10:
        output = OUTPUT.with_name(f"p2_finite_four_zoom_two_field_yde_{rotation}_{coord}_3x6001.pkl")
    yde = np.linspace(-1, 1, 21)[::yde_step]
    angles = np.linspace(-30, 30, GAZE_COUNT)
    directory = ROOT / "runs/p2_finite_four_zoom_yde"
    directory.mkdir(parents=True, exist_ok=True)
    macro = directory / f"sweep_{uuid4().hex}.seq"
    rows = macro.with_suffix(".txt")
    try:
        macro.write_text(sweep_macro(rows, coord, yde_step, rotation), encoding="ascii")
        run_macro(macro)
        table = np.loadtxt(rows)
    finally:
        macro.unlink(missing_ok=True)
        rows.unlink(missing_ok=True)
    width = 2 + len(CHANNELS)
    if table.shape != (2 * yde.size * angles.size, width) or not np.isfinite(table).all():
        raise ValueError(f"Incomplete or nonfinite four-zoom trace table: {table.shape}")
    grid = table[::2].reshape(yde.size, angles.size, width)
    status_grid = table[1::2].reshape(grid.shape)
    order = np.argsort(grid[0, :, 1])
    grid = grid[:, order]
    status_grid = status_grid[:, order]
    np.testing.assert_allclose(status_grid[:, :, :2], grid[:, :, :2], rtol=0, atol=1e-10)
    np.testing.assert_allclose(grid[:, :, 0] - yde[:, None], 0, atol=1e-10)
    np.testing.assert_allclose(grid[:, :, 1] - angles, 0, atol=1e-10)
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Lens changed during collection")
    result = {}
    for i, (zoom, field, _) in enumerate(CHANNELS, 2):
        key = f"{NAMES[zoom - 1]}_f{field}"
        status = status_grid[:, :, i].astype(int)
        result[f"{key}_rer"] = status
        result[f"{key}_{coord}_mm"] = np.where(status == 0, grid[:, :, i], np.nan)
        print(f"{key}: {np.count_nonzero(status)} failed rays", flush=True)
    angle_key = f"{rotation}_deg"
    result[angle_key] = angles
    result.update(yde_mm=yde, metadata={
        "lens": LENS.relative_to(ROOT).as_posix(), "lens_sha256": lens_hash,
        "array_axes": ("yde_mm", angle_key), "xde_mm": 0.0,
        ("ade_deg" if rotation == "bde" else "bde_deg"): 0.0,
        "aiming": f"Previous successful S1 intercept per field/zoom; {rotation.upper()} from 0 outward",
        "zoom_to_image": dict(enumerate(NAMES, 1)), "trace_method": "MacroPLUS",
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    recover(result, [(z, f, NAMES[z - 1]) for z, f, _ in CHANNELS], directory, run_macro, coord, rotation)
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Lens changed during chief-ray retries")
    write_pickle(output, result)
    print(f"Verified {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--three-offset-x", action="store_true",
                        help="Trace image X at YDE = -1, 0, +1 mm over ADE")
    options.add_argument("--three-offset-bde-y", action="store_true",
                         help="Trace image Y at YDE = -1, 0, +1 mm over BDE")
    main(**vars(parser.parse_args()))
