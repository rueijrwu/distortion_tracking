"""Collect image X for both fields and four zooms across RC YDE and BDE."""

import hashlib
from uuid import uuid4

import numpy as np

from p2_finite_raytrace import GAZE_COUNT, LENS, ROOT, run_macro
from p2_finite_normal_xyde_raytrace import write_pickle
from p2_finite_four_zoom_yde_raytrace import CHANNELS, NAMES


OUTPUT = ROOT / "data/p2_raytrace/p2_finite_four_zoom_two_field_yde_bde_x_21x6001.pkl"


def sweep_macro(rows):
    trace = []
    variables = " ".join(f"^{name}" for _, _, name in CHANNELS)
    statuses = " ".join(f"^s{name}" for _, _, name in CHANNELS)
    for zoom, field, name in CHANNELS:
        trace.extend([
            f"RSI R1 F{field} Z{zoom}",
            f"^s{name} == (RER)",
            f"IF ^s{name} = 0",
            f"^{name} == (x r1 f{field} z{zoom} si)",
            "ELSE",
            f"^{name} == 0",
            "END IF",
        ])
    return "\n".join([
        f"LCL NUM ^i ^j ^a ^y {variables}",
        f"LCL NUM {statuses}",
        f'OPE NEW U^1 "{rows}"',
        "OUT N",
        'XDE S"RC" 0',
        'ADE S"RC" 0',
        "FOR ^j 0 20 1",
        "^y == (^j - 10)/10.0",
        'YDE S"RC" ^y',
        f"FOR ^i 0 {GAZE_COUNT - 1} 1",
        "^a == -30.0 + ^i*0.01",
        'BDE S"RC" ^a',
        *trace,
        'WRI U^1 Q"' + " ".join(["'3e.22e'"] * (2 + len(CHANNELS)))
        + f'" (yde s"RC") (bde s"RC") {variables}',
        'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 10)
        + f'" ^y ^a {statuses}',
        "END FOR", "END FOR", "CLO U^1", "OUT Y", "RTN", "",
    ])


def main():
    lens_hash = hashlib.sha256(LENS.read_bytes()).hexdigest()
    yde = np.linspace(-1, 1, 21)
    bde = np.linspace(-30, 30, GAZE_COUNT)
    directory = ROOT / "runs/p2_finite_four_zoom_yde_bde_x"
    directory.mkdir(parents=True, exist_ok=True)
    macro = directory / f"sweep_{uuid4().hex}.seq"
    rows = macro.with_suffix(".txt")
    try:
        macro.write_text(sweep_macro(rows), encoding="ascii")
        run_macro(macro)
        table = np.loadtxt(rows)
    finally:
        macro.unlink(missing_ok=True)
        rows.unlink(missing_ok=True)
    width = 2 + len(CHANNELS)
    if table.shape != (2 * yde.size * bde.size, width) or not np.isfinite(table).all():
        raise ValueError(f"Incomplete or nonfinite four-zoom trace table: {table.shape}")
    grid = table[::2].reshape(yde.size, bde.size, width)
    status_grid = table[1::2].reshape(grid.shape)
    order = np.argsort(grid[0, :, 1])
    grid = grid[:, order]
    status_grid = status_grid[:, order]
    np.testing.assert_allclose(status_grid[:, :, :2], grid[:, :, :2], rtol=0, atol=1e-10)
    np.testing.assert_allclose(grid[:, :, 0] - yde[:, None], 0, atol=1e-10)
    np.testing.assert_allclose(grid[:, :, 1] - bde, 0, atol=1e-10)
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Lens changed during collection")
    result = {}
    for i, (zoom, field, _) in enumerate(CHANNELS, 2):
        key = f"{NAMES[zoom - 1]}_f{field}"
        status = status_grid[:, :, i].astype(int)
        result[f"{key}_rer"] = status
        result[f"{key}_x_mm"] = np.where(status == 0, grid[:, :, i], np.nan)
        print(f"{key}: {np.count_nonzero(status)} failed rays", flush=True)
    result.update(yde_mm=yde, bde_deg=bde, metadata={
        "lens": LENS.relative_to(ROOT).as_posix(), "lens_sha256": lens_hash,
        "array_axes": ("yde_mm", "bde_deg"), "xde_mm": 0.0,
        "aiming": "CODE V default", "ade_deg": 0.0,
        "zoom_to_image": dict(enumerate(NAMES, 1)), "trace_method": "MacroPLUS",
    })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_pickle(OUTPUT, result)
    print(f"Verified {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
