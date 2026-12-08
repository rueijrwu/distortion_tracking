"""Sweep eye gaze for the normal lens and save P1/P2 image Y coordinates."""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
LENS = ROOT / "Lens" / "p2_finite_normal.seq"
OUTPUT = ROOT / "data" / "p2_raytrace" / "p2_finite_normal_raytrace_6001.pkl"
RUN_OUTPUT = ROOT / "runs" / "p2_finite_normal_raytrace"
GAZE_COUNT = 6001
ANGLE_TOLERANCE_DEG = 1e-10
DIRECT_TOLERANCE_MM = 1e-9
EXPRESSIONS = {
    "p1_y_mm": "(y r1 fl z1 si)",
    "p2_y_mm": "(y r1 fl z2 si)",
}


def checked_command(cv, command: str) -> str:
    response = str(cv.Command(command))
    errors = ("error:", "fatal:", "*** error", "*** fatal")
    if "Command End:" not in response or any(
        line.lstrip().lower().startswith(errors) for line in response.splitlines()
    ):
        raise RuntimeError(f"CODE V rejected {command!r}: {response[-2000:]!r}")
    return response


def wait_ready(cv) -> None:
    deadline = time.monotonic() + 180
    last_error = None
    while time.monotonic() < deadline:
        try:
            checked_command(cv, "VER")
        except Exception as exc:
            last_error = exc
            time.sleep(0.5)
        else:
            return
    raise RuntimeError("CODE V did not become ready within 180 seconds") from last_error


def sweep_macro(row_path: Path) -> str:
    return f'''LCL NUM ^i ^ade ^p1 ^p2 ^status
OPE NEW U^1 "{row_path}"
OUT N
FOR ^i 0 {GAZE_COUNT - 1} 1
  ^ade == -30.0 + ^i*0.01
  ADE S"RC" ^ade
  RSI R1 FL Z1
  IF (RER) <> 0
    ^status == (RER)
    CLO U^1
    OUT Y
    WRI "ERROR: RSI failed in Z1 (index, ADE, RER)" ^i ^ade ^status
    RTN
  END IF
  ^p1 == {EXPRESSIONS['p1_y_mm']}
  RSI R1 FL Z2
  IF (RER) <> 0
    ^status == (RER)
    CLO U^1
    OUT Y
    WRI "ERROR: RSI failed in Z2 (index, ADE, RER)" ^i ^ade ^status
    RTN
  END IF
  ^p2 == {EXPRESSIONS['p2_y_mm']}
  WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e'" ^i ^ade ^p1 ^p2
END FOR
CLO U^1
OUT Y
RTN
'''


def run_macro(macro_path: Path) -> None:
    import pythoncom
    from win32com.client import DispatchEx

    pythoncom.CoInitialize()
    try:
        cv = DispatchEx("CodeV.Application")
        cv.CommandTimeout = -1
        cv.MaxTextBufferSize = 1000000
        cv.StartingDirectory = str(LENS.parent)
        cv.StartCodeV()
        try:
            wait_ready(cv)
            checked_command(cv, f'RUN "{LENS}";GO')
            print(
                f"Running CODE V MacroPLUS normal-lens sweep for {GAZE_COUNT:,} samples",
                flush=True,
            )
            checked_command(cv, f'RUN "{macro_path}";GO')
        finally:
            cv.StopCodeV()
    finally:
        pythoncom.CoUninitialize()


def collect(gaze_deg: np.ndarray) -> dict[str, np.ndarray]:
    RUN_OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sweep_", dir=RUN_OUTPUT) as directory:
        macro_path = Path(directory) / "sweep.seq"
        row_path = Path(directory) / "rows.txt"
        macro_path.write_text(sweep_macro(row_path), encoding="ascii")
        run_macro(macro_path)
        rows = np.loadtxt(row_path, dtype=np.float64, ndmin=2)
    expected_shape = (gaze_deg.size, 4)
    if rows.shape != expected_shape or not np.isfinite(rows).all():
        raise ValueError(f"Expected a finite CODE V row table of shape {expected_shape}, got {rows.shape}")
    indices, macro_angles, p1_y, p2_y = rows.T
    if not np.array_equal(indices, np.arange(gaze_deg.size)):
        raise ValueError("CODE V sweep indices are missing or out of order")
    angle_error = float(np.max(np.abs(macro_angles - gaze_deg)))
    if angle_error > ANGLE_TOLERANCE_DEG:
        raise ValueError(f"CODE V gaze grid differs by up to {angle_error:.3g}°")
    print(f"Maximum macro gaze deviation: {angle_error:.3g}°")
    return {"p1_y_mm": p1_y.copy(), "p2_y_mm": p2_y.copy()}


def compare_direct_reference(gaze_deg: np.ndarray, columns: dict[str, np.ndarray], lens_sha256: str) -> None:
    if not OUTPUT.is_file():
        print("No existing direct COM reference pickle")
        return
    with OUTPUT.open("rb") as stream:
        reference = pickle.load(stream)
    metadata = reference["metadata"]
    if metadata.get("trace_method") == "MacroPLUS" or metadata.get("lens_sha256") != lens_sha256:
        print("No existing direct COM reference pickle for this lens checksum")
        return
    if metadata.get("expressions") != EXPRESSIONS or not np.array_equal(reference["gaze_deg"], gaze_deg):
        raise ValueError("Direct COM reference expressions or gaze grid differ")
    for name, values in columns.items():
        expected = reference[name]
        if expected.shape != gaze_deg.shape or not np.isfinite(expected).all():
            raise ValueError(f"Invalid direct COM reference values for {name}")
        max_delta = float(np.max(np.abs(values - expected)))
        print(f"{name} vs direct COM maximum absolute delta: {max_delta:.3g} mm "
              f"(tolerance {DIRECT_TOLERANCE_MM:.3g} mm)")
        if max_delta > DIRECT_TOLERANCE_MM:
            raise ValueError(f"MacroPLUS {name} differs from direct COM by {max_delta:.3g} mm")


def verify_pickle(path: Path, expected: dict) -> dict:
    with path.open("rb") as stream:
        loaded = pickle.load(stream)
    if loaded.keys() != expected.keys() or loaded["metadata"] != expected["metadata"]:
        raise ValueError("Pickle schema or metadata mismatch")
    for name in ("gaze_deg", *EXPRESSIONS):
        values = loaded[name]
        if not isinstance(values, np.ndarray) or values.shape != (GAZE_COUNT,):
            raise ValueError(f"Pickle shape mismatch for {name}")
        if values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError(f"Invalid pickle values for {name}")
        if not np.array_equal(values, expected[name]):
            raise ValueError(f"Pickle round-trip mismatch for {name}")
    if not np.array_equal(loaded["gaze_deg"], np.linspace(-30.0, 30.0, GAZE_COUNT)):
        raise ValueError("Pickle gaze grid mismatch")
    return loaded


def publish(result: dict) -> dict:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        verify_pickle(temporary, result)
        os.replace(temporary, OUTPUT)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return verify_pickle(OUTPUT, result)


def main() -> None:
    lens_sha256 = hashlib.sha256(LENS.read_bytes()).hexdigest()
    gaze_deg = np.linspace(-30.0, 30.0, GAZE_COUNT)
    columns = collect(gaze_deg)
    if hashlib.sha256(LENS.read_bytes()).hexdigest() != lens_sha256:
        raise RuntimeError(f"Lens sequence changed during collection: {LENS}")
    compare_direct_reference(gaze_deg, columns, lens_sha256)
    saved = publish({
        "gaze_deg": gaze_deg,
        **columns,
        "metadata": {
            "lens": LENS.relative_to(ROOT).as_posix(),
            "lens_sha256": lens_sha256,
            "gaze_command": 'ADE S"RC"',
            "expressions": EXPRESSIONS,
            "trace_method": "MacroPLUS",
        },
    })
    print(f"Verified {OUTPUT}")
    for name in EXPRESSIONS:
        count = saved[name].size
        print(f"{name}: {count:,} finite values, 0 rejected/status results")
    for index in (0, GAZE_COUNT // 2, -1):
        print(f"{saved['gaze_deg'][index]:.2f}°: "
              f"P1 {saved['p1_y_mm'][index]:.12g} mm, P2 {saved['p2_y_mm'][index]:.12g} mm")


if __name__ == "__main__":
    main()
