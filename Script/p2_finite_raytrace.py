"""Sweep eye gaze in p2_finite.seq and save the P1/P2 image Y coordinates."""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LENS = ROOT / "Lens" / "p2_finite.seq"
OUTPUT = ROOT / "data" / "p2_raytrace" / "p2_finite_raytrace_6001.pkl"
GAZE_COUNT = 6001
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


def read_image_y(cv, gaze: float) -> dict[str, float]:
    checked_command(cv, f'ADE S"RC" {gaze:.2f}')
    coordinates = {}
    # Evaluate P2 first. A failed P2 expression can otherwise return the prior P1 value.
    for name in ("p2_y_mm", "p1_y_mm"):
        expression = EXPRESSIONS[name]
        try:
            raw = cv.EvaluateExpression(expression)
        except Exception as exc:
            raise RuntimeError(f"CODE V failed {expression!r} at {gaze:.2f}°: {exc}") from exc
        try:
            if isinstance(raw, bool):
                raise ValueError("Boolean CODE V status")
            coordinate = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(f"CODE V returned {raw!r} for {expression!r} at {gaze:.2f}°") from exc
        if not math.isfinite(coordinate):
            raise RuntimeError(f"CODE V returned {raw!r} for {expression!r} at {gaze:.2f}°")
        coordinates[name] = coordinate
    return coordinates


def collect(gaze_deg: np.ndarray) -> dict[str, np.ndarray]:
    import pythoncom
    from win32com.client import DispatchEx

    columns = {name: np.empty(gaze_deg.shape, dtype=np.float64) for name in EXPRESSIONS}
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
            probe = read_image_y(cv, 0.0)
            print(f"CODE V probe at 0.00°: {probe}", flush=True)
            for index, gaze in enumerate(gaze_deg):
                for name, coordinate in read_image_y(cv, gaze).items():
                    columns[name][index] = coordinate
                if (index + 1) % 1000 == 0:
                    print(f"Collected {index + 1:,}/{gaze_deg.size:,} gaze samples", flush=True)
        finally:
            cv.StopCodeV()
    finally:
        pythoncom.CoUninitialize()
    return columns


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
    saved = publish({
        "gaze_deg": gaze_deg,
        **columns,
        "metadata": {
            "lens": LENS.relative_to(ROOT).as_posix(),
            "lens_sha256": lens_sha256,
            "gaze_command": 'ADE S"RC"',
            "expressions": EXPRESSIONS,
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
