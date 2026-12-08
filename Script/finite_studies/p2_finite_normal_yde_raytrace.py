"""Trace P1/P2 image Y across RC lateral decenter and gaze in the finite-normal lens."""

import hashlib
import os
import pickle
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np

import p2_finite_normal_raytrace as original


OUTPUT = original.OUTPUT.with_name("p2_finite_normal_yde_raytrace_21x6001.pkl")
YDE_MM = np.linspace(-1.0, 1.0, 21)
ADE_DEG = np.linspace(-30.0, 30.0, original.GAZE_COUNT)


def sweep_macro(path, xde_mm=None):
    xde_command = "" if xde_mm is None else f'XDE S"RC" {xde_mm:.12g}\n'
    xde_readback = "" if xde_mm is None else '(xde s"RC") '
    row_format = " ".join(["'3e.22e'"] * (4 if xde_mm is None else 5))
    return f'''LCL NUM ^j ^i ^yde ^yrb ^ade ^p1 ^p2 ^status
OPE NEW U^1 "{path}"
OUT N
{xde_command}FOR ^j 0 {len(YDE_MM) - 1} 1
  ^yde == (^j - 10)/10.0
  YDE S"RC" ^yde
  FOR ^i 0 {len(ADE_DEG) - 1} 1
    ^ade == -30.0 + ^i*0.01
    ADE S"RC" ^ade
    ^yrb == (yde s"RC")
    RSI R1 FL Z1
    IF (RER) <> 0
      ^status == (RER)
      CLO U^1
      OUT Y
      WRI "ERROR: RSI Z1 failed (YDE, ADE, RER)" ^yrb ^ade ^status
      RTN
    END IF
    ^p1 == {original.EXPRESSIONS["p1_y_mm"]}
    RSI R1 FL Z2
    IF (RER) <> 0
      ^status == (RER)
      CLO U^1
      OUT Y
      WRI "ERROR: RSI Z2 failed (YDE, ADE, RER)" ^yrb ^ade ^status
      RTN
    END IF
    ^p2 == {original.EXPRESSIONS["p2_y_mm"]}
    WRI U^1 Q"{row_format}" {xde_readback}^yrb ^ade ^p1 ^p2
  END FOR
END FOR
CLO U^1
OUT Y
RTN
'''


def collect(xde_mm=None):
    original.RUN_OUTPUT.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    rows = original.RUN_OUTPUT / f"yde_{run_id}.txt"
    macro = original.RUN_OUTPUT / f"yde_{run_id}.seq"
    try:
        macro.write_text(sweep_macro(rows, xde_mm), encoding="ascii")
        original.run_macro(macro)
        table = np.loadtxt(rows, ndmin=2)
    finally:
        macro.unlink(missing_ok=True)
        rows.unlink(missing_ok=True)
    width = 4 if xde_mm is None else 5
    if table.shape != (YDE_MM.size * ADE_DEG.size, width) or not np.isfinite(table).all():
        raise ValueError(f"Incomplete or nonfinite CODE V trace table: {table.shape}")
    if xde_mm is not None:
        if not np.allclose(table[:, 0], xde_mm, rtol=0, atol=1e-10):
            raise ValueError("RC decenter readbacks differ from the requested XDE")
        table = table[:, 1:]
    yde, ade, p1, p2 = table.reshape(YDE_MM.size, ADE_DEG.size, 4).transpose(2, 0, 1)
    if not np.allclose(yde, YDE_MM[:, None], rtol=0, atol=1e-10):
        raise ValueError("RC decenter readbacks differ from the requested YDE grid")
    if not np.allclose(ade, ADE_DEG, rtol=0, atol=original.ANGLE_TOLERANCE_DEG):
        raise ValueError("CODE V gaze angles differ from the requested ADE grid")
    return {"p1_y_mm": p1.copy(), "p2_y_mm": p2.copy()}


def verify_pickle(path, result):
    with path.open("rb") as stream:
        saved = pickle.load(stream)
    if saved.keys() != result.keys() or saved["metadata"] != result["metadata"]:
        raise ValueError("Saved pickle schema or metadata differs")
    for key in ("yde_mm", "ade_deg", *original.EXPRESSIONS):
        if not np.array_equal(saved[key], result[key]):
            raise ValueError(f"Pickle round-trip mismatch for {key}")


def main():
    lens_hash = hashlib.sha256(original.LENS.read_bytes()).hexdigest()
    with original.OUTPUT.open("rb") as stream:
        baseline = pickle.load(stream)
    if (baseline["metadata"]["lens_sha256"] != lens_hash
            or baseline["metadata"]["expressions"] != original.EXPRESSIONS
            or not np.array_equal(baseline["gaze_deg"], ADE_DEG)):
        raise ValueError("Original trace lens, ray expressions or gaze grid differs")
    print(f"Tracing {YDE_MM.size} RC translations × {ADE_DEG.size} gaze angles", flush=True)
    columns = collect()
    if hashlib.sha256(original.LENS.read_bytes()).hexdigest() != lens_hash:
        raise RuntimeError("Lens sequence changed during collection")
    zero_index = np.flatnonzero(YDE_MM == 0).item()
    deltas = {}
    for key, values in columns.items():
        reference = baseline[key]
        if reference.shape != ADE_DEG.shape or not np.isfinite(reference).all():
            raise ValueError(f"Invalid original trace for {key}")
        deltas[key] = float(np.max(np.abs(values[zero_index] - reference)))
        if deltas[key] > original.DIRECT_TOLERANCE_MM:
            raise ValueError(f"Zero-YDE trace differs for {key}: {deltas[key]} mm")

    result = {
        "yde_mm": YDE_MM,
        "ade_deg": ADE_DEG,
        **columns,
        "metadata": {
            "lens": original.LENS.relative_to(original.ROOT).as_posix(),
            "lens_sha256": lens_hash,
            "gaze_command": 'ADE S"RC"',
            "translation_command": 'YDE S"RC"',
            "expressions": original.EXPRESSIONS,
            "trace_method": "MacroPLUS",
            "array_axes": ("yde_mm", "ade_deg"),
            "baseline": original.OUTPUT.relative_to(original.ROOT).as_posix(),
            "zero_yde_max_abs_delta_mm": deltas,
        },
    }
    with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        verify_pickle(temporary, result)
        os.replace(temporary, OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
    verify_pickle(OUTPUT, result)
    print(f"Verified {OUTPUT}; zero-YDE maximum absolute differences (mm): {deltas}")


if __name__ == "__main__":
    main()
