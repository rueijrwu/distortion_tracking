"""Compare zero-translation CODE V sensor coordinates to one fixed native eye."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Script"))
from p2_finite_native import NativeTracker


def compare(model, reference, variant):
    poses = defaultdict(dict)
    with reference.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row.get("variant", reference.stem) != variant:
                continue
            if float(row["rer"]) != 0:
                raise ValueError(f"CODE V ray error for {row}")
            if any(float(row.get(name, 0)) != 0 for name in ("xde_mm", "yde_mm")):
                raise ValueError("This check requires zero translation.")
            key = row["pose_index"], float(row["ade_deg"]), float(row["bde_deg"])
            zoom, field = float(row["zoom"]), float(row["field"])
            if zoom not in (1, 2, 3, 4) or field not in (1, 2):
                raise ValueError(f"Invalid zoom/field for {key}")
            index = int((zoom - 1) * 2 + field - 1)
            if index in poses[key]:
                raise ValueError(f"Invalid or duplicated zoom/field for {key}")
            poses[key][index] = float(row["sensor_x_mm"]), float(row["sensor_y_mm"])
    if not poses:
        raise ValueError(f"No rays found for {variant!r}.")
    errors = []
    with NativeTracker.from_file(model) as tracker:
        for (_, ade, bde), measured in poses.items():
            if len(measured) != 8:
                raise ValueError(f"Missing reference spots at ADE={ade}, BDE={bde}.")
            predicted, visible = tracker.predict([ade, bde, 0.0, 0.0])
            if not np.all(visible):
                raise ValueError(f"Reference includes an out-of-aperture spot at ADE={ade}, BDE={bde}.")
            delta = predicted - np.array([measured[i] for i in range(8)])
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite sensor position in comparison.")
            errors.append(delta * 1e6)  # millimetres to nanometres
    return np.stack(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Fixed subject JSON for the reference prescription.")
    parser.add_argument("reference", type=Path, help="CODE V reference CSV from the zero-translation fixture.")
    parser.add_argument("variant", help="Value of the variant column to compare.")
    args = parser.parse_args()
    errors = compare(args.model, args.reference, args.variant)
    print("surface,spots,sensor_coordinate_rms_nm,sensor_coordinate_max_abs_nm")
    for name, delta in (("P1", errors[:, :4]), ("P2", errors[:, 4:])):
        print(f"{name},{delta.size // 2},{np.sqrt(np.mean(delta**2)):.10g},{np.max(np.abs(delta)):.10g}")
