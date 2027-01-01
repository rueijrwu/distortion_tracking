"""Thin Python interface to the Canon forward trace of the native library (native/include/p2_canon.h).

It needs only NumPy and the native library. It does not need CODE V, the canon_p*.py scripts or a data file.

    from canon_native import CanonModel
    r = CanonModel(1).spots([-5, 0, 5], 0.0)     # 1 = P1, 2 = P2 (default). A in deg, X in mm
    r["chief_mm"], r["centroid_mm"], r["rms_diameter_mm"]

A pose has six values: X along the stage axis, Y and Z along the axes of O (mm), and the eye angles A (horizontal,
+: away from the camera), V (vertical, +: down) and T (torsion), in deg. The order is V, then A, then T.
It works at every pose where the cornea, the lens and the stop pass the light. A blocked spot gives NaN and status 4.
Use Script/canon_rig.py to change the rig or the eye.

    python Script/canon_native.py grid           # writes one file to runs/canon_native
"""
import argparse
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

from p2_finite_native import library_path

STAGE_AXIS = (0.9992797235760056, 0.0011054350657949403, -0.037931676250558925)  # eye movement for +1 mm of X
SURFACES = (4, 5, 6, *range(9, 23))  # second axis of the ray states
_D = ct.c_double


class Lens(ct.Structure):
    _fields_ = [("struct_size", ct.c_uint32), ("spot", ct.c_uint32), ("led_mm", _D * 3),
                ("cornea_mm", _D * 3), ("cornea_tilt_deg", _D * 3), ("rear_mm", _D * 2), ("rear_tilt_deg", _D * 3),
                ("camera_mm", _D * 3), ("camera_tilt_deg", _D * 3), ("thickness_mm", _D * 23), ("curvature_per_mm", _D * 23), ("conic", _D * 23), ("index", _D * 23),
                ("clear_radius_mm", _D * 23)]


SPOT = np.dtype([("launch", float, 2), ("chief_mm", float, 2), ("centroid_mm", float, 2),
                 ("flux_centroid_mm", float, 2), ("rms_diameter_mm", float), ("solid_angle_sr", float),
                 ("eye_radius_mm", float, 3), ("status", np.int32), ("reserved", np.int32)])


def _pointer(a, kind=_D):
    return a.ctypes.data_as(ct.POINTER(kind))


def _pairs(values):
    """(n, 2) doubles row by row, as the library reads them. np.array([x, y]).T is stored column by column."""
    a = np.ascontiguousarray(np.atleast_2d(values), float)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Give an array of shape (n, 2).")
    return a


class CanonModel:
    """One spot of the rig. .lens holds the lens data, .stage_axis the direction of X, .pivot the rotation
    axes (x, y from O), .zero six offsets (X, Y, Z, V, A, T)."""

    def __init__(self, spot=2, library=None):
        self.library = library_path(library)
        self._dll = dll = ct.CDLL(str(self.library))
        if not hasattr(dll, "p2f_canon_spots"):
            raise RuntimeError(f"{self.library} has no Canon trace. Build the library again.")
        lens, d, n = ct.POINTER(Lens), ct.POINTER(_D), ct.c_uint32
        dll.p2f_canon_default_lens.argtypes = [n, lens]
        dll.p2f_canon_model_sha256.restype = ct.c_char_p
        dll.p2f_canon_spots.argtypes = [lens, n, d, ct.c_void_p]
        dll.p2f_canon_aim.argtypes = [lens, d, n, d, d, d]
        dll.p2f_canon_trace.argtypes = [lens, d, n, d, d, ct.POINTER(ct.c_int32)]
        self.lens, self.model_sha256 = Lens(), dll.p2f_canon_model_sha256().decode()
        if dll.p2f_canon_default_lens(spot, self.lens) != 0:
            raise ValueError(f"The library has no built-in lens for spot P{spot}.")
        self.stage_axis, self.zero = STAGE_AXIS, (0.0,) * 6
        self.pivot = -self.lens.cornea_mm[0], -self.lens.cornea_mm[1]   # the axes of the eye rotation, from O

    def pose(self, A, X=0.0, Y=0.0, Z=0.0, V=0.0, T=0.0):
        """The six numbers of the library: x, y, z of the rotation centre from O, then ADE, BDE, CDE of the eye."""
        x, y, z, v, a, t = np.broadcast_arrays(*(np.asarray(q, float) + z0 for q, z0 in zip((X, Y, Z, V, A, T), self.zero)))
        u = self.stage_axis
        return np.ascontiguousarray(np.stack([x * u[0] + self.pivot[0], x * u[1] + y + self.pivot[1], x * u[2] + z, v, a, t], -1))

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError({1: "Bad input.", 4: "No chief ray at this pose."}.get(status, f"Status {status}."))

    def spots(self, A, X=0.0, **more):
        """Chief ray, centroids and spot size. The result has the shape of the inputs and the fields of SPOT."""
        pose = self.pose(A, X, **more)
        out = np.zeros(pose.shape[:-1], SPOT)
        self._check(self._dll.p2f_canon_spots(self.lens, out.size, _pointer(pose), out.ctypes.data))
        return out

    def _one(self, *pose, **more):
        p = self.pose(*pose, **more)
        if p.shape != (6,):
            raise TypeError("Give one pose.")
        return p

    def aim(self, A, X, stop_xy_mm, **more):
        """Launch tangents (n, 2) through points of the stop S16, and the source solid angle per stop area."""
        pose, xy = self._one(A, X, **more), _pairs(stop_xy_mm)
        t, w = np.empty(xy.shape), np.empty(len(xy))
        self._check(self._dll.p2f_canon_aim(self.lens, _pointer(pose), len(xy), _pointer(xy), _pointer(t), _pointer(w)))
        return t, w

    def trace(self, A, X, launch, **more):
        """States (n, 17, 6) at SURFACES and the class of each ray: 0 passed, -16 outside the stop, else invalid (NaN)."""
        pose, t = self._one(A, X, **more), _pairs(launch)
        state, kind = np.empty((len(t), 17, 6)), np.empty(len(t), np.int32)
        self._check(self._dll.p2f_canon_trace(self.lens, _pointer(pose), len(t), _pointer(t), _pointer(state),
                                              _pointer(kind, ct.c_int32)))
        return state, kind


def grid(spot, da, dx):
    """Table over the range of the recordings. Read it between the points with a cubic spline in A and X.
    P1 is NaN from about A = +17 deg, where the cornea edge blocks light: give the spline only the rows without NaN."""
    na, nx = round(50 / da), round(2.5 / dx)
    if min(na, nx) < 1 or abs(na * da - 50) > 1e-9 or abs(nx * dx - 2.5) > 1e-9:
        raise SystemExit("The step in A must divide 50 deg, and the step in X must divide 2.5 mm.")
    model = CanonModel(spot)
    a, x = np.linspace(-25, 25, na + 1), np.linspace(-1.5, 1.0, nx + 1)
    r = model.spots(a[:, None], x[None, :])
    out = Path(__file__).resolve().parents[1] / "runs" / "canon_native" / f"p{spot}_grid_{da:g}deg_{dx:g}mm.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, A_deg=a, X_mm=x, model_sha256=model.model_sha256, **{n: r[n] for n in SPOT.names})
    print(f"P{spot}: {r.size} poses, {out.stat().st_size / 1e6:.1f} MB, {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap.add_subparsers(dest="command", required=True).add_parser("grid", help="table, A -25 to +25 deg, X -1.5 to +1.0 mm")
    p.add_argument("--spot", type=int, default=2)
    p.add_argument("--da", type=float, default=0.5, help="step in A, deg")
    p.add_argument("--dx", type=float, default=0.1, help="step in X, mm")
    args = ap.parse_args()
    grid(args.spot, args.da, args.dx)


if __name__ == "__main__":
    sys.exit(main())
