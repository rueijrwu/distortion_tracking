"""NumPy binding for the calibrated C++ finite-eye tracker (ABI version 1)."""

import ctypes as ct
import json
import os
import sys
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


class NativeLibraryNotFound(FileNotFoundError):
    pass


class InsufficientSpotsError(ValueError):
    """The frame contains too few measured spots."""


class PoseNotFoundError(RuntimeError):
    """The visible measurements did not constrain a valid in-aperture pose."""


CALIBRATED_RIG_SHA256 = "8768d88a85473fcc57166b8b3fcddadd1bf098abf1b133c6e172c8ca77788335"
SPOT_NAMES = tuple(f"{spot}/F{field}" for spot in ("p11", "p12", "p21", "p22")
                   for field in (1, 2))


class _Cornea(ct.Structure):
    _fields_ = [(key, ct.c_double) for key in (
        "front_radius_mm", "front_conic", "thickness_mm", "back_radius_mm",
        "back_conic", "index", "pivot_depth_mm", "clear_radius_mm")]


@dataclass(frozen=True)
class BiconicCornea:
    """Calibrated eye with principal meridians aligned to X/Y in the neutral eye."""
    front_rx_mm: float
    front_ry_mm: float
    front_kx: float
    front_ky: float
    back_rx_mm: float
    back_ry_mm: float
    back_kx: float
    back_ky: float
    thickness_mm: float
    index: float
    ade_depth_mm: float
    bde_depth_mm: float
    clear_radius_mm: float = 5.0


class _Biconic(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in BiconicCornea.__dataclass_fields__]


def read_calibration(path, *, expected_lens_sha256=CALIBRATED_RIG_SHA256, allow_biconic=False):
    """Read a saved subject prescription and verify its shape and rig identity."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    versions = (1, 2) if allow_biconic else (1,)
    if not isinstance(model, dict) or model.get("version") not in versions or model.get("spots") != list(SPOT_NAMES):
        raise ValueError("Unrecognized finite-eye calibration or spot order.")
    if model.get("lens_sha256") != expected_lens_sha256:
        raise ValueError("The calibration belongs to a different lens prescription.")
    params = model.get("cornea")
    schema = _Biconic if model["version"] == 2 else _Cornea
    if not isinstance(params, dict) or set(params) != {field for field, _ in schema._fields_}:
        raise ValueError("The saved calibration must contain every corneal parameter.")
    if any(type(value) not in (int, float) or not np.isfinite(value) for value in params.values()):
        raise ValueError("The saved corneal parameters must be finite numbers.")
    return params


class _Pose(ct.Structure):
    _fields_ = [(key, ct.c_double) for key in ("ade_deg", "bde_deg", "xde_mm", "yde_mm")]


class _Result(ct.Structure):
    _fields_ = [("pose", _Pose), ("residual_rms_um", ct.c_double),
                ("gaze_rms_arcmin", ct.c_double), ("translation_rms_um", ct.c_double),
                ("rank", ct.c_uint32), ("used_mask", ct.c_uint32),
                ("iterations", ct.c_uint32), ("used_previous", ct.c_uint32)]


@dataclass
class NativePoseResult:
    pose: np.ndarray
    residual_rms_um: float
    rank: int
    gaze_rms_arcmin: float | None
    translation_rms_um: float | None
    iterations: int
    used_previous: bool
    used_mask: int


_Doubles = ct.POINTER(ct.c_double)


def library_path(explicit=None):
    selected = explicit if explicit is not None else os.environ.get("P2_FINITE_LIBRARY")
    if selected:
        path = Path(selected).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Selected native library does not exist: {path}")
        return path
    name = ("p2_finite.dll" if sys.platform == "win32" else
            "libp2_finite.dylib" if sys.platform == "darwin" else "libp2_finite.so")
    here = Path(__file__).resolve().parent
    build = here.parent / "runs" / "p2_finite" / "native_build"
    for directory in (here, build / "Release", build):
        for filename in ((name, "libp2_finite.dll") if sys.platform == "win32" else (name,)):
            path = directory / filename
            if path.is_file():
                return path
    raise NativeLibraryNotFound("Build the Release target in runs/p2_finite/native_build "
                                "or set P2_FINITE_LIBRARY to the installed shared library.")


@lru_cache(maxsize=None)
def _dll(path):
    dll = ct.CDLL(str(path))
    dll.p2f_abi_version.argtypes = []
    dll.p2f_abi_version.restype = ct.c_uint32
    if dll.p2f_abi_version() != 1:
        raise RuntimeError(f"Unsupported p2_finite native ABI in {path}")
    dll.p2f_status_message.argtypes = [ct.c_int]
    dll.p2f_status_message.restype = ct.c_char_p
    dll.p2f_create.argtypes = [ct.POINTER(_Cornea), ct.POINTER(ct.c_void_p)]
    dll.p2f_create.restype = ct.c_int
    if hasattr(dll, "p2f_create_biconic"):
        dll.p2f_create_biconic.argtypes = [ct.POINTER(_Biconic), ct.POINTER(ct.c_void_p)]
        dll.p2f_create_biconic.restype = ct.c_int
    dll.p2f_destroy.argtypes = [ct.c_void_p]
    dll.p2f_destroy.restype = None
    dll.p2f_predict.argtypes = [ct.c_void_p, ct.POINTER(_Pose), _Doubles, ct.POINTER(ct.c_uint32)]
    dll.p2f_predict.restype = ct.c_int
    dll.p2f_linearize.argtypes = [*dll.p2f_predict.argtypes, _Doubles]
    dll.p2f_linearize.restype = ct.c_int
    dll.p2f_estimate.argtypes = [ct.c_void_p, _Doubles, ct.c_uint32, ct.POINTER(_Pose),
                                 ct.c_double, ct.POINTER(_Result)]
    dll.p2f_estimate.restype = ct.c_int
    return dll


def _check(dll, status):
    if status:
        error = {1: ValueError, 2: InsufficientSpotsError, 3: PoseNotFoundError}.get(status, RuntimeError)
        raise error(dll.p2f_status_message(status).decode("utf-8"))


class _Session:
    """Each in-flight ctypes call holds a reference, even if another thread closes the tracker."""

    def __init__(self, dll, handle):
        self.dll, self.handle = dll, handle
        weakref.finalize(self, dll.p2f_destroy, handle)


class NativeTracker:
    """One immutable calibrated eye; estimate each frame from up to eight native XY spots."""

    def __init__(self, cornea, *, library=None):
        dll = _dll(library_path(library))
        if isinstance(cornea, BiconicCornea):
            if not hasattr(dll, "p2f_create_biconic"):
                raise RuntimeError("This shared library predates support for independent corneal meridians.")
            schema, create = _Biconic, dll.p2f_create_biconic
        else:
            schema, create = _Cornea, dll.p2f_create
        config = schema(*(getattr(cornea, name) for name, _ in schema._fields_))
        handle = ct.c_void_p()
        _check(dll, create(ct.byref(config), ct.byref(handle)))
        self._owner = _Session(dll, handle)

    @classmethod
    def from_file(cls, model_path, *, library=None):
        """Open a calibrated model without loading the research scripts or the lens file."""
        params = read_calibration(model_path, allow_biconic=True)
        cornea = BiconicCornea(**params) if "ade_depth_mm" in params else _Cornea(**params)
        return cls(cornea, library=library)

    def close(self):
        self._owner = None

    def __enter__(self):
        self._session()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _session(self):
        owner = self._owner
        if owner is None:
            raise RuntimeError("The native tracker is closed.")
        return owner

    def predict(self, pose):
        """Return (8,2) sensor XY in mm and eight physical visibility flags."""
        s = self._session()
        p = _as_pose(pose)
        xy = np.empty((8, 2), dtype=np.float64)
        mask = ct.c_uint32()
        _check(s.dll, s.dll.p2f_predict(s.handle, ct.byref(p), xy.ctypes.data_as(_Doubles), ct.byref(mask)))
        return xy, np.fromiter((bool(mask.value & (1 << i)) for i in range(8)), bool, count=8)

    def linearize(self, pose):
        """Forward XY, visibility and an (8,2,4) Jacobian in µm per arcmin/µm."""
        s = self._session()
        p = _as_pose(pose)
        xy = np.empty((8, 2), dtype=np.float64)
        j = np.empty((8, 2, 4), dtype=np.float64)
        mask = ct.c_uint32()
        _check(s.dll, s.dll.p2f_linearize(s.handle, ct.byref(p), xy.ctypes.data_as(_Doubles),
                                         ct.byref(mask), j.ctypes.data_as(_Doubles)))
        return xy, np.fromiter((bool(mask.value & (1 << i)) for i in range(8)), bool, count=8), j

    def estimate(self, measured_mm, initial_pose=None, *, centroid_noise_nm=None, visible=None):
        """One frame. Supply the previous estimate as an optional start for ordered frames."""
        s = self._session()
        xy = np.ascontiguousarray(measured_mm, dtype=np.float64)
        if xy.shape != (8, 2):
            raise ValueError("Supply eight native X/Y pairs in millimetres.")
        mask = 255
        if visible is not None:
            bits = np.asarray(visible)
            if bits.shape != (8,) or bits.dtype != bool:
                raise ValueError("visible must be a Boolean vector with eight entries.")
            mask = sum(1 << i for i, use in enumerate(bits) if use)
        prior = None if initial_pose is None else _as_pose(initial_pose)
        noise = -1.0 if centroid_noise_nm is None else float(centroid_noise_nm)
        if centroid_noise_nm is not None and not (np.isfinite(noise) and noise >= 0):
            raise ValueError("Centroid noise must be a finite nonnegative standard deviation in nm.")
        result = _Result()
        status = s.dll.p2f_estimate(s.handle, xy.ctypes.data_as(_Doubles), mask,
                                    ct.byref(prior) if prior is not None else None, noise, ct.byref(result))
        _check(s.dll, status)
        p = result.pose
        return NativePoseResult(np.array([p.ade_deg, p.bde_deg, p.xde_mm, p.yde_mm]),
                                result.residual_rms_um, result.rank,
                                None if noise < 0 else result.gaze_rms_arcmin,
                                None if noise < 0 else result.translation_rms_um,
                                result.iterations, bool(result.used_previous), result.used_mask)


def _as_pose(values):
    p = np.asarray(values, dtype=float)
    if p.shape != (4,) or not np.all(np.isfinite(p)):
        raise ValueError("Supply finite ADE, BDE, XDE, YDE in degrees and mm.")
    return _Pose(*p)


def select_backend(name):
    if name == "python":
        return name
    if name not in ("native", "auto"):
        raise ValueError(f"Unknown finite-eye backend {name!r}")
    try:
        _dll(library_path())
    except NativeLibraryNotFound:
        if name == "auto":
            return "python"
        raise
    return "native"


def model_backend(cornea, backend):
    if isinstance(cornea, BiconicCornea):
        if backend == "python":
            raise ValueError("A biconic prescription requires the native backend.")
        return "native"
    return select_backend(backend)


def make_tracker(cornea, backend):
    if model_backend(cornea, backend) == "native":
        return NativeTracker(cornea)
    from p1_p2_finite_calibration import JointPoseEstimator
    return JointPoseEstimator(cornea)
