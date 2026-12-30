"""NumPy binding for the rig-configurable C++ finite-eye tracker (ABI version 2)."""

import ctypes as ct
import json
import math
import os
import sys
import sysconfig
import weakref
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


class NativeLibraryNotFound(FileNotFoundError):
    pass


class InsufficientSpotsError(ValueError):
    """The frame contains too few measured spots."""


class PoseNotFoundError(RuntimeError):
    """The visible measurements did not constrain a valid in-aperture pose."""


CALIBRATED_RIG_SHA256 = "ebc68be26ac2b82d4af184fdb1179b2b1d275b47601879a9c831edd7baeca441"
LEGACY_60DEG_SHA256 = "8768d88a85473fcc57166b8b3fcddadd1bf098abf1b133c6e172c8ca77788335"
SPOT_NAMES = tuple(f"{spot}/F1" for spot in ("p1y1", "p1y2", "p1x1", "p1x2",
                                             "p2y1", "p2y2", "p2x1", "p2x2"))
LEGACY_60DEG_SPOT_NAMES = tuple(f"{spot}/F{field}" for spot in ("p11", "p12", "p21", "p22")
                                for field in (1, 2))


@dataclass(frozen=True)
class SourceConfig:
    """Finite LED source in the neutral corneal-apex frame (S2, +Z into eye)."""
    xyz_mm: tuple[float, float, float]
    ade_deg: float = 0.0
    bde_deg: float = 0.0
    cde_deg: float = 0.0

    @classmethod
    def from_polar_xz(
        cls,
        r_mm: float,
        phi_deg: float,
        *,
        bde_deg: float | None = None,
        ade_deg: float = 0.0,
        cde_deg: float = 0.0,
        y_mm: float = 0.0,
    ) -> "SourceConfig":
        """Build a source from horizontal polar (r_mm, phi_deg) and explicit angles."""
        phi = math.radians(float(phi_deg))
        r = float(r_mm)
        angle_b = float(phi_deg) if bde_deg is None else float(bde_deg)
        return cls(
            xyz_mm=(r * math.sin(phi), float(y_mm), -r * math.cos(phi)),
            ade_deg=float(ade_deg),
            bde_deg=angle_b,
            cde_deg=float(cde_deg),
        )


@dataclass(frozen=True)
class CameraConfig:
    """Calibrated ideal camera stop, orientation in S2, and signed sensor scale."""
    stop_xyz_mm: tuple[float, float, float]
    ade_deg: float = 0.0
    bde_deg: float = 0.0
    cde_deg: float = 0.0
    sensor_scale_mm: float = -5.70370497261885 - 5.83 + 3.2

    @classmethod
    def from_polar_xz(
        cls,
        r_mm: float,
        phi_deg: float,
        *,
        bde_deg: float | None = None,
        ade_deg: float = 0.0,
        cde_deg: float = 0.0,
        y_mm: float = 0.0,
        sensor_scale_mm: float | None = None,
        macro_mag: float = 1.0,
    ) -> "CameraConfig":
        """Build a camera from horizontal polar (r_mm, phi_deg), explicit angles, and scale."""
        phi = math.radians(float(phi_deg))
        r = float(r_mm)
        angle_b = float(phi_deg) if bde_deg is None else float(bde_deg)
        scale = -float(macro_mag) * r if sensor_scale_mm is None else float(sensor_scale_mm)
        return cls(
            stop_xyz_mm=(r * math.sin(phi), float(y_mm), -r * math.cos(phi)),
            ade_deg=float(ade_deg),
            bde_deg=angle_b,
            cde_deg=float(cde_deg),
            sensor_scale_mm=scale,
        )


@dataclass(frozen=True)
class ChannelConfig:
    """One labeled Purkinje reflection channel pairing a source and a camera."""
    name: str
    source: SourceConfig
    camera: CameraConfig
    posterior: bool


@dataclass(frozen=True)
class RigConfig:
    """Ordered collection of optical channels supplied to the forward/inverse engine."""
    channels: tuple[ChannelConfig, ...]

    @property
    def spot_names(self) -> tuple[str, ...]:
        return tuple(ch.name for ch in self.channels)


def single_pair_rig(
    source: SourceConfig,
    camera: CameraConfig,
    *,
    spot_names: tuple[str, str] = ("p1", "p2"),
) -> RigConfig:
    """Build a 2-spot [P1, P2] rig from one configured source and camera."""
    if len(spot_names) != 2:
        raise ValueError("spot_names must provide exactly two labels: (p1_name, p2_name).")
    return RigConfig((
        ChannelConfig(str(spot_names[0]), source, camera, False),
        ChannelConfig(str(spot_names[1]), source, camera, True),
    ))


def default_rig_config() -> RigConfig:
    """Nominal 8-zoom (+-35 deg Y/X cross, F1) source/camera configuration."""
    pivot_z = 13.8
    radius = 30.8
    angle_deg = 35.0
    s = math.sin(math.radians(angle_deg))
    c = math.cos(math.radians(angle_deg))
    z_arm = pivot_z - radius * c
    yde_s8 = 3.617758295882168
    xde_s8 = 3.617758295882
    scale = -5.70370497261885 - 5.83 + 3.2
    arms = (
        ("y1", SourceConfig((0.0, -radius * s, z_arm), angle_deg, 0.0, 0.0),
         CameraConfig((0.0, yde_s8 - radius * s, z_arm), angle_deg, 0.0, 0.0, scale)),
        ("y2", SourceConfig((0.0, radius * s, z_arm), -angle_deg, 0.0, 0.0),
         CameraConfig((0.0, -yde_s8 + radius * s, z_arm), -angle_deg, 0.0, 0.0, scale)),
        ("x1", SourceConfig((radius * s, 0.0, z_arm), 0.0, angle_deg, 0.0),
         CameraConfig((-xde_s8 + radius * s, 0.0, z_arm), 0.0, angle_deg, 0.0, scale)),
        ("x2", SourceConfig((-radius * s, 0.0, z_arm), 0.0, -angle_deg, 0.0),
         CameraConfig((xde_s8 - radius * s, 0.0, z_arm), 0.0, -angle_deg, 0.0, scale)),
    )
    channels = []
    for posterior, prefix in ((False, "p1"), (True, "p2")):
        for suffix, source, camera in arms:
            channels.append(ChannelConfig(f"{prefix}{suffix}/F1", source, camera, posterior))
    return RigConfig(tuple(channels))


def legacy_two_field_60deg_rig() -> RigConfig:
    """Historical +-60 deg opposing-arm, 2-field rig configuration."""
    s60 = math.sin(math.radians(60.0))
    c60 = math.cos(math.radians(60.0))
    scale60 = -5.704301867483577 - 5.83 + 3.2
    channels = []
    for posterior, views in ((False, (("p11", -1.0), ("p12", 1.0))),
                             (True, (("p21", -1.0), ("p22", 1.0)))):
        for view, sign in views:
            arm_deg = 60.0 * sign
            s = s60 * sign
            for field, xob in ((1, 2.0), (2, -2.0)):
                channels.append(ChannelConfig(
                    f"{view}/F{field}",
                    SourceConfig((xob, 17.0 * s, -17.0 * c60), -arm_deg, 0.0, 0.0),
                    CameraConfig((0.0, -17.0 * s, -17.0 * c60), arm_deg, 0.0, 0.0, scale60),
                    posterior,
                ))
    return RigConfig(tuple(channels))


def rig_to_dict(rig: RigConfig) -> list[dict]:
    """Serialize a RigConfig to plain JSON-compatible dictionaries."""
    return [
        {
            "name": ch.name,
            "posterior": bool(ch.posterior),
            "source": {
                "xyz_mm": list(ch.source.xyz_mm),
                "ade_deg": float(ch.source.ade_deg),
                "bde_deg": float(ch.source.bde_deg),
                "cde_deg": float(ch.source.cde_deg),
            },
            "camera": {
                "stop_xyz_mm": list(ch.camera.stop_xyz_mm),
                "ade_deg": float(ch.camera.ade_deg),
                "bde_deg": float(ch.camera.bde_deg),
                "cde_deg": float(ch.camera.cde_deg),
                "sensor_scale_mm": float(ch.camera.sensor_scale_mm),
            },
        }
        for ch in rig.channels
    ]


def rig_from_dict(entries) -> RigConfig:
    """Deserialize and validate a RigConfig from JSON data."""
    if not isinstance(entries, list) or not (2 <= len(entries) <= 16):
        raise ValueError("Rig configuration must contain between 2 and 16 channels.")
    channels = []
    for item in entries:
        src = item["source"]
        cam = item["camera"]
        sxyz = tuple(float(v) for v in src["xyz_mm"])
        cxyz = tuple(float(v) for v in cam["stop_xyz_mm"])
        if len(sxyz) != 3 or len(cxyz) != 3:
            raise ValueError("Source and camera positions must have three coordinates.")
        channels.append(ChannelConfig(
            name=str(item["name"]),
            source=SourceConfig(sxyz, float(src.get("ade_deg", 0.0)),
                                float(src.get("bde_deg", 0.0)), float(src.get("cde_deg", 0.0))),
            camera=CameraConfig(cxyz, float(cam.get("ade_deg", 0.0)),
                                float(cam.get("bde_deg", 0.0)), float(cam.get("cde_deg", 0.0)),
                                float(cam["sensor_scale_mm"])),
            posterior=bool(item["posterior"]),
        ))
    return RigConfig(tuple(channels))


@dataclass(frozen=True)
class Cornea:
    """Rotationally symmetric corneal prescription in the neutral eye frame."""
    front_radius_mm: float
    front_conic: float
    thickness_mm: float
    back_radius_mm: float
    back_conic: float
    index: float
    pivot_depth_mm: float
    clear_radius_mm: float = 7.0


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
    clear_radius_mm: float = 7.0


class _Biconic(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in BiconicCornea.__dataclass_fields__]


class _Source(ct.Structure):
    _fields_ = [
        ("xyz_mm", ct.c_double * 3),
        ("ade_deg", ct.c_double),
        ("bde_deg", ct.c_double),
        ("cde_deg", ct.c_double),
    ]


class _Camera(ct.Structure):
    _fields_ = [
        ("stop_xyz_mm", ct.c_double * 3),
        ("ade_deg", ct.c_double),
        ("bde_deg", ct.c_double),
        ("cde_deg", ct.c_double),
        ("sensor_scale_mm", ct.c_double),
    ]


class _Channel(ct.Structure):
    _fields_ = [
        ("source", _Source),
        ("camera", _Camera),
        ("posterior", ct.c_uint32),
    ]


class _Rig(ct.Structure):
    _fields_ = [
        ("spot_count", ct.c_uint32),
        ("channels", ct.POINTER(_Channel)),
    ]


def read_calibration(path, *, expected_lens_sha256=CALIBRATED_RIG_SHA256,
                     allow_biconic=False, return_rig=False):
    """Read a saved subject prescription and verify its shape and rig identity."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    versions = (1, 2) if allow_biconic else (1,)
    if not isinstance(model, dict) or model.get("version") not in versions:
        raise ValueError("Unrecognized finite-eye calibration format.")
    lens_sha = model.get("lens_sha256")
    rig = None
    if "rig" in model:
        rig = rig_from_dict(model["rig"])
        expected_spots = list(rig.spot_names)
    elif lens_sha == LEGACY_60DEG_SHA256:
        rig = legacy_two_field_60deg_rig()
        expected_spots = list(LEGACY_60DEG_SPOT_NAMES)
    else:
        rig = default_rig_config()
        expected_spots = list(SPOT_NAMES)
    if model.get("spots") != expected_spots:
        raise ValueError("Unrecognized finite-eye calibration or spot order.")
    if expected_lens_sha256 is not None and lens_sha != expected_lens_sha256:
        raise ValueError("The calibration belongs to a different lens prescription.")
    params = model.get("cornea")
    schema = _Biconic if model["version"] == 2 else _Cornea
    if not isinstance(params, dict) or set(params) != {field for field, _ in schema._fields_}:
        raise ValueError("The saved calibration must contain every corneal parameter.")
    if any(type(value) not in (int, float) or not np.isfinite(value) for value in params.values()):
        raise ValueError("The saved corneal parameters must be finite numbers.")
    return (params, rig) if return_rig else params


def save_calibration(
    path,
    cornea,
    rig: RigConfig,
    *,
    calibration_source: str = "configured",
    lens_sha256: str = "configured_rig",
    metadata: dict | None = None,
) -> Path:
    """Write a NativeTracker.from_file()-compatible JSON with cornea and rig config."""
    out_path = Path(path)
    if isinstance(cornea, BiconicCornea):
        version = 2
        cornea_dict = {k: float(v) for k, v in asdict(cornea).items()}
    else:
        version = 1
        fields = [name for name, _ in _Cornea._fields_]
        cornea_dict = {k: float(getattr(cornea, k)) for k in fields}
    payload = {
        "version": version,
        "lens_sha256": str(lens_sha256),
        "spots": list(rig.spot_names),
        "rig": rig_to_dict(rig),
        "cornea": cornea_dict,
        "calibration_source": str(calibration_source),
    }
    if metadata is not None:
        payload["metadata"] = metadata
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_path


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
    tracked = here.parent / "native" / "bin" / sysconfig.get_platform()  # win-amd64, linux-x86_64
    build = here.parent / "runs" / "p2_finite" / "native_build"
    for directory in (here, tracked, build / "Release", build):
        for filename in ((name, "libp2_finite.dll") if sys.platform == "win32" else (name,)):
            path = directory / filename
            if path.is_file():
                return path
    raise NativeLibraryNotFound("Build the Release target in runs/p2_finite/native_build "
                                "or set P2_FINITE_LIBRARY to the installed shared library.")


@lru_cache(maxsize=None)
def _dll(path):
    try:
        dll = ct.CDLL(str(path))
    except OSError as error:
        raise NativeLibraryNotFound(f"{path} does not load ({error}). Build it from source and set "
                                    "P2_FINITE_LIBRARY, or use --backend python.") from error
    dll.p2f_abi_version.argtypes = []
    dll.p2f_abi_version.restype = ct.c_uint32
    if dll.p2f_abi_version() != 2:
        raise NativeLibraryNotFound(
            "The C++ native library ABI does not match version 2; rebuild native or use --backend python."
        )
    dll.p2f_status_message.argtypes = [ct.c_int]
    dll.p2f_status_message.restype = ct.c_char_p
    dll.p2f_create.argtypes = [ct.POINTER(_Cornea), ct.POINTER(ct.c_void_p)]
    dll.p2f_create.restype = ct.c_int
    dll.p2f_create_with_rig.argtypes = [ct.POINTER(_Cornea), ct.POINTER(_Rig), ct.POINTER(ct.c_void_p)]
    dll.p2f_create_with_rig.restype = ct.c_int
    dll.p2f_create_biconic.argtypes = [ct.POINTER(_Biconic), ct.POINTER(ct.c_void_p)]
    dll.p2f_create_biconic.restype = ct.c_int
    dll.p2f_create_biconic_with_rig.argtypes = [ct.POINTER(_Biconic), ct.POINTER(_Rig), ct.POINTER(ct.c_void_p)]
    dll.p2f_create_biconic_with_rig.restype = ct.c_int
    dll.p2f_spot_count.argtypes = [ct.c_void_p]
    dll.p2f_spot_count.restype = ct.c_uint32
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


def _as_c_rig(rig: RigConfig):
    n = len(rig.channels)
    array_type = _Channel * n
    c_channels = array_type()
    for i, ch in enumerate(rig.channels):
        c_channels[i] = _Channel(
            _Source((ct.c_double * 3)(*ch.source.xyz_mm),
                    ch.source.ade_deg, ch.source.bde_deg, ch.source.cde_deg),
            _Camera((ct.c_double * 3)(*ch.camera.stop_xyz_mm),
                    ch.camera.ade_deg, ch.camera.bde_deg, ch.camera.cde_deg,
                    ch.camera.sensor_scale_mm),
            1 if ch.posterior else 0,
        )
    return c_channels, _Rig(n, c_channels)


class _Session:
    """Each in-flight ctypes call holds a reference, even if another thread closes the tracker."""

    def __init__(self, dll, handle):
        self.dll, self.handle = dll, handle
        weakref.finalize(self, dll.p2f_destroy, handle)


class NativeTracker:
    """One immutable calibrated eye and rig; estimate each frame from configured XY spots."""

    def __init__(self, cornea, *, rig: RigConfig | None = None, library=None):
        dll = _dll(library_path(library))
        rig = default_rig_config() if rig is None else rig
        c_channels, c_rig = _as_c_rig(rig)
        if isinstance(cornea, BiconicCornea):
            schema, create = _Biconic, dll.p2f_create_biconic_with_rig
        else:
            schema, create = _Cornea, dll.p2f_create_with_rig
        config = schema(*(getattr(cornea, name) for name, _ in schema._fields_))
        handle = ct.c_void_p()
        _check(dll, create(ct.byref(config), ct.byref(c_rig), ct.byref(handle)))
        del c_channels
        self._owner = _Session(dll, handle)
        self.rig = rig
        self.spot_count = int(dll.p2f_spot_count(handle))
        self.spot_names = rig.spot_names

    @classmethod
    def from_file(cls, model_path, *, library=None):
        """Open a calibrated model and its rig configuration without loading research scripts."""
        params, rig = read_calibration(model_path, expected_lens_sha256=None,
                                       allow_biconic=True, return_rig=True)
        cornea = BiconicCornea(**params) if "ade_depth_mm" in params else _Cornea(**params)
        return cls(cornea, rig=rig, library=library)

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
        """Return (spot_count, 2) sensor XY in mm and physical visibility flags."""
        s = self._session()
        p = _as_pose(pose)
        n = self.spot_count
        xy = np.empty((n, 2), dtype=np.float64)
        mask = ct.c_uint32()
        _check(s.dll, s.dll.p2f_predict(s.handle, ct.byref(p), xy.ctypes.data_as(_Doubles), ct.byref(mask)))
        return xy, np.fromiter((bool(mask.value & (1 << i)) for i in range(n)), bool, count=n)

    def linearize(self, pose):
        """Forward XY, visibility and a (spot_count, 2, 4) Jacobian in um per arcmin/um."""
        s = self._session()
        p = _as_pose(pose)
        n = self.spot_count
        xy = np.empty((n, 2), dtype=np.float64)
        j = np.empty((n, 2, 4), dtype=np.float64)
        mask = ct.c_uint32()
        _check(s.dll, s.dll.p2f_linearize(s.handle, ct.byref(p), xy.ctypes.data_as(_Doubles),
                                          ct.byref(mask), j.ctypes.data_as(_Doubles)))
        return xy, np.fromiter((bool(mask.value & (1 << i)) for i in range(n)), bool, count=n), j

    def estimate(self, measured_mm, initial_pose=None, *, centroid_noise_nm=None, visible=None):
        """One frame. Supply the previous estimate as an optional start for ordered frames."""
        s = self._session()
        n = self.spot_count
        xy = np.ascontiguousarray(measured_mm, dtype=np.float64)
        if xy.shape != (n, 2):
            raise ValueError(f"Supply {n} native X/Y pairs in millimetres.")
        mask = (1 << n) - 1
        if visible is not None:
            bits = np.asarray(visible)
            if bits.shape != (n,) or bits.dtype != bool:
                raise ValueError(f"visible must be a Boolean vector with {n} entries.")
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


def make_tracker(cornea, backend, *, rig=None):
    if model_backend(cornea, backend) == "native":
        return NativeTracker(cornea, rig=rig)
    from p1_p2_finite_calibration import JointPoseEstimator
    return JointPoseEstimator(cornea)
