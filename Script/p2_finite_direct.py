"""Physical chief-ray model for P2 from a finite LED to the camera stop.

Reverse shooting turns the three optical interactions into a two-variable
solve. The unknowns are the slopes at the camera stop. Backpropagate to the
LED plane and drive the transverse miss relative to the known LED to zero.
"""

from dataclasses import dataclass, replace

import numpy as np

from p1_finite_analytic_calibration import (ARM_SPECS, Eye, arm_frames, rotate_x, rotate_y,
                                             trace_chief_ray, unit)


ARMS = {f"p2{arm}": spec for arm, spec in ARM_SPECS.items()}
CHANNELS = tuple((view, 1) for view in ARMS)


@dataclass(frozen=True)
class Cornea:
    front_radius_mm: float = 7.77
    front_conic: float = -0.15
    thickness_mm: float = 0.55
    back_radius_mm: float = 6.4
    back_conic: float = -0.275
    index: float = 1.36873
    pivot_depth_mm: float = 13.8
    clear_radius_mm: float = 7.0


@dataclass(frozen=True)
class P2Ray:
    sensor_xy_mm: np.ndarray
    source_miss_xy_mm: np.ndarray
    # Local eye radii in forward order: entry (S4), reflection (S5), return (S6).
    footprint_radii_mm: np.ndarray
    inside_clear_aperture: np.ndarray


def hit_conic(start, direction, radius, conic, vertex):
    """Nearest forward intersection on the specified conic's front sag branch."""
    offset = np.array([0.0, 0.0, vertex])
    origin = start - offset
    metric = np.array([1.0, 1.0, 1.0 + conic])
    aa = np.sum(direction**2 * metric, axis=-1)
    bb = np.sum(origin * metric * direction, axis=-1) - radius * direction[..., 2]
    cc = np.sum(origin**2 * metric, axis=-1) - 2 * radius * origin[..., 2]
    discriminant = bb**2 - aa * cc
    if np.any(discriminant < 0):
        raise ValueError("The ray does not intersect the conic.")
    root = np.sqrt(discriminant)
    # Stable quadratic formula, including the linear limit of a parabolic surface.
    q = -bb - np.copysign(root, bb)
    d1 = np.divide(q, aa, out=np.full_like(q, np.inf), where=aa != 0)
    d2 = np.divide(cc, q, out=np.full_like(q, np.inf), where=q != 0)
    dist = np.stack((d1, d2), axis=-1)
    zz = origin[..., 2, None] + direction[..., 2, None] * dist
    valid = np.isfinite(dist) & (dist > 1e-9) & (radius - (1 + conic) * zz > 0)
    if np.any(~np.any(valid, axis=-1)):
        raise ValueError("No forward intersection lies on the specified sag branch.")
    length = np.min(np.where(valid, dist, np.inf), axis=-1)
    point = start + length[..., None] * direction
    normal = unit((point - offset) * metric - np.array([0.0, 0.0, radius]))
    return point, normal


def refract(direction, normal, index_ratio):
    dot = np.sum(direction * normal, axis=-1, keepdims=True)
    normal = np.where(dot > 0, -normal, normal)
    cosine = np.abs(dot)
    cos2 = 1.0 - index_ratio**2 * (1.0 - cosine**2)
    if np.any(cos2 < 0):
        raise ValueError("Ray undergoes total internal reflection.")
    return index_ratio * direction + (index_ratio * cosine - np.sqrt(cos2)) * normal


class ReverseP2Path:
    """Fixed geometry for one labeled LED/camera and one or many rigid eye poses."""

    def __init__(self, poses, view, field, eye):
        self.eye = eye
        self.a, self.b, tx, ty = np.moveaxis(np.asarray(poses, dtype=float), -1, 0)
        self.a, self.b = np.deg2rad(self.a), np.deg2rad(self.b)
        self.source, self.source_axes, self.camera = arm_frames(ARMS[view], field)
        self.pivot = np.array([0.0, 0.0, eye.pivot_depth_mm])
        self.moved = self.pivot + np.stack((tx, ty, np.zeros_like(tx)), axis=-1)
        self.stop_eye = self.pivot + self.to_eye(self.camera.stop_xyz_mm - self.moved)
        self.scale = (self.camera.rear_vertex_to_sensor_mm
                      + self.camera.focal_length_mm - self.camera.back_focal_length_mm)

    def to_eye(self, vector):
        return rotate_y(rotate_x(vector, self.a), self.b)

    def to_bench(self, vector):
        return rotate_x(rotate_y(vector, -self.b), -self.a)

    def propagate(self, slopes):
        eye = self.eye
        local = unit(np.concatenate((slopes, np.ones_like(slopes[..., :1])), axis=-1))
        direction = self.to_eye(local @ self.camera.axes)
        # Trace backward through S6 (air -> cornea), S5 (reflection), S4 (cornea -> air).
        p6, n6 = hit_conic(self.stop_eye, direction, eye.front_radius_mm, eye.front_conic, 0.0)
        inward = refract(direction, n6, 1.0 / eye.index)
        p5, n5 = hit_conic(p6, inward, eye.back_radius_mm, eye.back_conic, eye.thickness_mm)
        reflected = inward - 2.0 * np.sum(inward * n5, axis=-1, keepdims=True) * n5
        p4, n4 = hit_conic(p5, reflected, eye.front_radius_mm, eye.front_conic, 0.0)
        outgoing = self.to_bench(refract(reflected, n4, eye.index)) @ self.source_axes.T
        p4_bench = self.moved + self.to_bench(p4 - self.pivot)
        target = (self.source - p4_bench) @ self.source_axes.T
        distance = target[..., 2] / outgoing[..., 2]
        if np.any(distance <= 0):
            raise ValueError("The emerging ray points away from the source plane.")
        miss = outgoing[..., :2] * distance[..., None] - target[..., :2]
        radii = np.stack([np.linalg.norm(p[..., :2], axis=-1) for p in (p4, p5, p6)], axis=-1)
        return miss, radii


def predict_p2(ade_deg, bde_deg, view="p2y1", field=1, eye=Cornea(), *, xde_mm=0.0, yde_mm=0.0):
    """Predict P2 without CODE V, sensor observations, a fitted mirror, or a fitted polynomial."""
    a, b, tx, ty = np.broadcast_arrays(ade_deg, bde_deg, xde_mm, yde_mm)
    path = ReverseP2Path(np.stack((a, b, tx, ty), axis=-1), view, field, eye)
    vertex = np.array([0.0, 0.0, eye.thickness_mm])
    bare_back = Eye(eye.back_radius_mm, eye.back_conic, eye.pivot_depth_mm-eye.thickness_mm,
                    eye.clear_radius_mm)
    # A bare posterior mirror is only a geometric initial guess for the two slopes.
    seed = trace_chief_ray(a, b, path.source-vertex,
                           replace(path.camera, stop_xyz_mm=path.camera.stop_xyz_mm-vertex),
                           bare_back, xde_mm=tx, yde_mm=ty).stop_local_direction
    slopes = seed[..., :2] / seed[..., 2, None]
    step = 1e-6
    for _ in range(25):
        miss, radii = path.propagate(slopes)
        if np.max(np.linalg.norm(miss, axis=-1)) < 1e-10:
            # S4 and S5 specify CIR 7. S6 is the return profile copy without a CIR.
            clear = np.max(radii[..., :2], axis=-1) <= eye.clear_radius_mm
            return P2Ray(path.scale*slopes, miss, radii, clear)
        jac = np.stack([(path.propagate(slopes + perturbation)[0] - miss) / step
                        for perturbation in np.eye(2)*step], axis=-1)
        delta = np.linalg.solve(jac, miss[..., None])[..., 0]
        scale_step = np.maximum(1.0, np.linalg.norm(delta, axis=-1) / 0.15)
        slopes = slopes - delta / scale_step[..., None]
    raise RuntimeError("The P2 ray did not hit the specified LED within 1e-10 mm.")
