"""One set of named parameters for the rig and the eye. It drives P1 and P2 together, and it can be fitted.

    from canon_rig import Rig, fit
    rig = Rig()                                          # the present values
    rig.set({"camera.x": -69.5, "rear.y": 0.02})
    px = rig.pixels([-5, 0, 5], 0.0, V=2.0)              # poses x spot (P1, P2) x (x, y)
    r = fit(rig, measured_px, RIG, A=A, X=X)             # r["rig"], r["sigma"], r["weakest"]
    r["rig"].save("rig.json"); rig = Rig.load("rig.json")

All positions are from O (native/include/p2_canon.h): the front cornea vertex at A = 0, X = 0 is at (0, 0, cornea.z).
The eye turns about the axes through (pivot.x, pivot.y, 0). mm and deg. The values are
those of the CODE V file: led = (XOD, YOD, -THI) of S1, pivot = XOD, YOD of S3, cornea.z = THI S3, camera.z = THI S7. The defaults come from the library.
The Canon lens, its stop, the sensor and the pixels are fixed.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from canon_native import STAGE_AXIS, CanonModel



def _defaults():
    one, two = CanonModel(1).lens, CanonModel(2).lens
    p = {f"{name}.{q}": v for name, values in (("led1", one.led_mm), ("led2", two.led_mm), ("camera", two.camera_mm)) for q, v in zip("xyz", values)}
    p.update({"camera.ade": two.camera_tilt_deg[0], "camera.bde": two.camera_tilt_deg[1],        # direction of the lens normal
              "stage.y": STAGE_AXIS[1], "stage.z": STAGE_AXIS[2]})                               # direction of X
    p.update({"pivot.x": -two.cornea_mm[0], "pivot.y": -two.cornea_mm[1] + 0.0, "cornea.z": two.cornea_mm[2]})   # axes of A and V; front vertex
    p.update({"front.radius": 1 / two.curvature_per_mm[4], "front.conic": two.conic[4],
              "rear.radius": 1 / two.curvature_per_mm[5], "rear.conic": two.conic[5],
              "rear.x": two.rear_mm[0], "rear.y": two.rear_mm[1],                                # rear vertex from the front axis
              "rear.ade": two.rear_tilt_deg[0], "rear.bde": two.rear_tilt_deg[1],                # tilt about it
              "eye.thickness": two.thickness_mm[4], "eye.index": two.index[4],
              "front.clear_radius": two.clear_radius_mm[4], "rear.clear_radius": two.clear_radius_mm[5]})
    p.update({f"zero.{q}": 0.0 for q in "XYZVAT"})                                               # offsets of a recording
    return p, two.camera_tilt_deg[2]


DEFAULT, CAMERA_ROLL = _defaults()                     # the artificial eye and the present rig. The camera roll is constant
PIXEL_MM, PIXEL_ORIGIN = 0.0055, np.array([936.0, 416.0])
STEP = 1e-4                                            # central difference
RIG = [f"{b}.{q}" for b in ("led1", "led2", "camera") for q in "xyz"] + ["camera.ade", "camera.bde", "pivot.x", "cornea.z", "stage.y", "stage.z"]
_pool = ThreadPoolExecutor(os.cpu_count())


class Rig:
    def __init__(self, values=()):
        self.p = dict(DEFAULT)
        self.set(dict(values))

    def set(self, values):
        unknown = sorted(set(values) - set(DEFAULT))
        if unknown:
            raise KeyError(f"Unknown parameter: {', '.join(unknown)}")
        self.p.update({k: float(v) for k, v in values.items()})
        return self

    def model(self, spot, library=None, led=None):
        """The C++ model of P1 or P2 (spot) from LED 1 (lower) or 2 (upper). Default: P1 from LED1, P2 from LED2.
        A shared value goes to every surface that it belongs to."""
        p, m = self.p, CanonModel(spot, library)
        l = m.lens
        for i, q in enumerate("xyz"):
            l.led_mm[i], l.camera_mm[i] = p[f"led{led or spot}.{q}"], p[f"camera.{q}"]
        m.pivot = p["pivot.x"], p["pivot.y"]
        l.cornea_mm[:] = -m.pivot[0], 0.0 - m.pivot[1], p["cornea.z"]           # from the rotation axes
        l.camera_tilt_deg[:] = p["camera.ade"], p["camera.bde"], CAMERA_ROLL
        for k in (4, 5, 6):                            # for P1, S5 is the front surface too
            side = "rear" if (spot, k) == (2, 5) else "front"
            l.conic[k] = p[f"{side}.conic"]
            if k < 6:                                  # no second edge on the way out
                l.clear_radius_mm[k] = p[f"{side}.clear_radius"]
            if p[f"{side}.radius"] != DEFAULT[f"{side}.radius"]:     # else keep the last digit of the CODE V file
                l.curvature_per_mm[k] = 1 / p[f"{side}.radius"]
        if spot == 2:
            l.thickness_mm[4], l.thickness_mm[5] = p["eye.thickness"], -p["eye.thickness"]
            l.index[4] = l.index[5] = p["eye.index"]
            l.rear_mm[:] = p["rear.x"], p["rear.y"]
            l.rear_tilt_deg[:] = p["rear.ade"], p["rear.bde"], 0
        y, z = p["stage.y"], p["stage.z"]
        m.stage_axis = np.sqrt(1 - y * y - z * z), y, z
        m.zero = tuple(p[f"zero.{q}"] for q in "XYZVAT")
        return m

    def spots(self, A, X=0.0, leds=(1, 2), **more):
        """Results of P1 and of P2, calculated in threads. leds: the LED of P1 and the LED of P2."""
        shape = np.broadcast(*(np.asarray(q) for q in (A, X, *more.values()))).shape
        pose = {n: np.broadcast_to(q, shape).ravel() for n, q in {"A": A, "X": X, **more}.items()}
        parts = np.array_split(np.arange(int(np.prod(shape))), max(1, int(np.prod(shape)) // 8))
        jobs = [[_pool.submit(m.spots, **{n: q[i] for n, q in pose.items()}) for i in parts] for m in (self.model(1, led=leds[0]), self.model(2, led=leds[1]))]
        return [np.concatenate([j.result() for j in job]).reshape(shape) for job in jobs]

    def pixels(self, A, X=0.0, field="centroid_mm", **more):
        """Positions in px: poses x spot (P1, P2) x (x, y). leds=(2, 1) gives P1 from LED2 and P2 from LED1."""
        return np.stack([s[field] for s in self.spots(A, X, **more)], -2) / PIXEL_MM + PIXEL_ORIGIN

    def derivatives(self, names, A, X=0.0, **more):
        """d px / d value for each name: poses x spot x (x, y) x names. For a pose value use zero.X, ..., zero.T."""
        def at(name, step):
            return Rig({**self.p, name: self.p[name] + step}).pixels(A, X, **more)
        return np.stack([(at(n, STEP) - at(n, -STEP)) / (2 * STEP) for n in names], -1)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"canon_rig": 1, "parameters": self.p}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["parameters"])


def fit(start, measured_px, free, prior=None, sigma_px=0.05, extra=None, **pose):
    """Least-squares fit of the parameters named in `free`; all others keep the values of `start`.

    measured_px  poses x 2 x 2 (P1, P2; x, y), NaN: no data.     pose   A=, X=, and Y=, Z=, V=, T= if necessary
    prior        {name: (value, sigma)}                          extra  function of a Rig: more residuals, in units of sigma,
                                                                        for example of spot widths
    The edge of the cornea is not in the fit, because it is not smooth. result["blocked"] lists the measured poses that the
    real edge blocks for the fitted values: examine them.
    """
    from scipy.optimize import least_squares
    prior, free = prior or {}, list(free)
    if set(prior) - set(free):
        raise KeyError(f"Prior for a parameter that is not free: {', '.join(sorted(set(prior) - set(free)))}")
    measured_px = np.asarray(measured_px, float)
    value, sigma = np.array([prior.get(n, (0.0, np.inf)) for n in free]).T

    def at(x, **more):
        return Rig({**start.p, **dict(zip(free, x)), **more})
    open_edge = {"front.clear_radius": np.inf, "rear.clear_radius": np.inf}
    x0 = np.array([start.p[n] for n in free])
    use = np.isfinite(measured_px) & np.isfinite(at(x0, **open_edge).pixels(**pose))
    more = extra or (lambda rig: np.empty(0))

    def residual(x):
        rig = at(x, **open_edge)
        return np.concatenate([(rig.pixels(**pose) - measured_px)[use] / sigma_px, (x - value) / sigma, more(rig)])

    def slope(x):
        e = np.eye(len(x)) * STEP
        hook = np.column_stack([(more(at(x + d, **open_edge)) - more(at(x - d, **open_edge))) / (2 * STEP) for d in e])
        return np.vstack([at(x, **open_edge).derivatives(free, **pose)[use] / sigma_px, np.diag(1 / sigma), hook])
    dead = [n for n, q in zip(free, np.linalg.norm(slope(x0), axis=0)) if q == 0]
    if dead:
        raise ValueError(f"The data do not depend on: {', '.join(dead)}. Do not fit these values, or give a prior.")
    r = least_squares(residual, x0, slope, method="trf", x_scale="jac", xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=50)
    size = np.linalg.norm(r.jac, axis=0)
    s, vt = np.linalg.svd(r.jac / size, full_matrices=False)[1:]
    error = np.sqrt(((vt / s[:, None]) ** 2).sum(0)) / size
    rig = at(r.x)
    seen = np.isfinite(measured_px).all(-1)
    return {"rig": rig, "values": dict(zip(free, r.x)), "sigma": dict(zip(free, error)), "converged": r.success,
            "residual_px": np.where(use, at(r.x, **open_edge).pixels(**pose) - measured_px, np.nan),
            "condition": s[0] / s[-1], "weakest": sorted(zip(free, np.abs(vt[-1])), key=lambda q: -q[1])[:5],  # hardest to separate
            "not_used": np.argwhere(seen & ~use.all(-1)), "blocked": np.argwhere(seen & ~np.isfinite(rig.pixels(**pose)).all(-1))}
