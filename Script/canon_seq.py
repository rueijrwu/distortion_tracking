"""Reads the general CODE V model (one origin, S1) and traces rays by the rules of the CODE V manual.

It is independent of the C++ trace: every surface is placed by its own commands in the file. Validation use only.
"""
import re
from types import SimpleNamespace
import numpy as np

GLASS = {0: 1.6136816011848667, 2: 1.6880830387886832, 4: 1.6566693361403213,       # surface after CAM_F: index at 850 nm,
         7: 1.6813328684671258, 8: 1.7844976433564883, 10: 1.7083235587739705}      # read from CODE V
DEC = ("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE")


def rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


class Model:
    """Spot 1 (zoom 1, field 2) or spot 2 (zoom 2, field 1). .set() takes the CODE V names, for example set("BDE S2", 5)."""

    def __init__(self, text, spot):
        self.spot, z, f = spot, spot - 1, 2 - spot
        surf, head, zoom, self.label = [], {}, {}, {}
        for part in (p for line in text.splitlines() for p in line.split(";")):
            t = part.split()
            if not t:
                continue
            k = t[0]
            if k in ("SO", "S", "SI"):
                surf.append(SimpleNamespace(c=1 / float(t[1]) if float(t[1]) else 0.0, THI=float(t[2]), dec=dict.fromkeys(DEC, 0.0),
                                            kind="", ret=None, K=0.0, cir=np.inf, mirror="REFL" in t[3:]))
            elif k == "ZOO" and len(t) > 4 and re.fullmatch(r"S\d+", t[2]):
                zoom[t[1], int(t[2][1:])] = t[3 + z]
            elif not surf and k in ("XOB", "YOB"):
                head[k] = float(t[1 + f])
            elif surf and k in DEC:
                surf[-1].dec[k] = float(t[1])
            elif surf and k in ("DAR", "RET"):
                surf[-1].kind, surf[-1].ret = k, int(t[1][1:]) if k == "RET" else None
            elif surf and k == "CIR":
                surf[-1].cir = float(t[1])
            elif surf and k == "K":
                surf[-1].K = float(t[1])
            elif surf and k == "SLB":
                self.label[t[1].strip('"')] = len(surf) - 1
            elif k in ("XOD", "YOD", "ZOD", "GLB", "BEN", "REV"):
                raise ValueError(f"Not supported: {part}")
        for (name, k), v in zoom.items():
            if name in ("THI", "K"): setattr(surf[k], name, float(v))
            elif name == "CUY": surf[k].c = float(v)
            elif name == "RMD": surf[k].mirror = v == "REFL"
            elif name in DEC: surf[k].dec[name] = float(v)
        self.surf, self.led = surf, np.array([head["XOB"], head["YOB"]])
        self.front, self.rear, self.out = (self.label[n] for n in ("CorneaF", "CorneaB", "CorneaF_R"))
        self.stop, self.sensor, self.index = self.label["CAM_SS"], len(surf) - 1, np.ones(len(surf))
        if spot == 2:
            self.index[[self.front, self.rear]] = float(re.search(r"'EYE1'\s+([\d.]+)", text).group(1))
        for k, n in GLASS.items():
            self.index[self.label["CAM_F"] + k] = n
        self.mirror = self.front if spot == 1 else self.rear

    def set(self, name, v):
        """One CODE V command for this spot. The pickups of the file are followed: S5 = S3, and S4 = S3 for P1."""
        k, where, *z = name.split()
        if z and z[0] != f"Z{self.spot}" or where[0] == "F" and where != f"F{3 - self.spot}":
            return
        if k in ("XOB", "YOB"):
            self.led[int(k == "YOB")] = v
            return
        n = int(where[1:])
        s = self.surf[n]
        if k in DEC:
            s.dec[k] = v
        elif k == "THI":
            s.THI = v
            if n == self.front: self.surf[self.rear].THI = -v
        else:
            for q in [n] + ([self.out] + [self.rear] * (self.spot == 1) if n == self.front else []):
                setattr(self.surf[q], {"RDY": "c", "K": "K"}[k], 1 / v if k == "RDY" else v)

    def frames(self):
        o, m = np.array([0.0, 0, -self.surf[0].THI]), np.eye(3)
        org, mat = {0: o}, {0: m}
        for k, s in enumerate(self.surf[1:], 1):
            if s.kind == "RET":
                o, m = org[s.ret], mat[s.ret]
                org[k], mat[k] = o, m
                continue
            o, d = o + m @ [0, 0, self.surf[k - 1].THI], s.dec
            org[k] = o + m @ [d["XDE"], d["YDE"], d["ZDE"]]
            mat[k] = m @ rot("x", -d["ADE"]) @ rot("y", -d["BDE"]) @ rot("z", d["CDE"])
            if s.kind != "DAR":
                o, m = org[k], mat[k]
        return org, mat

    def trace(self, t):
        """Launch tangents (n, 2). Local positions (n, surfaces, 3); NaN for a ray that is lost or blocked by the cornea."""
        t = np.atleast_2d(np.asarray(t, float))
        org, mat = self.frames()
        p = np.tile(np.r_[self.led, -self.surf[0].THI], (len(t), 1))
        d = np.column_stack([t, np.ones(len(t))])
        d /= np.linalg.norm(d, axis=1)[:, None]
        pos, n1 = np.full((len(t), len(self.surf), 3), np.nan), 1.0
        with np.errstate(all="ignore"):
            for k, s in enumerate(self.surf[1:], 1):
                q, e, c, kk, n2 = (p - org[k]) @ mat[k], d @ mat[k], s.c, 1 + s.K, self.index[k]
                q = q - ((q * e).sum(1) if c else q[:, 2] / e[:, 2])[:, None] * e
                if c:
                    a = c * (1 - e[:, 2] ** 2 + kk * e[:, 2] ** 2)
                    b = c * (q[:, 0] * e[:, 0] + q[:, 1] * e[:, 1] + kk * q[:, 2] * e[:, 2]) - e[:, 2]
                    g = c * (q[:, 0] ** 2 + q[:, 1] ** 2 + kk * q[:, 2] ** 2) - 2 * q[:, 2]
                    w = np.sqrt(b * b - a * g) * (1 if k <= self.mirror else -1)
                    q = q + np.where(b * np.sign(w) > 0, (-b - w) / a, g / (w - b))[:, None] * e
                    q[~(c * kk * q[:, 2] < 1)] = np.nan
                q[np.hypot(q[:, 0], q[:, 1]) > (s.cir if k <= self.rear else np.inf)] = np.nan
                nv = np.column_stack([c * q[:, 0], c * q[:, 1], c * kk * q[:, 2] - 1])
                nv /= np.linalg.norm(nv, axis=1)[:, None]
                dn = (e * nv).sum(1)
                if k == self.mirror:
                    e = e - 2 * dn[:, None] * nv
                elif n1 != n2:
                    sg, mu = np.where(dn < 0, -1, 1), n1 / n2
                    e = mu * e + (sg * (np.sqrt(1 - mu * mu * (1 - dn * dn)) - mu * abs(dn)))[:, None] * nv
                n1, pos[:, k] = n2, q
                p, d = org[k] + q @ mat[k].T, e @ mat[k].T
        return pos

    def aim(self, xy, start):
        """Launch tangents of the rays through the points xy of the stop. start: near launch tangents."""
        t, h = np.array(np.broadcast_to(start, np.shape(xy)), float), 1e-6
        for _ in range(12):
            f = [self.trace(t + v)[:, self.stop, :2] for v in ([0, 0], [h, 0], [-h, 0], [0, h], [0, -h])]
            jac = np.stack([(f[1] - f[2]) / (2 * h), (f[3] - f[4]) / (2 * h)], -1)
            t = t - np.linalg.solve(jac, (f[0] - xy)[..., None])[..., 0]
            if np.abs(f[0] - xy).max() < 1e-9:
                return t
        raise RuntimeError("The rays through the stop were not found.")
