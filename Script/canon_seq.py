"""Reads the CODE V model p2_canon_model.seq and traces rays by the rules of the CODE V manual.

Zooms: Z1 = P1 from LED1 (lower), Z2 = P1 from LED2 (upper), Z3 = P2 from LED1, Z4 = P2 from LED2. The source is the only field.
S2 is the origin: the front cornea vertex at A = 0, X = 0 is at (0, 0, THI S3). S1 holds the source: position from S2 =
(XOD, YOD, -THI S1), direction = -ADE, -BDE. XDE = -XOD and YDE = -YOD, so a turn of S1 does not move the source.
S3 is the eye. XOD, YOD of S3: the axes of the eye rotation. Launch tangents are along the axes of S2.


    python Script/canon_seq.py --A -25 --X 0     prints the eye movement and the CRA lines for CODE V at this pose

It is independent of the C++ trace: every surface is placed by its own commands in the file. Validation use only.
"""
import re
from types import SimpleNamespace
import numpy as np

GLASS = {0: 1.6136816011848667, 2: 1.6880830387886832, 4: 1.6566693361403213,       # surface after CAM_F: index at 850 nm,
         7: 1.6813328684671258, 8: 1.7844976433564883, 10: 1.7083235587739705}      # read from CODE V
DEC = ("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE")
PIVOT = ("XOD", "YOD", "ZOD")                           # the point that a decentered surface turns about
EYE = [f"{n} S3" for n in DEC]                          # the eye movement in the file
CASES = {  # eye pose X' Y' Z' V A T along the axes of S2, and changed parameters (names of canon_rig.py)
    "G1": ((0.8, 0.6, -1.2, 8, 10, 15), {}),
    "G2": ((-1.2, -0.7, 1.5, -9, -12, -20), {}),
    "G3": ((0.5, -0.4, -0.6, 4, -5, -10), {
        "led1.x": 0.6, "led1.y": -9.2, "led1.z": -39.5, "led2.x": 0.5, "led2.y": 11.9, "led2.z": -38.0, "camera.x": -69.1, "camera.y": 0.4,
        "camera.z": -63.9, "camera.ade": -0.55, "camera.bde": -53.2, "pivot.x": 0.4, "pivot.y": -0.2, "cornea.z": -13.6, "front.radius": 7.7,
        "front.conic": -0.35, "rear.radius": 4.5, "rear.conic": -0.1, "eye.thickness": 0.5}),
    "G4": ((-0.5, 0.5, 0.8, -6, 8, 12), {
        "rear.radius": 6.5, "rear.conic": -0.3, "rear.x": 0.12, "rear.y": -0.08, "rear.ade": 1.5, "rear.bde": -2.0}),
    "E1": ((0, 0, 0, 0, 19, 0), {}),                    # some P1 rays are outside the front edge
    "E2": ((0, 0, 0, 0, 57, 0), {})}                    # P2 near the front edge. All P1 rays are outside it


def rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


class Model:
    """Spot 1 or 2 (P1, P2) from LED 1 or 2 (default: P1 from LED1, P2 from LED2)."""

    def __init__(self, text, spot, led=None):
        self.spot, self.led = spot, led or spot
        self.zoom = 2 * (spot - 1) + self.led
        z, text = self.zoom - 1, text.replace("\r\n", "\n").replace("&\n", " ")
        surf, head, zoom, self.label = [], {}, {}, {}
        for part in (p for line in text.splitlines() for p in line.split(";")):
            t = part.split()
            if not t:
                continue
            k = t[0]
            if k in ("SO", "S", "SI"):
                surf.append(SimpleNamespace(c=1 / float(t[1]) if float(t[1]) else 0.0, THI=float(t[2]), dec=dict.fromkeys(DEC + PIVOT, 0.0),
                                            kind="", ret=None, K=0.0, cir=np.inf, mirror="REFL" in t[3:]))
            elif k == "ZOO" and len(t) > 4 and re.fullmatch(r"S\d+", t[2]):
                zoom[t[1], int(t[2][1:])] = t[3 + z]
            elif not surf and k in ("XOB", "YOB"):
                head[k] = float(t[1])
            elif surf and k in DEC + PIVOT:
                surf[-1].dec[k] = float(t[1])
            elif surf and k in ("DAR", "RET"):
                surf[-1].kind, surf[-1].ret = k, int(t[1][1:]) if k == "RET" else None
            elif surf and k == "CIR":
                surf[-1].cir = float(t[1])
            elif surf and k == "K":
                surf[-1].K = float(t[1])
            elif surf and k == "SLB":
                self.label[t[1].strip('"')] = len(surf) - 1
            elif k in ("GLB", "BEN", "REV"):
                raise ValueError(f"Not supported: {part}")
        for (name, k), v in zoom.items():
            if name in ("THI", "K", "CIR"): setattr(surf[k], {"CIR": "cir"}.get(name, name), float(v))
            elif name == "CUY": surf[k].c = float(v)
            elif name == "RMD": surf[k].mirror = v == "REFL"
            elif name in DEC + PIVOT: surf[k].dec[name] = float(v)
        self.surf = surf
        if head != {"XOB": 0, "YOB": 0}:
            raise ValueError("The source is not on the axis of S0.")
        self.front, self.rear, self.out = (self.label[n] for n in ("CorneaF", "CorneaB", "CorneaF_R"))
        self.stop, self.sensor, self.index = self.label["CAM_SS"], len(surf) - 1, np.ones(len(surf))
        if spot == 2:
            self.index[[self.front, self.rear]] = float(re.search(r"'EYE1'\s+([\d.]+)", text).group(1))
        for k, n in GLASS.items():
            self.index[self.label["CAM_F"] + k] = n
        self.mirror = self.front if spot == 1 else self.rear

    def values(self, p, pose):
        """The parameters p of canon_rig.py and the eye pose as CODE V commands for this zoom."""
        i, z = f"led{self.led}", f"Z{self.zoom}"
        x, y, w = (p[f"{i}.{a}"] for a in "xyz")
        q = {**dict(zip(EYE, pose)), "XOD S3": p["pivot.x"], "YOD S3": p["pivot.y"],
             f"XDE S1 {z}": -x, f"YDE S1 {z}": -y, f"XOD S1 {z}": x, f"YOD S1 {z}": y, f"THI S1 {z}": -w, "XDE S8": p["camera.x"], "YDE S8": p["camera.y"], "THI S7": p["camera.z"],
             "ADE S8": p["camera.ade"], "BDE S8": p["camera.bde"], "THI S3": p["cornea.z"],
             "RDY S4": p["front.radius"], "K S4": p["front.conic"]}
        if self.spot == 2:                              # Z4 has pickups to Z3 for the shape of the rear surface
            q.update({"RDY S5 Z3": p["rear.radius"], "K S5 Z3": p["rear.conic"], "THI S4 Z3": p["eye.thickness"], f"XDE S5 {z}": p["rear.x"],
                      f"YDE S5 {z}": p["rear.y"], f"ADE S5 {z}": p["rear.ade"], f"BDE S5 {z}": p["rear.bde"]})
        return q

    def put(self, values):
        """Carry out the commands of values(). The pickups of the file are followed: S6 = S4, and S5 = S4 for P1."""
        for name, v in values.items():
            k, n = name.split()[0], int(name.split()[1][1:])
            if k in DEC + PIVOT:
                self.surf[n].dec[k] = v
            elif k == "THI":
                self.surf[n].THI = v
                if n == self.front: self.surf[self.rear].THI = -v
            else:
                for q in [n] + ([self.out] + [self.rear] * (self.spot == 1) if n == self.front else []):
                    setattr(self.surf[q], {"RDY": "c", "K": "K"}[k], 1 / v if k == "RDY" else v)
        self.surf[self.rear].kind = "DAR"               # the front frame stays when the rear surface has an offset or a tilt
        return self

    def source(self, t):
        """Launch tangents along the axes of the source (S0) for tangents along the axes of S2."""
        d = np.column_stack([t, np.ones(len(t))]) @ self.frames()[1][2].T
        return d[:, :2] / d[:, 2:]

    def place(self):
        """The LED (x, y, z) along the axes of S2, from S2."""
        org, mat = self.frames()
        return -org[2] @ mat[2]

    def frames(self):
        o, m = np.zeros(3), np.eye(3)
        org, mat = {0: o}, {0: m}
        for k, s in enumerate(self.surf[1:], 1):
            if s.kind == "RET":
                o, m = org[s.ret], mat[s.ret]
                org[k], mat[k] = o, m
                continue
            o, d = o + m @ [0, 0, self.surf[k - 1].THI], s.dec
            turn = rot("x", -d["ADE"]) @ rot("y", -d["BDE"]) @ rot("z", d["CDE"])
            pivot = np.array([d[n] for n in PIVOT])
            shift = [d["XDE"], d["YDE"], d["ZDE"]] + pivot - turn @ pivot
            org[k], mat[k] = o + m @ shift, m @ turn
            if s.kind != "DAR":
                o, m = org[k], mat[k]
        return org, mat

    def trace(self, t, edges=True):
        """Launch tangents (n, 2). Local positions (n, surfaces, 3). NaN: the ray is lost, or blocked by an edge before the sensor
        other than the stop."""
        t = np.atleast_2d(np.asarray(t, float))
        org, mat = self.frames()
        p, d = np.zeros((len(t), 3)), np.column_stack([self.source(t), np.ones(len(t))])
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
                q[np.hypot(q[:, 0], q[:, 1]) > (s.cir if edges and k not in (self.stop, self.sensor) else np.inf)] = np.nan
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


def chief_start(text, spot, led, launch):
    """CRA line: the search for the chief ray of this zoom starts at `launch`. S1 is at the source, so CODE V reads tangents."""
    m = Model(text, spot, led)
    x, y = m.source(np.atleast_2d(launch))[0]
    return f"CRA W1 F1 Z{m.zoom} S{m.stop} 0 0 {x:.6f} {y:.6f}"


def main():
    import argparse
    from pathlib import Path
    from canon_rig import Rig
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in "AXYZVT":
        ap.add_argument(f"--{n}", type=float, default=0.0)
    q, rig = vars(ap.parse_args()), Rig()
    text = (Path(__file__).resolve().parents[1] / "codev_finite_pupil" / "p2_canon_model.seq").read_bytes().decode("latin-1")
    m = rig.model(1)
    m.pivot = 0.0, 0.0                                  # the file has the rotation axis in XOD, YOD of S3
    for name, v in zip(EYE, m.pose(**q)):
        print(name, repr(float(v)))
    for spot in (1, 2):
        for led in (1, 2):
            r = rig.model(spot, led=led).spots(**q)
            print(f"! Z{2 * spot + led - 2}: the cornea edge blocks light" if r["status"] else chief_start(text, spot, led, r["launch"]))


if __name__ == "__main__":
    main()
