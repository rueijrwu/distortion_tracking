"""CODE V check of the P2 forward model with the full Canon lens (zoom Z2, field F1). CURRENT_PLAN.md, Section 22.

Subcommands: selftest (G0), zero (G1), validate (G2).
selftest does not use CODE V. All output goes to runs/canon_p2.
"""

import argparse
import csv
import gc
import gzip
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "codev_finite_pupil" / "p2_canon_model.seq"
STAGED = ROOT / "codev_finite_pupil" / "fp_staging"
OUT = ROOT / "runs" / "canon_p2"
MODEL_SHA256 = "8d652d880ca88fcbe7555df9b4cdfdca88733d8cad2e1db4bea530295f66e1d1"

R_STOP = 1.28879093963221
PITCH = 0.0055
U_X = (0.9992797235760056, 0.0011054350657949403, -0.037931676250558925)
S_SCALE = -92.07417459634213
DF_R, DF_M = 109.41887212250494, 110.90223262731891
RP_R, RP_M = 1.7857142857142858, 1.8493001425391178
S9_CALC = 25.37241481075184
ELL_SCALE = 1 - 1e-6  # sets V and G and the fill grid: no ray lies exactly on the edge of S16
CHIEF0 = np.array([-0.086409071211822, -0.433784452295350])
STAGED_LED = (0.22584088595733937, 11.544304482357505, 24.1165046392973)
A_MAX = 25.0  # deg: CODE V never gets a larger eye rotation
WIDE = [(a, x) for a in (-25.0, -12.5, 12.5, 25.0) for x in (-1.5, 0.0, 1.0)]  # poses 201-212 (22.3)
RUN = [28, 201, 203, 210, 212, 25, 30, 1, 6, 37, 42, 202, 204, 205, 206, 207, 208, 209, 211]  # in this order
F_POSES = (28, 212)
GLASS_SURF = (10, 12, 14, 17, 18, 20)
PRED_INDEX = {10: 1.6136816011848667, 12: 1.6880830387886832, 14: 1.6566693361403213,  # read from CODE V, 22.2
              17: 1.6813328684671258, 18: 1.7844976433564883, 20: 1.7083235587739705}
CONTROLS = {8001: (-0.024093438682, -0.163042920819, -4),
            8002: (-0.024095806275, -0.163130460534, 5),
            8003: (2.913590928788, -0.433784452295, 4),
            8004: (-0.025599901015, -0.230261964078, 5),
            8005: (0.134866344994798, -0.349096982805211, 6),
            8006: (-0.0279, -0.4779, 10),
            8007: (-0.0399, -0.5511, 6),
            8008: (-0.114, -0.422, 10)}
# Raw columns of macro A
COL = {n: i for i, n in enumerate(
    "id rt rs rer bls tx ty x4 y4 x5 y5 x6 y6 x9 y9 sx sy x16 y16 x22 y22 l22 m22 xr yr".split())}
POS = [COL[c] for c in "x4 y4 x5 y5 x6 y6 x9 y9 x16 y16 x22 y22".split()]
SLOPE = [COL["sx"], COL["sy"]]


# ---------------------------------------------------------------- small helpers
def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def replace_retry(tmp, path):
    for k in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == 19:
                raise
            time.sleep(0.5)


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    replace_retry(tmp, path)


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def write_json(path, obj):
    write_atomic(path, json.dumps(plain(obj), indent=1))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def top(x):
    """Largest value. Empty input gives infinity and NaN stays NaN, so that a limit check fails."""
    x = np.asarray(x, float)
    return float(np.max(x)) if x.size else float("inf")


def unlink_retry(path):
    for k in range(20):
        try:
            Path(path).unlink()
            return
        except PermissionError:
            if k == 19:
                raise
            time.sleep(0.5)


def g17(x):
    return f"{float(x) + 0.0:.17g}"


class Checks:
    """Named checks: measured value, limit, PASS or FAIL."""

    def __init__(self):
        self.items = {}

    def add(self, name, value, limit, ok):
        self.items[name] = {"value": plain(value), "limit": limit, "result": "PASS" if ok else "FAIL"}
        return bool(ok)

    def le(self, name, value, limit):
        return self.add(name, value, f"<= {limit}", np.isfinite(value) and value <= limit)

    def eq(self, name, value, want):
        return self.add(name, value, f"== {want}", value == want)

    def failed(self, skip=()):
        return [n for n, c in self.items.items()
                if c["result"] == "FAIL" and not any(n.startswith(s) for s in skip)]


# ---------------------------------------------------------------- model file
def parse_model(text):
    surf, zoo, head = [], {}, {}
    for line in text.splitlines():
        t = line.replace(";", " ").split()
        if not t:
            continue
        k = t[0]
        if k in ("SO", "S", "SI"):
            surf.append({"R": float(t[1]), "THI": float(t[2]), "extra": t[3:]})
        elif k == "ZOO" and len(t) >= 4 and t[1] == "EPD":
            zoo["EPD", ""] = [float(v) for v in t[2:4]]
        elif k == "ZOO" and len(t) >= 5 and t[1] == "RMD":
            zoo["RMD", t[2]] = t[3:5]
        elif k == "ZOO" and len(t) >= 5:
            zoo[t[1], t[2]] = [float(v) for v in t[3:5]]
        elif not surf and k in ("XOB", "YOB", "EPD", "CA", "WL"):
            head[k] = t[1:]
        elif surf and not zoo:
            if k in ("XDE", "ADE", "XOD"):
                surf[-1].update({t[i]: float(t[i + 1]) for i in range(0, len(t), 2)})
            elif k in ("CIR", "K"):
                surf[-1][k] = float(t[1])
            elif k == "STO":
                surf[-1]["STO"] = True
            elif k == "RET":
                surf[-1]["RET"] = t[1]
    z = 1  # zoom Z2
    n = len(surf)
    m = SimpleNamespace(surf=surf, zoo=zoo, head=head)
    m.thi = np.array([s["THI"] for s in surf])
    m.c = np.array([0.0 if s["R"] == 0 else 1.0 / s["R"] for s in surf])
    m.K = np.array([s.get("K", 0.0) for s in surf])
    for (name, key), v in zoo.items():
        if key.startswith("S") and name in ("THI", "CUY", "K"):
            {"THI": m.thi, "CUY": m.c, "K": m.K}[name][int(key[1:])] = v[z]
    m.xob, m.yob = float(head["XOB"][0]), float(head["YOB"][0])
    m.stop = [i for i in range(n) if surf[i].get("STO")]
    m.cir = {i: surf[i]["CIR"] for i in range(n) if "CIR" in surf[i]}
    m.xod = surf[3]["XOD"]
    m.dec8 = np.array([surf[8][c] for c in ("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE")])
    m.epd = zoo["EPD", ""][z]
    m.vig = {(f, v): zoo[v, f][z] for f in ("F1", "F2") for v in ("VUY", "VLY", "VUX", "VLX")}
    m.n_eye = float(re.search(r"'EYE1'\s+([\d.]+)", text).group(1))
    m.n = dict(PRED_INDEX)
    return m


def check_model_table(m):
    """Compare the parsed file with the table of 22.2. Return the list of differences."""
    thi = [38.38040736412599, -14.19053904328213, 14.19053904328213, -14.19053904328213, 0.55,
           -0.55, 0.0, -63.51843190963585, 0.0, 24.21582086309779, -4.5, -2.4, -4.35, -0.92, -1.4,
           -6.75, -4.95, -1.1, -5.7, -0.15, -3.0, -81.14348965346134, 0.0]
    rad = {4: 7.880402425807968, 6: 7.880402425807968, 10: -34.3, 11: -247.65, 12: -21.51,
           13: -40.31, 14: -78.44, 15: -15.32, 17: 15.83, 18: -135.97, 19: 21.24, 20: -162.15,
           21: 49.97}
    curv = np.zeros(23)
    for k, r in rad.items():
        curv[k] = 1.0 / r
    curv[5] = 0.2415458937198068
    conic = np.zeros(23)
    conic[[4, 6]] = -0.2623181731074862
    glass = {10: "1.6228:57.", 12: "1.70154:41.2", 14: "1.6727:32.1", 17: "1.69895:30.1",
             18: "1.79952:42.2", 20: "1.72:50.2"}
    bad = []

    def same(name, a, b):
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            bad.append(name)
    same("surfaces", len(m.surf), 23)
    if bad:
        return bad
    same("THI", m.thi, thi)
    same("CUY", m.c, curv)
    same("K", m.K, conic)
    same("CIR", sorted(m.cir.items()), [(4, 7.0), (5, 7.0), (16, R_STOP)])
    same("STO", m.stop, [16])
    same("LED", (m.xob, m.yob), (0.6738393354968411, 11.56094409395431))
    same("XOD", m.xod, 0.6836299138790195)
    same("S8", m.dec8, (-88.69910933556768, 0.094534699166976, 0.0,
                        -0.1499687410190469, -53.60442833998614, 0.4598432158696951))
    same("RET", m.surf[7].get("RET") == "S2", True)
    same("CA", m.head["CA"] == ["APE"], True)
    same("EPD", m.zoo["EPD", ""], [0.158885, 0.0701085])
    same("eye index", m.n_eye, 1.484978)
    same("glass", all(m.surf[k]["extra"][:1] == [g] for k, g in glass.items()), True)
    same("RMD", m.zoo["RMD", "S4"] == ["REFL", "REFR"] and m.zoo["RMD", "S5"] == ["REFR", "REFL"], True)
    return bad


# ---------------------------------------------------------------- independent trace (22.4)
def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
                     "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def cv_rot(ade, bde, cde):
    return rot("x", -ade) @ rot("y", -bde) @ rot("z", cde)


def pose_s3(a, x):
    """XDE, YDE, ZDE, ADE, BDE, CDE of S3 for angle a (deg) and translation x (mm)."""
    return np.array([x * U_X[0], x * U_X[1], x * U_X[2], 0.0, a, 0.0])


def frames(m, s3, xod=None, ret=True):
    xod = m.xod if xod is None else xod
    ez, off = np.array([0, 0, 1.0]), np.array([xod, 0, 0])
    org, mat = {}, {}
    o2 = m.thi[1] * ez
    m3 = cv_rot(*s3[3:])
    o3 = o2 + m.thi[2] * ez + s3[:3] + off - m3 @ off
    org[4] = o3 + m3 @ (m.thi[3] * ez)
    org[5] = org[4] + m3 @ (m.thi[4] * ez)
    org[6] = org[5] + m3 @ (m.thi[5] * ez)
    mat[4] = mat[5] = mat[6] = m3
    o7, m7 = (o2, np.eye(3)) if ret else (org[6] + m3 @ (m.thi[6] * ez), m3)
    m8 = m7 @ cv_rot(*m.dec8[3:])
    org[9] = o7 + m7 @ (m.thi[7] * ez + m.dec8[:3]) + m8 @ (m.thi[8] * ez)
    mat[9] = m8
    for k in range(10, 23):
        org[k] = org[k - 1] + m8 @ (m.thi[k - 1] * ez)
        mat[k] = m8
    return org, mat


def trace(m, s3, t, upto=22, xod=None, ret=True):
    """Trace launches t (n, 2). Return local positions pos[k], directions dir[k] and class rt."""
    t = np.atleast_2d(np.asarray(t, float))
    org, mat = frames(m, s3, xod, ret)
    p = np.tile([m.xob, m.yob, -m.thi[0]], (len(t), 1))
    d = np.column_stack([t, np.ones(len(t))])
    d /= np.linalg.norm(d, axis=1)[:, None]
    pos, dirs, rt, n1 = {}, {}, np.zeros(len(t), int), 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in (4, 5, 6, *range(9, 23)):
            if k > upto:
                break
            q, e = (p - org[k]) @ mat[k], d @ mat[k]
            q = q - (q[:, 2] / e[:, 2])[:, None] * e
            q[:, 2] = np.where(np.isfinite(q[:, 0]), 0.0, np.nan)
            c, kk = m.c[k], m.K[k]
            if c != 0:
                a = c * (e[:, 0] ** 2 + e[:, 1] ** 2 + (1 + kk) * e[:, 2] ** 2)
                b = c * (q[:, 0] * e[:, 0] + q[:, 1] * e[:, 1]) - e[:, 2]
                g = c * (q[:, 0] ** 2 + q[:, 1] ** 2)
                root = np.sqrt(b * b - a * g)
                # Crossing on the side that the light comes from. It must be on the vertex half (22.4).
                q = q + (g / (-b + root if k < 6 else -b - root))[:, None] * e
                q[~(c * (1 + kk) * q[:, 2] < 1)] = np.nan
            n2 = m.n_eye if k == 4 else m.n[k] if k in GLASS_SURF else n1 if k == 5 else 1.0
            if k == 5 or n1 != n2:
                nv = np.column_stack([c * q[:, 0], c * q[:, 1], c * (1 + kk) * q[:, 2] - 1])
                nv /= np.linalg.norm(nv, axis=1)[:, None]
                dn = (e * nv).sum(1)
                if k == 5:
                    e = e - 2 * dn[:, None] * nv
                else:
                    nv = nv * np.where(dn < 0, -1, 1)[:, None]
                    dn, mu = abs(dn), n1 / n2
                    e = mu * e + (np.sqrt(1 - mu * mu * (1 - dn * dn)) - mu * dn)[:, None] * nv
                e = e / np.linalg.norm(e, axis=1)[:, None]
            n1 = n2
            bad = ~(np.isfinite(q).all(1) & np.isfinite(e).all(1))
            clip = np.hypot(q[:, 0], q[:, 1]) > m.cir.get(k, np.inf)
            rt = np.where((rt == 0) & bad, k, np.where((rt == 0) & clip, -k, rt))
            pos[k], dirs[k] = q, e
            p, d = org[k] + q @ mat[k].T, e @ mat[k].T
    return SimpleNamespace(pos=pos, dir=dirs, rt=rt, t=t)


def slopes9(tr):
    return tr.dir[9][:, :2] / tr.dir[9][:, 2:]


def crossing(m, s3, t, kind):
    tr = trace(m, s3, t, 16 if kind == "s16" else 9)
    if kind == "s16":
        return tr.pos[16][:, :2]
    if kind == "s9":
        return tr.pos[9][:, :2]
    return tr.pos[9][:, :2] - (S9_CALC - m.thi[9]) * slopes9(tr)  # matched pupil point p'


def value_jac(m, s3, t, kind, h=1e-6):
    n = len(t)
    dx, dy = np.array([h, 0]), np.array([0, h])
    q = crossing(m, s3, np.concatenate([t, t + dx, t - dx, t + dy, t - dy]), kind).reshape(5, n, 2)
    return q[0], np.stack([(q[1] - q[2]) / (2 * h), (q[3] - q[4]) / (2 * h)], axis=2)


def solve2(jac, rhs):
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    return np.column_stack([jac[:, 1, 1] * rhs[:, 0] - jac[:, 0, 1] * rhs[:, 1],
                            jac[:, 0, 0] * rhs[:, 1] - jac[:, 1, 0] * rhs[:, 0]]) / det[:, None]


def aim(m, s3, target, start, kind="s16"):
    """Newton solution of crossing == target. Rays that do not converge become NaN."""
    target = np.atleast_2d(np.asarray(target, float))
    t = np.atleast_2d(np.asarray(start, float)).copy()
    for _ in range(40):
        q, jac = value_jac(m, s3, t, kind)
        res = q - target
        open_ = ~(np.abs(res).max(1) < 1e-11)
        if not open_.any():
            return t
        if not np.isfinite(res[open_]).any():
            break
        with np.errstate(invalid="ignore", divide="ignore"):
            t[open_] -= solve2(jac[open_], res[open_])
    t[open_] = np.nan
    return t


def aim_from(m, s3, target, ref, kind="s16"):
    q, jac = value_jac(m, s3, ref[None], kind)
    rhs = np.asarray(target) - q[0]
    return aim(m, s3, target, ref + solve2(np.repeat(jac, len(rhs), 0), rhs), kind)


def chief_ray(m, a, x, kind="s16"):
    steps = 80 if abs(a) > 10 else 8
    t = CHIEF0[None].copy()
    for k in range(1, steps + 1):
        t = aim(m, pose_s3(a * k / steps, x * k / steps), [[0.0, 0.0]], t, "s9")
    if kind != "s9":
        t = aim(m, pose_s3(a, x), [[0.0, 0.0]], t, kind)
    if not np.isfinite(t).all():
        raise RuntimeError(f"No chief ray at A={a}, X={x}")
    return t[0]


def edges(m, s3, t0):
    """Half-widths hy+, hy-, hx+, hx- in launch tangent."""
    e = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]], float)
    goal = R_STOP

    def rad(h):
        return np.hypot(*crossing(m, s3, t0 + h[:, None] * e, "s16").T)
    _, jac = value_jac(m, s3, t0[None], "s16")
    h = R_STOP / np.linalg.norm(e @ jac[0].T, axis=1)
    for _ in range(40):
        f = rad(h) - goal
        if np.abs(f).max() < 1e-11:
            return h
        h = h - f * 2e-6 / (rad(h + 1e-6) - rad(h - 1e-6))
    raise RuntimeError("Edge search did not converge")


def object_distance(m, s3):
    """L = THI S0 + ENP of a pose from two paraxial rays (22.8).

    The axial distance to the next surface is the z of its vertex in the frame of the surface. Only S2-S3 and
    S6-S7 (RET S2) differ from THI.
    """
    org, mat = frames(m, s3)
    o2, axis, thi = np.array([0, 0, m.thi[1]]), mat[6][:, 2], m.thi.copy()
    thi[2] = (org[4] - m.thi[3] * axis - o2)[2]
    thi[6] = (o2 - org[6]) @ axis

    def run(y, u):
        n = 1.0
        for k in range(1, 16):
            n2 = {4: m.n_eye, 5: -m.n_eye, 6: -1.0}.get(k, m.n.get(k) and -m.n[k])
            if n2 is None:
                n2 = -1.0 if k > 6 else n
            u = (n * u - y * (n2 - n) * m.c[k]) / n2
            n = n2
            y = y + thi[k] * u
        return y
    return m.thi[0] + run(0.0, 1.0) / run(1.0, 0.0)


def pred_factors(m, h, s3):
    return 1 - h * object_distance(m, s3) / (m.epd / 2)


def solid(t):
    return (1 + t[..., 0] ** 2 + t[..., 1] ** 2) ** -1.5


def omega_vig(h, t0):
    return np.pi / 4 * (h[2] + h[3]) * (h[0] + h[1]) * solid(np.asarray(t0))


def ell_points(h, u, v):
    return ELL_SCALE * np.column_stack([np.where(u >= 0, h[2], h[3]) * u, np.where(v >= 0, h[0], h[1]) * v])


def ell_fill(m, s3, t0, h):
    i, j = np.meshgrid(np.arange(-220, 221), np.arange(-220, 221), indexing="ij")
    keep = i * i + j * j <= 220 ** 2
    i, j = i[keep], j[keep]
    rt = trace(m, s3, t0 + ell_points(h, i / 200, j / 200)).rt
    inside = i * i + j * j <= 200 ** 2
    return (float(((rt == -16) & inside).sum() / inside.sum()),
            float(((rt == 0) & ~inside).sum() / (rt == 0).sum()))


def moments(xy, w):
    c = (w[:, None] * xy).sum(0) / w.sum()
    return c, 2000 * np.sqrt((w * ((xy - c) ** 2).sum(1)).sum() / w.sum())  # mm, um


# ---------------------------------------------------------------- staged inputs
def load_poses():
    with open(STAGED / "input" / "poses.csv", newline="") as f:
        out = {int(r["pose"]): SimpleNamespace(id=int(r["pose"]), set=r["set"], recording=r["recording"],
                                               A=float(r["A_deg"]), X=float(r["X_mm"]))
               for r in csv.DictReader(f)}
    for i, (a, x) in enumerate(WIDE, 201):
        out[i] = SimpleNamespace(id=i, set="wide", recording="", A=a, X=x)
    return out


def load_staged():
    data = np.genfromtxt(STAGED / "expected" / "C3_rays_P2.csv", delimiter=",", names=True)
    data = data[np.abs(data["Df"] - DF_R) < 1e-9]
    out = {}
    for p in range(1, 51):
        d = data[data["pose"] == p]
        if len(d) != 61 or np.any(d["error"] != 0):
            raise RuntimeError(f"Staged table: pose {p} has {len(d)} usable rays, not 61")
        out[p] = d
    return out


def staged_launch(d):
    return np.column_stack([(d["bench_x"] - STAGED_LED[0]) / STAGED_LED[2],
                            (d["bench_y"] - STAGED_LED[1]) / STAGED_LED[2]])


STAGED_COLS = ("front1_x", "front1_y", "rear_x", "rear_y", "front2_x", "front2_y", "p_x", "p_y",
               "si_x", "si_y")


def family_r(p, s):
    return S_SCALE * (s + p / DF_R)


def staged_values(p4, p5, p6, p9, s9):
    return np.column_stack([p4, p5, p6, p9, family_r(p9, s9)])


def staged_error(values, d):
    """Largest coordinate error (mm) against the staged table. Lost rays give infinity."""
    err = np.abs(values - np.column_stack([d[c] for c in STAGED_COLS]))
    return float("inf") if not np.isfinite(err).all() else float(err.max())


def staged_from_trace(tr):
    return staged_values(*(tr.pos[k][:, :2] for k in (4, 5, 6, 9)), slopes9(tr))


# ---------------------------------------------------------------- ray sets (22.5)
def disk():
    d = np.loadtxt(STAGED / "input" / "pupil_dense.csv", delimiter=",", skiprows=1)
    return d / RP_R


def ring_set(rings, angles):
    x, w = np.polynomial.legendre.leggauss(rings)
    rr = np.repeat(np.sqrt((x + 1) / 2), angles)
    th = np.tile((np.arange(angles) + 0.5) * 2 * np.pi / angles, rings)
    return np.column_stack([rr * np.cos(th), rr * np.sin(th)]), np.repeat(w / 2 / angles, angles)


class Context:
    def __init__(self, out=OUT, indices=None):
        self.out = Path(out)
        self.model_bytes = MODEL.read_bytes()
        if sha(self.model_bytes) != MODEL_SHA256:
            raise SystemExit("STOP: the model file does not have the approved hash.")
        self.m = parse_model(self.model_bytes.decode("ascii"))
        if indices:
            self.m.n = {int(k): float(v) for k, v in indices.items()}
        self.poses, self.staged, self.disk = load_poses(), load_staged(), disk()
        self._geo, self._launch = {}, {}

    def geo(self, pid):
        """Predicted chief ray and edges of a pose."""
        if pid not in self._geo:
            p = self.poses[pid]
            s3 = pose_s3(p.A, p.X)
            t0 = chief_ray(self.m, p.A, p.X)
            h = edges(self.m, s3, t0)
            self._geo[pid] = SimpleNamespace(s3=s3, t0=t0, h=h, vig=pred_factors(self.m, h, s3))
        return self._geo[pid]

    def launch(self, pid, with_f=False):
        key = (pid, with_f)
        if key in self._launch:
            return self._launch[key]
        g, m = self.geo(pid), self.m
        parts = []

        def add(name, first, t, uv=None, w=None):
            n = len(t)
            parts.append((np.full(n, name), np.arange(first, first + n), t,
                          np.full((n, 2), np.nan) if uv is None else uv, np.zeros(n) if w is None else w))

        def stop_set(name, first, uv, w=None):
            add(name, first, aim_from(m, g.s3, uv * R_STOP, g.t0), uv, w)
        ang = np.radians(np.arange(72) * 5.0)
        circle = np.column_stack([np.cos(ang), np.sin(ang)])
        add("C", 0, g.t0[None], np.zeros((1, 2)), np.ones(1))
        if pid <= 50:
            add("B", 7001, staged_launch(self.staged[pid]))
        if pid == 28:
            for i, (tx, ty, _) in CONTROLS.items():
                add("K", i, np.array([[tx, ty]]))
        stop_set("Q", 1001, *ring_set(6, 16))
        stop_set("T", 2001, *ring_set(3, 12))
        stop_set("D", 3001, self.disk * (1 - 1e-6), np.full(len(self.disk), 1 / len(self.disk)))
        stop_set("E", 5001, circle * 0.999)
        stop_set("E", 5101, circle * 1.001)
        add("V", 6001, g.t0 + ell_points(g.h, circle[:, 0], circle[:, 1]), circle)
        if with_f:
            k = np.arange(-40, 41)
            i, j = (a.ravel() for a in np.meshgrid(k, k, indexing="ij"))
            keep = i * i + j * j <= 1600
            uv = np.column_stack([i[keep], j[keep]]) / 40 * (1 - 1e-6)
            stop_set("F", 10001, uv, np.full(len(uv), 1 / len(uv)))
        add("G", 20001, g.t0 + 1.10 * ell_points(g.h, self.disk[:, 0], self.disk[:, 1]), 1.10 * self.disk)
        names, ids, t, uv, w = (np.concatenate(c) for c in zip(*parts))
        ok = np.isfinite(t).all(1)
        lst = SimpleNamespace(set=names[ok], id=ids[ok], t=t[ok], uv=uv[ok], w=w[ok], lost=names[~ok])
        lst.sha = sha(launch_text(lst.id, lst.t).encode())
        self._launch[key] = lst
        return lst


def launch_text(ids, t):
    return "".join(f"{i} {g17(a)} {g17(b)}\n" for i, (a, b) in zip(ids, t))


def predicted_rows(tr, ids):
    """Rows with the layout of macro A, computed by the Python trace."""
    n = len(ids)
    rows = np.full((n, 25), 999.0)
    rows[:, 0], rows[:, 1] = ids, tr.rt
    rows[:, 2] = rows[:, 3] = np.maximum(tr.rt, 0)
    rows[:, 4] = np.maximum(-tr.rt, 0)
    rows[:, 5:7] = tr.t
    for k, c in ((4, "x4"), (5, "x5"), (6, "x6"), (9, "x9"), (16, "x16"), (22, "x22")):
        rows[:, COL[c]:COL[c] + 2] = tr.pos[k][:, :2]
    rows[:, 15:17] = slopes9(tr)
    rows[:, 21:23] = tr.dir[22][:, :2]
    rows[:, 23:25] = tr.pos[22][:, :2]
    return rows


# ---------------------------------------------------------------- macros (22.11)
F25 = 'Q"' + " ".join(["'3e.22e'"] * 25) + '"'
F17 = 'Q"' + " ".join(["'3e.22e'"] * 17) + '"'
NUMBER = r"-?\d+(\.\d+)?([eE][+-]?\d+)?"
LANGUAGE = [re.compile(p) for p in (
    r"LCL NUM( \^\w+(\(\d+\))?)+", r"OUT [NY]", r"\^\w+(\(\d+\))? == [^;]+",
    r'OPE (OLD|NEW) U\^[12] "[^"]+"', r"WRI U\^1 [^;]+", r"REA U\^2 \^id \^tx \^ty",
    r"FOR \^i 1 \d+ 1", r"END FOR", r"IF [^;]+", r"ELSE", r"END IF", r"CLO U\^[12]", r"RTN",
    r"RSI R[1-5] F1 Z2")]
LENS_CMD = [re.compile(p) for p in (
    rf"(XDE|YDE|ZDE|BDE) S3 {NUMBER}", r"SET VIG N Y",
    rf"CRA W1 Z2 F1 0 0 {NUMBER} {NUMBER}", r"DEL CRA W1 Z2 F1")]
FACTOR_CMD = re.compile(rf"(V[UL][XY]) (F[12]) Z2 ({NUMBER})")


def check_macro(text, m, allow_zero=False):
    for line in (s.strip() for s in text.splitlines()):
        if line.startswith("BDE S3 ") and abs(float(line[7:])) > A_MAX:
            raise ValueError(f"Eye rotation above {A_MAX} deg: {line!r}")
        if not line or any(p.fullmatch(line) for p in LANGUAGE + LENS_CMD):
            continue
        f = FACTOR_CMD.fullmatch(line)
        if f and (float(f[3]) == m.vig[f[2], f[1]] or (allow_zero and f[2] == "F1" and float(f[3]) == 0)):
            continue
        raise ValueError(f"Macro line is not allowed: {line!r}")
    return text


def macro_a(m, s3, launch_file, out_file, n):
    head = ["(XDE S3)", "(YDE S3)", "(ZDE S3)", "(ADE S3)", "(BDE S3)", "(CDE S3)", "(XOD S3)",
            "(THI S2)", "(THI S3)", "(THI S9)", "^ox", "^oy", "^d", "(CIR S4)", "(CIR S5)", "(CIR S16)",
            "(EPD Z2)", "(VUX F1 Z2)", "(VLX F1 Z2)", "(VUY F1 Z2)", "(VLY F1 Z2)", "(ENP Z2)"]
    names = "x4 y4 x5 y5 x6 y6 x9 y9 sx sy xs ys xi yi li mi".split()
    lines = ["LCL NUM ^i ^id ^tx ^ty ^ox ^oy ^d ^xt ^yt ^rt ^rs ^rer ^bls",
             "LCL NUM ^x4 ^y4 ^x5 ^y5 ^x6 ^y6 ^x9 ^y9 ^sx ^sy",
             "LCL NUM ^xs ^ys ^xi ^yi ^li ^mi ^xr ^yr", "LCL NUM ^in(4) ^res(8) ^h(25)", "OUT N",
             f"XDE S3 {g17(s3[0])}", f"YDE S3 {g17(s3[1])}", f"ZDE S3 {g17(s3[2])}", f"BDE S3 {g17(s3[4])}"]
    lines += [f"{v} {f} Z2 {g17(x)}" for (f, v), x in m.vig.items()]
    lines += ["^ox == (XOB F1 Z2)", "^oy == (YOB F1 Z2)", "^d == (THI S0 Z2)",
              f'OPE OLD U^2 "{launch_file}"', f'OPE NEW U^1 "{out_file}"']
    lines += [f"^h({i + 1}) == {h}" for i, h in enumerate(head)]
    lines += [f"WRI U^1 {F25} -1 " + " ".join(f"^h({i + 1})" for i in range(22)) + " 0 0",
              f"FOR ^i 1 {n} 1", "REA U^2 ^id ^tx ^ty", "^xt == ^ox + ^d*^tx", "^yt == ^oy + ^d*^ty",
              "^in(1) == ^xt", "^in(2) == ^yt", "^in(3) == ^tx", "^in(4) == ^ty",
              "^rt == RAYTRA(2,1,1,^in,^res)", "^xr == 999", "^yr == 999",
              "IF ^rt <= 0", "^xr == ^res(1)", "^yr == ^res(2)", "END IF",
              "^rs == RAYSIN(2,1,^xt,^yt,^tx,^ty)", "^rer == (RER)", "^bls == (BLS)"]
    lines += [f"^{v} == 999" for v in names]
    lines += ["IF ^rs = 0"]
    lines += [f"^{v} == ({v[0].upper()} S{v[1]})" for v in names[:8]]
    lines += ["^sx == (L S9)/(N S9)", "^sy == (M S9)/(N S9)", "^xs == (X S16)", "^ys == (Y S16)",
              "^xi == (X S22)", "^yi == (Y S22)", "^li == (L S22)", "^mi == (M S22)", "END IF",
              f"WRI U^1 {F25} ^id ^rt ^rs ^rer ^bls ^tx ^ty " + " ".join(f"^{v}" for v in names) + " ^xr ^yr",
              "END FOR", f"WRI U^1 {F25} -2 {n}" + " 0" * 23, "CLO U^2", "CLO U^1", "OUT Y", "RTN", ""]
    return "\n".join(lines)


def macro_b(out_file, zero_first=False, seed=None):
    head = ["(VUY F1 Z2)", "(VLY F1 Z2)", "(VUX F1 Z2)", "(VLX F1 Z2)", "(EPD Z2)", "(THI S0 Z2)",
            "(ENP Z2)", "(XDE S3)", "(YDE S3)", "(ZDE S3)", "(BDE S3)", "(THI S9)", "(VUY F2 Z1)"]
    lines = ["LCL NUM ^tx ^ty ^rms ^h(13)"]
    if zero_first:
        lines += [f"{v} F1 Z2 0" for v in ("VUY", "VLY", "VUX", "VLX")]
    if seed is not None:
        lines += [f"CRA W1 Z2 F1 0 0 {g17(seed[0])} {g17(seed[1])}"]
    lines += ["SET VIG N Y", f'OPE NEW U^1 "{out_file}"']
    lines += [f"^h({i + 1}) == {h}" for i, h in enumerate(head)]
    lines += [f"WRI U^1 {F17} 0 " + " ".join(f"^h({i + 1})" for i in range(13)) + " 0 0 0"]
    for k in range(1, 6):
        lines += [f"RSI R{k} F1 Z2", "IF (RER) = 0", "^tx == (L S0)/(N S0)", "^ty == (M S0)/(N S0)",
                  f"WRI U^1 {F17} {k} (RER) (BLS) ^tx ^ty "
                  + " ".join(f"(X S{s}) (Y S{s})" for s in (4, 5, 6, 9, 16, 22)),
                  "ELSE", f"WRI U^1 {F17} {k} (RER) (BLS)" + " 999" * 14, "END IF"]
    lines += ["^rms == RMSSPOT(2,1,1,0.002)", f"WRI U^1 {F17} 6 ^rms" + " 0" * 15,
              f"WRI U^1 {F17} -2" + " 0" * 16, "CLO U^1"]
    if seed is not None:
        lines += ["DEL CRA W1 Z2 F1"]
    return "\n".join(lines + ["RTN", ""])


def macro_lens(m, out_file):
    """Read-only dump of the loaded lens. Return the macro and the expected values."""
    items = [("(STO)", 16.0), ("(NUM Z)", 2.0), ("(NUM S)", 22.0), ("(XOB F1 Z2)", m.xob),
             ("(YOB F1 Z2)", m.yob), ("(THI S0 Z2)", m.thi[0]), ("(XOD S3)", m.xod), ("(WL W1)", 850.0)]
    items += [(f"(EPD Z{z})", m.zoo["EPD", ""][z - 1]) for z in (1, 2)]
    items += [(f"({v} {f} Z{z})", m.zoo[v, f][z - 1]) for z in (1, 2) for f in ("F1", "F2")
              for v in ("VUY", "VLY", "VUX", "VLX")]
    items += [(f"(CIR S{k})", c) for k, c in m.cir.items()]
    items += [(f"({c} S8)", v) for c, v in zip(("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE"), m.dec8)]
    items += [(f"({c} S3)", 0.0) for c in ("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE")]
    items += [(f"(CUY S{k} Z2)", m.c[k]) for k in range(1, 22)]
    items += [(f"(THI S{k} Z2)", m.thi[k]) for k in range(1, 22)]
    items += [(f"(K S{k} Z2)", m.K[k]) for k in (4, 5, 6)]
    items += [("(IND S4 Z2 W1 ABS)", m.n_eye)]
    items += [(f"(IND S{k} Z2 W1 ABS)", None) for k in GLASS_SURF]
    fmt = "Q\"'3e.22e' '3e.22e'\""
    lines = ["LCL NUM ^v", f'OPE NEW U^1 "{out_file}"', f"WRI U^1 {fmt} -1 {len(items)}"]
    for i, (name, _) in enumerate(items):
        lines += [f"^v == {name}", f"WRI U^1 {fmt} {i} ^v"]
    lines += [f"WRI U^1 {fmt} -2 {len(items)}", "CLO U^1", "RTN", ""]
    return "\n".join(lines), items


def parse_rows(data, n, width):
    rows = np.array([[float(v) for v in s.split()] for s in data.decode("ascii").splitlines() if s.strip()])
    if rows.shape != (n + 2, width) or rows[0, 0] != -1 or rows[-1, 0] != -2 or rows[-1, 1] != n \
            or not np.isfinite(rows).all():
        bad = np.flatnonzero(~np.isfinite(rows).all(1))[:5].tolist() if rows.ndim == 2 else []
        raise ValueError(f"Bad raw file: shape {rows.shape}, expected {(n + 2, width)}, non-finite rows {bad}")
    return rows


def parse_b(data):
    rows = np.array([[float(v) for v in s.split()] for s in data.decode("ascii").splitlines() if s.strip()])
    if rows.shape != (8, 17) or rows[:, 0].tolist() != [0, 1, 2, 3, 4, 5, 6, -2] \
            or not np.isfinite(rows).all():
        raise ValueError("Incomplete SET VIG file")
    return rows


# ---------------------------------------------------------------- CODE V session (22.10)
class Session:
    def __init__(self, ctx, timeout_ms=600000):
        self.ctx, self.timeout, self.cv, self.own, self.log = ctx, timeout_ms, None, [], []
        self.logfile = ctx.out / "run.log"

    def note(self, text):
        try:
            with open(self.logfile, "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")
        except OSError as exc:  # a locked log must not stop the clean-up
            print(f"run.log: {exc!r}", file=sys.stderr)

    @staticmethod
    def processes():
        import psutil
        found = []
        for p in psutil.process_iter(["pid", "name", "create_time", "cmdline", "ppid"]):
            if (p.info["name"] or "").lower() in ("cvgui.exe", "codevm.exe"):
                found.append({**p.info, "name": p.info["name"].lower(), "cmdline": p.info["cmdline"] or []})
        return found

    def new_process(self, name, test, wait=60):
        old = {(p["pid"], p["create_time"]) for p in self.before}
        end = time.monotonic() + wait
        while True:
            new = [p for p in self.processes() if p["name"] == name and (p["pid"], p["create_time"]) not in old]
            if new or time.monotonic() > end:
                break
            time.sleep(0.5)
        if len(new) != 1 or not test(new[0]):
            raise RuntimeError(f"Ownership is not proved for {name}: {new}. No command was sent. "
                               "A leftover -Embedding process may block a new session. Only the user may close it.")
        return new[0]

    def __enter__(self):
        import pythoncom
        from win32com.client import DispatchEx
        out = self.ctx.out
        for d in ("cv", "rays", "macro", "raw", "done"):
            (out / d).mkdir(parents=True, exist_ok=True)
        self.before = self.processes()
        self.t_start = time.time()
        write_json(out / f"processes_{datetime.now():%Y%m%d_%H%M%S}.json", self.before)
        copy = out / "model.seq"
        if copy.exists() and sha(copy) != MODEL_SHA256:
            raise RuntimeError("runs/canon_p2 belongs to another model. Ask the coordinator.")
        if not copy.exists():
            write_atomic(copy, self.ctx.model_bytes)
        if sha(copy) != MODEL_SHA256 or sha(MODEL) != MODEL_SHA256:
            raise RuntimeError("Model hash is wrong")
        pythoncom.CoInitialize()
        self.started = False
        try:
            self.cv = DispatchEx("CodeV.Application")
            gui = self.new_process("cvgui.exe", lambda p: any("-embedding" in c.lower() for c in p["cmdline"])
                                   and p["create_time"] >= self.t_start - 2)
            self.own.append(gui)
            self.started = True
            self.cv.StartingDirectory = str(out / "cv")
            self.cv.MaxTextBufferSize = 1000000
            self.cv.CommandTimeout = int(self.timeout)
            self.cv.StartCodeV()
            self.own.append(self.new_process("codevm.exe", lambda p: p["ppid"] == gui["pid"]))
            self.note(f"session started, own processes {[p['pid'] for p in self.own]}")
            end = time.monotonic() + 180
            while True:
                try:
                    self.command("VER")
                    break
                except Exception:
                    if time.monotonic() > end:
                        raise
                    time.sleep(0.5)
            try:
                self.version = str(self.cv.CodeVVersion)
            except Exception as exc:
                self.version = f"not available: {exc!r}"
            self.note(f"CODE V version {self.version}")
            self.command(f'RUN "{copy}";GO')
        except BaseException:
            self.close()
            raise
        return self

    def command(self, text, strict=True):
        t = time.perf_counter()
        reply = str(self.cv.Command(text))
        self.seconds = time.perf_counter() - t
        self.note(f"> {text}\n{reply}")
        if self.seconds * 1000 >= 0.95 * self.cv.CommandTimeout:
            raise RuntimeError(f"CODE V did not answer in time: {text!r}")
        bad = "Command End:" not in reply or any(
            s.lstrip().lower().startswith(("error:", "fatal:", "*** error", "*** fatal")) for s in reply.splitlines())
        if bad and strict:
            raise RuntimeError(f"CODE V rejected {text!r}: {reply[-1500:]!r}")
        return reply

    def run_macro(self, path, text, out_file, strict=False, allow_zero=False):
        """Write, check and run one macro. The output file decides if it worked."""
        for p in (path, out_file):
            if Path(p).exists():
                raise RuntimeError(f"File name is already used: {p}")
        write_atomic(path, check_macro(text, self.ctx.m, allow_zero).encode("ascii"))
        self.command(f'RUN "{path}";GO', strict)
        if not Path(out_file).exists():
            raise ValueError(f"Macro wrote no file: {Path(path).name}")
        try:
            return Path(out_file).read_bytes()
        except OSError as exc:  # a stopped macro can leave the file open
            raise ValueError(f"Output file cannot be read: {exc!r}") from exc

    def close(self):
        import psutil
        import pythoncom
        problems = []
        if self.started:
            try:
                self.cv.StopCodeV()
            except Exception as exc:
                self.note(f"StopCodeV: {exc!r}")
        self.cv = None
        gc.collect()
        pythoncom.CoUninitialize()
        if self.started:
            end, killed = time.monotonic() + 60, []
            key = {(p["pid"], p["create_time"]): p["name"] for p in self.own}

            def alive():
                return [p for p in self.processes() if key.get((p["pid"], p["create_time"])) == p["name"]]
            while alive() and time.monotonic() < end:
                time.sleep(0.5)
            for p in alive():
                try:
                    proc = psutil.Process(p["pid"])
                    if proc.create_time() == p["create_time"] and proc.name().lower() == p["name"]:
                        proc.kill()
                        killed.append(p["pid"])
                except psutil.NoSuchProcess:  # it ended together with its parent
                    pass
            self.killed = killed
        now = {p["pid"]: p["create_time"] for p in self.processes()}
        for p in self.before:
            if p["pid"] in now and now[p["pid"]] != p["create_time"]:
                problems.append(f"PID {p['pid']} has another start time")
        if sha(MODEL) != MODEL_SHA256:
            problems.append("The original model file changed")
        self.problems = problems
        self.gone = [p["pid"] for p in self.before if p["pid"] not in now]
        self.note(f"session closed, killed own {getattr(self, 'killed', [])}, "
                  f"earlier processes that ended {self.gone}, problems {problems}")

    def __exit__(self, *exc):
        self.close()
        if self.problems and exc[0] is None:
            raise RuntimeError("; ".join(self.problems))
        return False


# ---------------------------------------------------------------- evaluation of one pose
def evaluate_rays(ctx, pid, lst, raw, header, s3=None):
    """Compare one pose with the Python trace and the staged table. Return checks and results."""
    m, g, chk = ctx.m, ctx.geo(pid), Checks()
    s3 = g.s3 if s3 is None else s3
    C = COL
    want = [*s3, m.xod, m.thi[2], m.thi[3], m.thi[9], m.xob, m.yob, m.thi[0], 7.0, 7.0, R_STOP, m.epd,
            *(m.vig["F1", v] for v in ("VUX", "VLX", "VUY", "VLY"))]
    chk.le("header", np.max(np.abs(header[1:22] - want) / np.maximum(1, np.abs(want))), 1e-12)
    chk.eq("ray ids", bool(np.array_equal(raw[:, 0], lst.id)), True)
    chk.le("launch echo", np.abs(raw[:, 5:7] - lst.t).max(), 1e-15)
    tr = trace(m, s3, lst.t)
    pred = predicted_rows(tr, lst.id)
    rt, rer, bls = (raw[:, C[c]].astype(int) for c in ("rt", "rer", "bls"))
    ok, sets = rt == 0, lst.set
    known = (rt == 0) | (rt == -16) | (rt == -4) | (rt == -5) | (rt > 0)
    chk.eq("class OTHER", int((~known).sum()), 0)
    chk.eq("class mismatch", int((rt != tr.rt).sum()), 0)
    agree = np.where(rt == 0, (rer == 0) & (bls == 0), np.where(rt < 0, bls == -rt, (rer == rt) & (bls == 0)))
    chk.eq("RAYSIN status mismatch", int((~agree).sum()), 0)
    seen = raw[:, C["rs"]] == 0  # RAYSIN goes on after an aperture: a clipped ray has coordinates too
    chk.eq("clipped rays without coordinates", int(((rt == -16) & ~seen).sum()), 0)
    dev = np.abs(raw - pred)
    dev[:, SLOPE] *= abs(S_SCALE)
    max_dev = 1e6 * dev[seen][:, POS + SLOPE].max() if seen.any() else np.inf
    chk.le("Python trace (nm)", max_dev, 1.0)
    chk.le("RAYTRA-RAYSIN (mm)", top(np.abs(raw[ok][:, 23:25] - raw[ok][:, 19:21])), 1e-9)
    aimed = ok & np.isin(sets, ["C", "Q", "T", "D", "F"])
    chk.le("S16 target (mm)", top(np.abs(raw[aimed][:, 17:19] - lst.uv[aimed] * R_STOP)), 1e-7)
    r4, r5, r6 = (np.hypot(raw[:, C[f"x{k}"]], raw[:, C[f"y{k}"]]) for k in (4, 5, 6))
    b = sets == "B"
    if b.any():
        v = staged_values(raw[b][:, 7:9], raw[b][:, 9:11], raw[b][:, 11:13], raw[b][:, 13:15], raw[b][:, 15:17])
        lost = raw[b][:, C["x9"]] == 999
        chk.le("staged rays (nm)", np.inf if lost.any() else 1e6 * staged_error(v, ctx.staged[pid]), 1.0)
    row = {}
    e_in, e_out = (sets == "E") & (lst.id < 5100), (sets == "E") & (lst.id > 5100)
    if e_in.any():
        row["edge_in_pass"] = int((rt[e_in] == 0).sum())
        row["edge_out_stop"] = int((rt[e_out] == -16).sum())
        chk.eq("set E inside", row["edge_in_pass"], 72)
        chk.eq("set E outside", row["edge_out_stop"], 72)
    q, t, d, f = (sets == s for s in "QTDF")
    if d.any():
        c0 = raw[sets == "C"][0]
        nl = int((lst.lost == "D").sum())
        cnt = {"n_total": int(d.sum()) + nl, "n_pass": int((d & ok).sum()), "n_stop": int((d & (rt == -16)).sum()),
               "n_cornea": int((d & np.isin(rt, [-4, -5])).sum()), "n_fail": int((d & (rt > 0)).sum()),
               "n_nolaunch": nl}
        chk.eq("NOLAUNCH", len(lst.lost), 0)
        if not (d & ok).any() or not ok[sets == "C"].all():
            chk.add("chief ray and set D reach S22", cnt["n_pass"], "> 0", False)
            return chk, {**row, **cnt, "max_dev_nm": max_dev}
        ring = ok[q].all() and ok[d].all() and not len(lst.lost)
        dens = {}
        for name, s in zip("QTDF", (q, t, d, f)):
            s = s & ok
            if not s.any():
                continue
            _, jac = value_jac(m, s3, lst.t[s], "s16")
            flux = solid(lst.t[s]) / np.abs(np.linalg.det(jac))
            wf = lst.w[s] * flux
            dens[name] = (*moments(raw[s][:, 19:21], lst.w[s]), *moments(raw[s][:, 19:21], wf), flux)

        def conv(a, b):
            return (float(np.abs(dens[a][0] - dens[b][0]).max() / PITCH), float(abs(dens[a][1] / dens[b][1] - 1)))
        pairs = ([("Q", "T"), ("Q", "D")] if ring else []) + ([("D", "F")] if "F" in dens else [])
        if not ring and "F" not in dens:
            chk.add("needs set F", 1, "rerun with set F", False)
        worst = [conv(*p) for p in pairs] or [(np.inf, np.inf)]
        for p, (a, w) in zip(pairs, worst):
            chk.le(f"convergence {p[0]}-{p[1]} (px)", a, 0.001)
            chk.le(f"convergence {p[0]}-{p[1]} (width)", w, 0.002)
        cen, rms, cenf, rmsf, _ = dens["Q" if ring else "D"]
        rd = [r[d & ok] for r in (r4, r5, r6)]
        row.update(chief_x=c0[19], chief_y=c0[20], cen_x=cen[0], cen_y=cen[1], cenflux_x=cenf[0], cenflux_y=cenf[1],
                   rms_d_um=rms, rmsflux_d_um=rmsf, chief_px_x=c0[19] / PITCH + 936, chief_px_y=c0[20] / PITCH + 416,
                   cen_px_x=cen[0] / PITCH + 936, cen_px_y=cen[1] / PITCH + 416, method="ring" if ring else "dense",
                   **cnt, T_stop=cnt["n_pass"] / 1257, omega_sr=np.pi * R_STOP ** 2 / 1257 * dens["D"][4].sum(),
                   r4_max=rd[0].max(), r5_max=rd[1].max(), r6_max=rd[2].max(), n_r6_gt7=int((rd[2] > 7).sum()),
                   n_gt410=int((np.max(rd, 0) > 4.10).sum()), n_gt450=int((np.max(rd, 0) > 4.50).sum()),
                   conv_px=max(w[0] for w in worst), conv_width=max(w[1] for w in worst), max_dev_nm=max_dev)
    return chk, row


def evaluate_vig(ctx, pid, lst, raw, vb, rms_d, rms_factor, seeded):
    m, g, chk = ctx.m, ctx.geo(pid), Checks()
    head, rays, rms = vb[0, 1:], vb[1:6], vb[6, 1]
    vig = head[:4]
    chk.le("vig header", top(np.abs([*(head[7:11] - g.s3[[0, 1, 2, 4]]), head[11] - m.thi[9],
                                     head[4] - m.epd, head[5] - m.thi[0]])), 1e-12)
    c0 = trace(m, g.s3, g.t0[None])
    want = np.concatenate([c0.pos[k][0, :2] for k in (4, 5, 6, 9, 22)])
    got = np.concatenate([rays[0, 5:13], rays[0, 15:17]])
    chk.eq("vig R1 RER", int(rays[0, 1]), 0)
    r1_dev = 1e6 * np.abs(got - want).max()
    chk.le("vig R1 is the chief ray (nm)", r1_dev, 1.0)
    chk.eq("vig R2-R5 RER", int(np.abs(rays[1:, 1]).sum()), 0)
    t = rays[:, 3:5]
    h = np.array([t[1, 1] - t[0, 1], t[0, 1] - t[2, 1], t[3, 0] - t[0, 0], t[0, 0] - t[4, 0]])
    r16 = np.hypot(rays[1:, 13], rays[1:, 14]) / R_STOP
    chk.le("vig R2-R5 on S16, radius/r - 1", np.abs(r16 - 1).max(), 1e-6)
    chk.le("vig R2-R5 on S4, S5 (mm)", np.hypot(rays[1:, [5, 7]], rays[1:, [6, 8]]).max(), 7.0)
    chk.le("vig factors", np.abs(vig - g.vig).max(), 1e-6)
    chk.le("vig half-widths", np.abs(h / g.h - 1).max(), 1e-6)
    chk.le("RMSSPOT ratio to set Q - 1", abs(rms * 1000 * rms_factor / rms_d - 1), 0.01)
    row = dict(EPD_mm=head[4], ENP_mm=head[6], **dict(zip(("vuy", "vly", "vux", "vlx"), vig)),
               **dict(zip(("pred_vuy", "pred_vly", "pred_vux", "pred_vlx"), g.vig)),
               **dict(zip(("hy_p", "hy_m", "hx_p", "hx_m"), h * 1000)),
               **dict(zip(("r16_R2", "r16_R3", "r16_R4", "r16_R5"), r16)),
               omega_vig_sr=omega_vig(h, t[0]), r1_rer=int(rays[0, 1]), r1_dev_nm=r1_dev, seeded=int(seeded),
               rms_codev_um=rms * 1000 * rms_factor)
    if rays[0, 1] != 0:
        row["r1_dev_nm"] = None
    if (rays[:, 1] != 0).any():
        row.update(dict.fromkeys("hy_p hy_m hx_p hx_m r16_R2 r16_R3 r16_R4 r16_R5 omega_vig_sr".split()))
    if not rms > 0:
        row["rms_codev_um"] = None
    if (rays[:, 1] == 0).all() and (h > 0).all() and (h < 0.1).all():
        row["ell_clip"], row["ell_unfilled"] = ell_fill(m, g.s3, t[0], h)
    v = raw[lst.set == "V"]
    if len(v):
        xy = np.where(v[:, 17:18] == 999, v[:, 23:25], v[:, 17:19])
        out = np.hypot(*xy.T) / R_STOP
        row.update(outline_min=out.min(), outline_max=out.max())
    s = lst.set == "G"
    if s.any():
        rt, inside = raw[s][:, 1], np.hypot(*lst.uv[s].T) <= 1
        prt = trace(m, g.s3, lst.t[s]).rt
        names = ("g_in_pass", "g_in_stop", "g_out_pass", "g_out_stop")

        def count(x):
            return [int(((x == c) & i).sum()) for i in (inside, ~inside) for c in (0, -16)]
        row.update(zip(names, count(rt)))
        chk.eq("vig set G counts", count(rt), count(prt))
        chk.eq("vig set G blocked by another surface", int(((rt != 0) & (rt != -16)).sum()), 0)
    if chk.failed():  # no factor is reported for a failed fit
        row.update(vuy=None, vly=None, vux=None, vlx=None)
    row["vig_status"] = "FAILED" if chk.failed() else "OK"
    row["vuy_f2_z1"] = head[12]
    return chk, row


# ---------------------------------------------------------------- run and store one pose
class Runner:
    def __init__(self, ctx, g1=None):
        self.ctx = ctx
        self.part = (g1 or {}).get("part_rays", 1000)
        self.rms_factor = (g1 or {}).get("rms_factor", 1.0)
        self.broken = False  # a macro A stopped, so this session must end

    def attempt(self, stem):
        used = [int(x[1]) for p in (self.ctx.out / "macro").glob(f"{stem}_a*") if (x := re.search(r"_a(\d+)", p.name))]
        used += [int(x[1]) for p in (self.ctx.out / "raw").glob(f"{stem}_a*") if (x := re.search(r"_a(\d+)", p.name))]
        return max(used, default=0) + 1

    def trace_list(self, sess, stem, att, lst, s3, first=0, stop=None, k0=1):
        """Run macro A on lst[first:stop] in parts. Return rows, header, files."""
        out, rows, files, head = self.ctx.out, [], {}, None
        stop = len(lst.id) if stop is None else stop
        for k, i in enumerate(range(first, stop, self.part), k0):
            j = min(i + self.part, stop)
            ray = out / "rays" / f"{stem}_a{att}_k{k}.txt"
            raw = out / "raw" / f"{stem}_a{att}_k{k}.txt"
            mac = out / "macro" / f"{stem}_a{att}_k{k}.seq"
            write_atomic(ray, launch_text(lst.id[i:j], lst.t[i:j]).encode("ascii"))
            data = parse_rows(sess.run_macro(mac, macro_a(self.ctx.m, s3, ray, raw, j - i), raw), j - i, 25)
            if head is not None and not np.array_equal(head, data[0]):
                raise ValueError("Two parts of one pose have different lens data")
            head = data[0]
            rows.append(data[1:-1])
            files[k] = {"raw": raw, "macro": mac, "n": j - i}
        sess.command("SLI S4..6 ALL", strict=False)  # ray intersection sides for run.log, in no check (22.4)
        return np.concatenate(rows), head, files

    def vig(self, sess, stem, att, pid, lst, raw, rms_d, zero_first=False, find_factor=False):
        out, g = self.ctx.out, self.ctx.geo(pid)
        vstem = stem[:-4] + "v" + stem[-3:]  # p### -> v###, the prefix stays
        seed = np.array([self.ctx.m.xob, self.ctx.m.yob]) + self.ctx.m.thi[0] * g.t0
        chk, row, files = Checks(), {"vig_status": "FAILED", "seeded": 0}, []
        for tag, s in (("", None), ("s", seed)):
            raw_f = out / "raw" / f"{vstem}_a{att}{tag}.txt"
            mac = out / "macro" / f"{vstem}_a{att}{tag}.seq"
            files += [mac]
            try:
                vb = parse_b(sess.run_macro(mac, macro_b(raw_f, zero_first, s), raw_f, allow_zero=zero_first))
            except ValueError as exc:
                chk = Checks()
                chk.add("vig output file", str(exc), "complete", False)
                row = {"vig_status": "FAILED", "seeded": int(s is not None)}
                sess.command("CLO U^1", strict=False)
                if s is not None:
                    sess.command("DEL CRA W1 Z2 F1", strict=False)
            else:
                files += [raw_f]
                if find_factor and abs(vb[6, 1] * 1000 / rms_d - 0.5) < 0.01:
                    self.rms_factor = 2.0
                chk, row = evaluate_vig(self.ctx, pid, lst, raw, vb, rms_d, self.rms_factor, s is not None)
            if not [n for n in chk.failed() if n.startswith(("vig R1", "vig output"))]:
                break
        return chk, row, files

    def with_f(self, pid):
        rec = self.ctx.out / "done" / f"needs_f_{pid:03d}.json"
        return pid in F_POSES or rec.exists()

    def pose(self, sess, pid):
        """Trace one pose, check it and store the completion record when all checks pass."""
        ctx, out, stem = self.ctx, self.ctx.out, f"p{pid:03d}"
        t0 = time.perf_counter()
        for _ in range(2):
            lst, att = ctx.launch(pid, self.with_f(pid)), self.attempt(stem)
            raw, head, files = self.trace_list(sess, stem, att, lst, ctx.geo(pid).s3)
            chk, row = evaluate_rays(ctx, pid, lst, raw, head)
            if "needs set F" not in chk.items:
                break
            write_json(out / "done" / f"needs_f_{pid:03d}.json", {"pose": pid})
        vchk, vrow, vfiles = Checks(), {"vig_status": "FAILED", "seeded": 0}, []
        if "rms_d_um" in row:
            vchk, vrow, vfiles = self.vig(sess, stem, att, pid, lst, raw, row["rms_d_um"])
        else:
            vchk.add("SET VIG", "not run, no usable spot", "run", False)
        if pid == 6:
            want = ctx.m.zoo["VUY", "F2"][0]
            vchk.le("VUY F2 Z1 unchanged", abs(vrow.get("vuy_f2_z1", np.nan) / want - 1), 1e-12)
            if vchk.failed():
                vrow["vig_status"] = "FAILED"
        row.update(rms_codev_um=vrow.pop("rms_codev_um", None), seconds=time.perf_counter() - t0)
        failed = chk.failed() + vchk.failed()
        rec = {"pose": pid, "status": "FAILED" if failed else "OK", "failed": failed, "model": MODEL_SHA256,
               "launch": lst.sha, "with_f": self.with_f(pid), "attempt": att, "row": row, "vig": vrow,
               "checks": {**chk.items, **vchk.items}, "parts": [], "files": {}}
        if failed:
            write_json(out / "raw" / f"{stem}_a{att}_failed.json", rec)
            return rec
        for f in files.values():
            gz = f["raw"].with_name(f["raw"].name + ".gz")
            data = f["raw"].read_bytes()
            write_atomic(gz, gzip.compress(data, mtime=0))
            if gzip.decompress(gz.read_bytes()) != data:
                raise RuntimeError(f"Compression check failed: {gz}")
            unlink_retry(f["raw"])
            rec["parts"].append({"file": f"raw/{gz.name}", "n": f["n"]})
            vfiles += [gz, f["macro"]]
        rec["files"] = {p.relative_to(out).as_posix(): sha(p) for p in vfiles}
        write_json(out / "done" / f"{stem}.json", rec)
        return rec

    def complete(self, pid):
        """Return the completion record if it is still valid, else None."""
        path = self.ctx.out / "done" / f"p{pid:03d}.json"
        try:
            rec = read_json(path)
            if rec["status"] != "OK" or rec["model"] != MODEL_SHA256:
                return None
            if rec["launch"] != self.ctx.launch(pid, self.with_f(pid)).sha:
                return None
            if any(sha(self.ctx.out / f) != h for f, h in rec["files"].items()):
                return None
            self.raw(rec)
            return rec
        except (OSError, ValueError, KeyError, EOFError):
            return None

    def raw(self, rec):
        return np.concatenate([parse_rows(gzip.decompress((self.ctx.out / p["file"]).read_bytes()), p["n"], 25)[1:-1]
                               for p in rec["parts"]])

    def end_zero(self, sess, chk):
        """Trace pose 28 again and compare it with the stored rows."""
        rec = self.complete(28)
        if rec is None:
            chk.add("last zero pose (mm)", "pose 28 is not complete", "<= 1e-09", False)
            return
        lst = self.ctx.launch(28, self.with_f(28))
        raw, _, _ = self.trace_list(sess, "end_p028", self.attempt("end_p028"), lst, self.ctx.geo(28).s3)
        old = self.raw(rec)
        chk.le("last zero pose (mm)", np.abs(raw[:, 7:] - old[:, 7:]).max(), 1e-9)
        chk.eq("last zero pose classes", int((raw[:, 1] != old[:, 1]).sum()), 0)


# ---------------------------------------------------------------- gates
def save_gate(ctx, name, chk, extra=None):
    bad = chk.failed()
    write_json(ctx.out / f"{name}.json", {"gate": name, "result": "FAIL" if bad else "PASS", "failed": bad,
               "model": MODEL_SHA256, "script": sha(Path(__file__)), "time": datetime.now().isoformat(),
               "checks": chk.items, **(extra or {})})
    for n, c in chk.items.items():
        print(f"{c['result']}  {n}: {c['value']}  (limit {c['limit']})")
    print(f"{name}: {'FAIL ' + str(bad) if bad else 'PASS'}")
    return 1 if bad else 0


def need_gate(name):
    try:
        g = read_json(OUT / f"{name}.json")
    except OSError:
        raise SystemExit(f"STOP: gate {name} has not run.")
    if g["result"] != "PASS" or g["model"] != MODEL_SHA256 or g["script"] != sha(Path(__file__)):
        raise SystemExit(f"STOP: gate {name} has not passed for this model and this script.")
    return g


# Predicted tables of 22.4, 22.8 and 22.9: the self-test compares the trace with them.
T4 = {28: (-0.086409071211822, -0.433784452295350, -0.123625306733, -0.725958406701, -0.123726784914, -0.726079786233, 7.827630),
      1: (-0.169103493628641, -0.432166098496449, 1.006289319694, -0.740228094642, 1.006347699082, -0.740351292951, 31.621634),
      6: (-0.075755127453398, -0.432736261129456, -0.198039371197, -0.719583117389, -0.198146990157, -0.719703557931, 9.157051),
      37: (-0.129029503328340, -0.433761952101754, 0.403510502905, -0.737182891430, 0.403479793065, -0.737305789564, 18.801637),
      42: (-0.035401700454318, -0.434436506563844, -0.782134278849, -0.715679977272, -0.782329537318, -0.715799969839, 20.979455),
      201: (-0.292271156583890, -0.414702313422757, 3.603193664413, -0.744300621095, 3.603627931092, -0.744424101562, 67.160147),
      203: (-0.202204393287323, -0.414959731782526, 2.325008876590, -0.726179621606, 2.325272232603, -0.726300814962, 30.729929),
      210: (0.024865281863060, -0.424908803265535, -1.242422882300, -0.720387347156, -1.242705881435, -0.720508839772, 46.563979),
      212: (0.116754775869854, -0.425966782255215, -2.372190532938, -0.696447714363, -2.372633458020, -0.696565838758, 80.557669)}
T4_ZERO = {4: (-1.433102682940918, 0.983829021792316, 0.193474641758183),
           5: (-1.426748479665788, 0.760582875083059, 0.328766280336281),
           6: (-1.922553637504681, 0.787014935565038, 0.277421034346534)}
T4_S9 = (0.001554125801795, 0.009126211458280)
T8 = {28: (-0.0000058, 0.0011315, 0.2796985, 0.2843453, 0.95671, 1.04155, 2.48, 2.83, 1017, 24, 32, 184, 3.06502e-6, 3.07568e-6),
      1: (-0.0206258, -0.0195024, 0.2719806, 0.2768871, 0.96633, 1.03260, 1.94, 2.18, 1017, 24, 23, 193, 3.06029e-6, 3.06669e-6),
      6: (0.0109601, 0.0120851, 0.2786400, 0.2831284, 0.95339, 1.04461, 2.65, 3.07, 1016, 25, 34, 182, 3.04401e-6, 3.05631e-6),
      37: (-0.0171522, -0.0160106, 0.2785738, 0.2834744, 0.96355, 1.03519, 2.10, 2.37, 1017, 24, 26, 190, 3.07863e-6, 3.08618e-6),
      42: (0.0129750, 0.0141112, 0.2831347, 0.2876095, 0.95056, 1.04717, 2.80, 3.25, 1013, 28, 36, 180, 3.04687e-6, 3.06072e-6),
      201: (-0.0126580, -0.0116618, 0.2805220, 0.2853929, 0.97525, 1.02424, 1.43, 1.59, 1021, 20, 20, 196, 2.80051e-6, 2.80365e-6),
      203: (0.0220705, 0.0230903, 0.2913901, 0.2958468, 0.96303, 1.03578, 2.13, 2.42, 1017, 24, 26, 190, 2.83149e-6, 2.83869e-6),
      210: (0.0107247, 0.0118831, 0.3298540, 0.3345308, 0.95213, 1.04566, 2.72, 3.14, 1014, 27, 34, 182, 2.92370e-6, 2.93616e-6),
      212: (0.0335597, 0.0346746, 0.3255477, 0.3297632, 0.93992, 1.05668, 3.36, 4.04, 1006, 35, 46, 170, 2.84643e-6, 2.86556e-6)}
T9 = {28: (-0.124946646, -0.733600558, -0.125027238, -0.733617413, 9.857, -0.123627677, -0.725972239, -0.123711426, -0.725989749, 7.788),
      1: (1.017127468, -0.748142493, 1.017045966, -0.748159855, 25.735, 1.006344953, -0.740268894, 1.006260285, -0.740286922, 32.283),
      37: (0.407810111, -0.744998149, 0.407725183, -0.745015304, 13.583, 0.403520564, -0.737201234, 0.403432327, -0.737219051, 19.244),
      42: (-0.790374241, -0.723172183, -0.790453936, -0.723188732, 26.103, -0.782165154, -0.715708155, -0.782247988, -0.715725353, 20.427)}


def references(ctx, pid):
    """Family R and family M: pinhole, finite centroid, RMS diameter (um)."""
    m, p = ctx.m, ctx.poses[pid]
    s3, off, out = pose_s3(p.A, p.X), S9_CALC - ctx.m.thi[9], []
    for kind, rad, df in (("s9", RP_R, DF_R), ("m", RP_M, DF_M)):
        t0 = chief_ray(m, p.A, p.X, kind)

        def sensor(t):
            tr = trace(m, s3, t, 9)
            s = slopes9(tr)
            pp = tr.pos[9][:, :2] - (off * s if kind == "m" else 0)
            return S_SCALE * (s + pp / df)
        fin = sensor(aim_from(m, s3, ctx.disk * rad, t0, kind))
        out += [sensor(t0[None])[0], *moments(fin, np.ones(len(fin)))]
    return out


def selftest(_):
    ctx, chk = Context(), Checks()
    m, z = ctx.m, ctx.geo(28)
    chk.eq("model table differences", check_model_table(m), [])
    bad, n = [], 0
    for line in (STAGED / "MANIFEST.local.sha256").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            n += 1
            f = STAGED / name.strip().lstrip("*")
            if not f.exists() or sha(f) != h.lower():
                bad.append(name)
    chk.eq("staged manifest", [n, bad], [29, []])

    worst = top([staged_error(staged_from_trace(trace(m, pose_s3(ctx.poses[p].A, ctx.poses[p].X),
                                                     staged_launch(d))), d) for p, d in ctx.staged.items()])
    chk.le("staged rays, poses 1-50 (mm)", worst, 1e-9)
    saved = np.array([m.vig["F1", v] for v in ("VUY", "VLY", "VUX", "VLX")])
    chk.le("saved P2 factors", np.abs(z.vig - saved).max(), 1e-8)
    old = parse_model(ctx.model_bytes.decode("ascii"))
    old.thi[9] = S9_CALC
    xy = trace(old, z.s3, chief_ray(old, 0, 0)[None]).pos[22][0, :2]
    chk.le("chief at calculated S9 (mm)", np.abs(xy - (-0.124944189, -0.733586223)).max(), 1e-9)

    zero = trace(m, z.s3, z.t0[None])
    chk.le("22.4 zero-pose hits (mm)", top([np.abs(zero.pos[k][0] - v).max() for k, v in T4_ZERO.items()]), 1e-9)
    s1 = np.array([m.xob, m.yob]) + m.thi[0] * z.t0
    s9 = np.concatenate([s1, zero.pos[9][0, :2], slopes9(zero)[0]])
    chk.le("22.4 zero-pose S1 and S9 (mm)", np.abs(s9 - (-2.642576017568659, -5.087879893365484, 0.001554125801795,
                                                       0.009126211458280, 0.001342685753714, 0.007884583150698)).max(), 1e-9)
    e_pos, e_rms = 0.0, 0.0
    quv, qw = ring_set(6, 16)
    for pid, v in T4.items():
        g = ctx.geo(pid)
        c, rms = moments(trace(m, g.s3, aim_from(m, g.s3, quv * R_STOP, g.t0)).pos[22][:, :2], qw)
        got = np.concatenate([g.t0, trace(m, g.s3, g.t0[None]).pos[22][0, :2], c])
        e_pos, e_rms = top([e_pos, *np.abs(got - v[:6])]), top([e_rms, abs(rms - v[6])])
    chk.le("22.4 table positions (mm)", e_pos, 1e-9)
    chk.le("22.4 table diameters (um)", e_rms, 1e-5)
    e = dict.fromkeys(("factors", "outline", "ellipse", "counts", "omega"), 0.0)
    for pid, v in T8.items():
        g, lst = ctx.geo(pid), ctx.launch(pid)
        sel = {s: lst.set == s for s in "VGD"}
        out = np.hypot(*trace(m, g.s3, lst.t[sel["V"]], 16).pos[16][:, :2].T) / R_STOP
        rt, ins = trace(m, g.s3, lst.t[sel["G"]]).rt, np.hypot(*lst.uv[sel["G"]].T) <= 1
        cnt = [((rt == c) & i).sum() for i in (ins, ~ins) for c in (0, -16)]
        _, jac = value_jac(m, g.s3, lst.t[sel["D"]], "s16")
        om = np.pi * R_STOP ** 2 / 1257 * (solid(lst.t[sel["D"]]) / np.abs(np.linalg.det(jac))).sum()
        fill = np.array(ell_fill(m, g.s3, g.t0, g.h)) * 100
        e["factors"] = top([e["factors"], *np.abs(g.vig - v[:4])])
        e["outline"] = top([e["outline"], *np.abs(np.array([out.min(), out.max()]) - v[4:6])])
        e["ellipse"] = top([e["ellipse"], *np.abs(fill - v[6:8])])
        e["counts"] = top([e["counts"], *np.abs(np.array(cnt) - v[8:12])])
        e["omega"] = top([e["omega"], abs(omega_vig(g.h, g.t0) / v[12] - 1), abs(om / v[13] - 1)])
    for k, lim in (("factors", 5.1e-8), ("outline", 5.1e-6), ("ellipse", 0.0051), ("counts", 0), ("omega", 1e-5)):
        chk.le(f"22.8 table {k}", float(e[k]), lim)
    e_pos = e_rms = 0.0
    for pid, v in T9.items():
        r = references(ctx, pid)
        got = np.concatenate([r[0], r[1], r[3], r[4]])
        e_pos = top([e_pos, *np.abs(got - np.array(v)[[0, 1, 2, 3, 5, 6, 7, 8]])])
        e_rms = top([e_rms, abs(r[2] - v[4]), abs(r[5] - v[9])])
    chk.le("22.9 table positions (mm)", e_pos, 1e-9)
    chk.le("22.9 table diameters (um)", e_rms, 5.1e-4)

    p6, d6 = ctx.poses[6], ctx.staged[6]
    s3 = pose_s3(p6.A, p6.X)
    for name, args in (("BDE = -A", dict(s3=pose_s3(-p6.A, p6.X))), ("XOD = 0", dict(s3=s3, xod=0.0)),
                       ("YDE omitted", dict(s3=s3 * [1, 0, 1, 1, 1, 1])), ("no RET", dict(s3=s3, ret=False))):
        s = args.pop("s3")
        err = staged_error(staged_from_trace(trace(m, s, staged_launch(d6), **args)), d6) * 1e6
        chk.add(f"wrong mapping is found: {name} (nm)", err, "> 1", err > 1)
    k5 = trace(m, z.s3, [CONTROLS[8005][:2]])
    chk.eq("virtual ray 8005 gives no S16 point", bool(k5.rt[0] > 0 and np.isnan(k5.pos[16]).all()), True)
    ctl = trace(m, z.s3, [v[:2] for v in CONTROLS.values()]).rt.tolist()
    chk.eq("control ray classes", ctl, [v[2] for v in CONTROLS.values()])
    chk.eq("vertex half uses the conic constant", int(trace(m, z.s3, [[-0.075, -0.083]]).rt[0]), -4)
    # Between the poses of the run (22.13): only PASS and STOP, and all rays inside the stop pass
    bad, grid = 0, [(a, x) for a in np.linspace(-A_MAX, A_MAX, 51) for x in np.linspace(-1.5, 1.0, 6)]
    for i, (a, x) in enumerate(grid, 1000):
        ctx.poses[i] = SimpleNamespace(A=a, X=x)
        lst = ctx.launch(i)
        rt = trace(m, ctx.geo(i).s3, lst.t).rt
        bad += len(lst.lost) + int((~np.isin(rt, (0, -16)) | (np.isin(lst.set, list("CQTD")) & (rt != 0))).sum())
    chk.eq(f"scan of A and X, {len(grid)} poses: rays with another class", bad, 0)

    good = macro_a(m, z.s3, "a.txt", "b.txt", 5)
    check_macro(good, m)
    check_macro(macro_b("b.txt", True, (1.0, 2.0)), m, True)
    check_macro(macro_lens(m, "b.txt")[0], m)
    passed = []
    for line in ("AUT", 'SAV "x"', "SET EPD", "SET VIG", "EPD Z2 0.05", "THI S9 25", "DEZ 2", "WRL x", "RES x",
                 "VUY F1 Z2 0.5", "OUT N;AUT", "BDE S3 25.1", "BDE S3 -25.1"):
        try:
            check_macro(good + line + "\n", m)
            passed.append(line)
        except ValueError:
            pass
    chk.eq("forbidden macro lines that were accepted", passed, [])

    # Resume test with synthetic files
    test = Context(out=OUT / "selftest")
    run, lst = Runner(test), test.launch(6)
    g = test.geo(6)
    rows = predicted_rows(trace(m, g.s3, lst.t), lst.id)
    text = "\n".join(" ".join(f"{x:.17e}" for x in r) for r in np.nan_to_num(np.vstack(
        [[-1] + [0] * 24, rows, [-2, len(rows)] + [0] * 23]), nan=999.0)).encode()

    def store(data):
        gz = gzip.compress(data, mtime=0)
        write_atomic(test.out / "raw" / "p006_a1_k1.txt.gz", gz)
        write_json(test.out / "done" / "p006.json", {
            "status": "OK", "model": MODEL_SHA256, "launch": lst.sha, "files": {"raw/p006_a1_k1.txt.gz": sha(gz)},
            "parts": [{"file": "raw/p006_a1_k1.txt.gz", "n": len(rows)}]})
        return run.complete(6) is not None
    chk.eq("complete raw file is accepted", store(text), True)
    chk.eq("cut-off raw file is accepted", store(text[: len(text) // 2]), False)
    store(text)
    write_atomic(test.out / "raw" / "p006_a1_k1.txt.gz", gzip.compress(text + b"\n", mtime=0))
    chk.eq("changed raw file is accepted", run.complete(6) is not None, False)
    return save_gate(ctx, "G0", chk)


def zero(_):
    need_gate("G0")
    ctx, chk, extra = Context(), Checks(), {}
    run = Runner(ctx)
    try:
        with Session(ctx) as sess:
            extra["codev"] = sess.version
            att = max(run.attempt(s) for s in ("g1_p028", "g1_lens", "g1_v028"))
            out_f = OUT / "raw" / f"g1_lens_a{att}.txt"
            text, items = macro_lens(ctx.m, out_f)
            data = parse_rows(sess.run_macro(OUT / "macro" / f"g1_lens_a{att}.seq", text, out_f, strict=True), len(items), 2)
            got = dict(zip((n for n, _ in items), data[1:-1, 1]))
            errs = {n: abs(got[n] - w) / (abs(w) or 1) for n, w in items if w is not None}
            worst = max(errs, key=errs.get)
            good = chk.le(f"loaded lens values, worst {worst}", errs[worst], 1e-12)
            idx = {k: got[f"(IND S{k} Z2 W1 ABS)"] for k in GLASS_SURF}
            extra["indices"] = idx
            good &= chk.le("indices", max(abs(idx[k] - PRED_INDEX[k]) for k in idx), 1e-12)
            if good:
                ctx = run.ctx = Context(indices=idx)
                sess.ctx = ctx
                good = zero_rays(ctx, run, sess, att, chk, extra)
    except Exception as exc:
        chk.add("run error", repr(exc), "none", False)
    else:
        extra["own_processes_ended"] = sess.killed  # allowed by 22.10 rule 8
    chk.eq("model hash unchanged", sha(MODEL), MODEL_SHA256)
    extra.update(part_rays=run.part, rms_factor=run.rms_factor)
    return save_gate(ctx, "G1", chk, extra)


def zero_rays(ctx, run, sess, att, chk, extra):
    lst, s3 = ctx.launch(28), ctx.geo(28).s3
    n1 = 1 + 61 + len(CONTROLS)
    t = time.perf_counter()
    raw1, head, _ = run.trace_list(sess, "g1_p028", att, lst, s3, 0, n1)
    per_ray = (time.perf_counter() - t) / n1
    first = SimpleNamespace(set=lst.set[:n1], id=lst.id[:n1], t=lst.t[:n1], uv=lst.uv[:n1], w=lst.w[:n1], lost=lst.lost)
    c1, _ = evaluate_rays(ctx, 28, first, raw1, head)
    chk.items.update({f"first block, {k}": v for k, v in c1.items.items()})
    extra["seconds_per_ray_first_block"] = per_ray
    if c1.failed():
        return False
    run.part = int(np.clip(100 / per_ray, 50, 5000))
    sess.cv.CommandTimeout = int(max(600000, 5000 * per_ray * run.part))
    t = time.perf_counter()
    raw2, head2, _ = run.trace_list(sess, "g1_p028", att, lst, s3, n1, None, 2)
    per_ray = (time.perf_counter() - t) / len(raw2)
    chk.eq("same lens data in both blocks", bool(np.array_equal(head, head2)), True)
    raw = np.concatenate([raw1, raw2])
    c2, row = evaluate_rays(ctx, 28, lst, raw, head)
    chk.items.update(c2.items)
    if "rms_d_um" not in row:
        return False
    want = [v[2] for v in CONTROLS.values()]
    chk.eq("control ray classes", raw[lst.set == "K"][:, 1].astype(int).tolist(), want)
    base = np.array([*(v for k in (4, 5, 6) for v in T4_ZERO[k][:2]), *T4_S9, 0, 0, *T4[28][2:4]])
    chk.le("P2 baseline against the 22.4 table (nm)", 1e6 * top(np.abs(raw[0, POS] - base)), 1.0)
    t = time.perf_counter()
    c3, vrow, _ = run.vig(sess, "g1_p028", att, 28, lst, raw, row["rms_d_um"], zero_first=True, find_factor=True)
    t_vig = time.perf_counter() - t
    saved = np.array([ctx.m.vig["F1", v] for v in ("VUY", "VLY", "VUX", "VLX")])
    if vrow.get("vuy") is not None:
        c3.le("vig gives the saved factors", np.abs(np.array([vrow[k] for k in ("vuy", "vly", "vux", "vlx")]) - saved).max(), 1e-6)
    chk.items.update(c3.items)
    run_s = sum(len(ctx.launch(p, p in F_POSES).id) * per_ray + t_vig for p in RUN)
    extra.update(seconds_per_ray=per_ray, seconds_vig=t_vig, baseline=row, vig=vrow, run_minutes=run_s / 60)
    return not chk.failed()


def run_poses(run, sess):
    """Trace all poses of the run from zero, also after a failed pose. Return the failed records."""
    failed = []
    for path in (run.ctx.out / "done").glob("*.json"):  # all results must come from this session
        path.unlink()
    for pid in RUN:
        try:
            rec = run.pose(sess, pid)
        except ValueError as exc:  # incomplete output of one macro
            failed.append({"pose": pid, "failed": [repr(exc), "session ended, start the command again"]})
            print(f"pose {pid}: FAILED {exc!r}", flush=True)
            run.broken = True
            break
        print(f"pose {pid}: {rec['status']} {rec['failed'] or ''}", flush=True)
        if rec["status"] != "OK":
            failed.append({"pose": pid, "failed": rec["failed"]})
    return failed


def negative_control(run, sess):
    """Pose 6 with the wrong sign of BDE. The staged-ray check must fail."""
    ctx, p = run.ctx, run.ctx.poses[6]
    full = ctx.launch(6)
    s = np.isin(full.set, ["C", "B"])
    lst = SimpleNamespace(set=full.set[s], id=full.id[s], t=full.t[s], uv=full.uv[s], w=full.w[s], lost=full.lost)
    s3 = pose_s3(-p.A, p.X)
    raw, head, _ = run.trace_list(sess, "neg_p006", run.attempt("neg_p006"), lst, s3)
    b = raw[(lst.set == "B") & (raw[:, 1] == 0) & (raw[:, COL["x9"]] != 999)]
    keep = np.isin(lst.id[lst.set == "B"], b[:, 0])
    v = staged_values(b[:, 7:9], b[:, 9:11], b[:, 11:13], b[:, 13:15], b[:, 15:17])
    err = staged_error(v, ctx.staged[6][keep]) if len(b) else 0.0
    lost, chk = int((~keep).sum()), Checks()
    chk.le("BDE in CODE V is +4 (deg)", abs(head[5] + p.A), 1e-12)
    chk.eq("class mismatch with the Python trace", int((raw[:, 1] != trace(ctx.m, s3, lst.t).rt).sum()), 0)
    chk.add("staged-ray check rejects the wrong sign (mm, lost rays)", [err, lost], "> 1e-3 or lost > 0",
            err > 1e-3 or lost > 0)
    return chk


def validate(args):
    if not args.user_approved:
        raise SystemExit("STOP: this step needs the user's approval (--user-approved).")
    g1 = need_gate("G1")
    (OUT / "G2.json").unlink(missing_ok=True)  # a stopped run must not leave an old PASS
    ctx, chk, failed = Context(indices=g1["indices"]), Checks(), []
    run, sess = Runner(ctx, g1), Session(ctx, max(600000, 5000 * g1["seconds_per_ray"] * g1["part_rays"]))
    try:
        with sess:
            chk.items.update({f"negative control, {k}": v for k, v in negative_control(run, sess).items.items()})
            if not chk.failed():
                failed = run_poses(run, sess)
                if not run.broken:
                    run.end_zero(sess, chk)
    except Exception as exc:
        chk.add("run error", repr(exc), "none", False)
    chk.eq("failed poses", failed, [])
    chk.eq("complete poses", [p for p in RUN if run.complete(p)], RUN)
    chk.eq("session problems", getattr(sess, "problems", None), [])
    chk.eq("model hash unchanged", sha(MODEL), MODEL_SHA256)
    return save_gate(ctx, "G2", chk, build_tables(run))


# ---------------------------------------------------------------- tables (22.12)
POSE_COLS = ("pose set recording A_deg X_mm xde yde zde bde "
             "chief_x chief_y cen_x cen_y cenflux_x cenflux_y rms_d_um rmsflux_d_um "
             "rms_codev_um chief_px_x chief_px_y cen_px_x cen_px_y method n_total n_pass n_stop n_cornea n_fail "
             "n_nolaunch T_stop omega_sr omega_rel edge_in_pass edge_out_stop r4_max r5_max r6_max n_r6_gt7 n_gt410 "
             "n_gt450 conv_px conv_width max_dev_nm seconds status").split()
VIG_COLS = ("pose A_deg X_mm EPD_mm ENP_mm vuy vly vux vlx pred_vuy pred_vly pred_vux pred_vlx hy_p hy_m hx_p hx_m "
            "r16_R2 r16_R3 r16_R4 r16_R5 omega_vig_sr omega_vig_rel outline_min outline_max ell_clip ell_unfilled "
            "g_in_pass g_in_stop g_out_pass g_out_stop r1_rer r1_dev_nm seeded vig_status").split()
RAY_COLS = ["pose", "set_id", "u", "v", "w_area", *COL, "class"]
CMP_COLS = ("pose set A_deg X_mm ap_dx ap_dy flux_dx flux_dy R_pin_dx R_pin_dy R_fin_dx R_fin_dy R_fin_width "
            "M_pin_dx M_pin_dy M_fin_dx M_fin_dy M_fin_width width").split()


def cell(x):
    if x is None:
        return ""
    return repr(float(x)) if isinstance(x, (float, np.floating)) else str(x)


def csv_bytes(cols, rows):
    return ("\n".join([",".join(cols)] + [",".join(cell(r.get(c)) for c in cols) for r in rows]) + "\n").encode()


def class_name(rt):
    return {0: "PASS", -16: "STOP", -4: "CORNEA", -5: "CORNEA"}.get(rt, f"FAIL {rt}" if rt > 0 else "OTHER")


def build_tables(run):
    ctx, m = run.ctx, run.ctx.m
    poses, vigs, cmps, var, rays = [], [], [], [], []
    zero_rec = run.complete(28) or {"row": {}, "vig": {}}
    o0, v0 = zero_rec["row"].get("omega_sr"), zero_rec["vig"].get("omega_vig_sr")
    for pid in RUN:
        p, rec = ctx.poses[pid], run.complete(pid)
        base = {"pose": pid, "set": p.set, "recording": p.recording, "A_deg": p.A, "X_mm": p.X}
        if rec is None:
            tried = list((ctx.out / "macro").glob(f"p{pid:03d}_a*"))
            state = "FAILED" if tried else "MISSING"
            poses.append({**base, "status": state})
            vigs.append({**base, "vig_status": state})
            continue
        r, v = rec["row"], rec["vig"]
        s3 = dict(zip(("xde", "yde", "zde", "bde"), ctx.geo(pid).s3[[0, 1, 2, 4]] + 0.0))
        poses.append({**base, **s3, **r, "omega_rel": r["omega_sr"] / o0 if o0 else None, "status": "OK"})
        vigs.append({**base, **v, "omega_vig_rel": v["omega_vig_sr"] / v0 if v0 and v.get("omega_vig_sr") else None})
        chief, cen = np.array([r["chief_x"], r["chief_y"]]), np.array([r["cen_x"], r["cen_y"]])
        flux = np.array([r["cenflux_x"], r["cenflux_y"]])
        rp, rc, rw, mp, mc, mw = references(ctx, pid)
        c = {**base, "R_fin_width": r["rms_d_um"] - rw, "M_fin_width": r["rms_d_um"] - mw, "width": r["rms_d_um"]}
        for name, d in (("ap", cen - chief), ("flux", flux - cen), ("R_pin", chief - rp), ("R_fin", cen - rc),
                        ("M_pin", chief - mp), ("M_fin", cen - mc)):
            c[f"{name}_dx"], c[f"{name}_dy"] = d / PITCH
        cmps.append(c)

        lst, raw = ctx.launch(pid, rec["with_f"]), run.raw(rec)
        n22 = -np.sqrt(1 - raw[:, 21] ** 2 - raw[:, 22] ** 2, where=raw[:, 1] == 0, out=np.ones(len(raw)))
        alt = raw[:, 19:21] + 0.37461018046134 * raw[:, 21:23] / n22[:, None]
        sel = (lst.set == ("Q" if r["method"] == "ring" else "D")) & (raw[:, 1] == 0)
        ac, aw = moments(alt[sel], lst.w[sel])
        var.append({**base, "chief_x": alt[0, 0], "chief_y": alt[0, 1], "cen_x": ac[0], "cen_y": ac[1], "rms_d_um": aw})
        for s, uv, w, r in zip(lst.set, lst.uv, lst.w, raw):
            rays.append(",".join([str(pid), s, *map(cell, uv), cell(w), *(str(int(v)) for v in r[:5]), *map(cell, r[5:]),
                                  class_name(int(r[1]))]))
    out = ctx.out
    write_atomic(out / "p2_poses.csv", csv_bytes(POSE_COLS, poses))
    write_atomic(out / "p2_vig.csv", csv_bytes(VIG_COLS, vigs))
    write_atomic(out / "p2_compare.csv", csv_bytes(CMP_COLS, cmps))
    write_atomic(out / "p2_s21_variant.csv",
                 csv_bytes("pose set A_deg X_mm chief_x chief_y cen_x cen_y rms_d_um".split(), var))
    write_atomic(out / "p2_rays.csv.gz", gzip.compress(("\n".join([",".join(RAY_COLS), *rays]) + "\n").encode(), mtime=0))
    names = ["p2_poses.csv", "p2_vig.csv", "p2_compare.csv", "p2_s21_variant.csv", "p2_rays.csv.gz", "model.seq", "G1.json"]
    names += sorted(p.relative_to(out).as_posix() for p in (out / "raw").iterdir())
    write_json(out / "manifest.json", {"time": datetime.now().isoformat(), "model": MODEL_SHA256, "indices": m.n,
               "codev": read_json(out / "G1.json").get("codev") if (out / "G1.json").exists() else None,
               "process_lists": sorted(p.name for p in out.glob("processes_*.json")),
               "script": sha(Path(__file__)), "python": sys.version, "numpy": np.__version__,
               "files": {n: sha(out / n) for n in names}})

    def span(rows, cols):
        found = {c: [r[c] for r in rows if r.get(c) is not None] for c in cols}
        return {c: [min(v), max(v)] for c, v in found.items() if v}
    return {"n_ok": sum(r["status"] == "OK" for r in poses), "ranges": {
        **span(poses, ("rms_d_um", "T_stop", "omega_rel", "n_stop", "n_cornea", "n_fail", "max_dev_nm")),
        **span(vigs, ("vuy", "vly", "vux", "vlx", "ell_clip", "ell_unfilled")),
        **span(cmps, [c for c in CMP_COLS[4:] if c != "width"])}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("selftest", selftest), ("zero", zero), ("validate", validate)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name == "validate":
            p.add_argument("--user-approved", action="store_true", help="set only after the user agreed")
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
