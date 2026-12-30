"""CODE V check of the P1 forward model with the full Canon lens (zoom Z1, field F2). CURRENT_PLAN.md, Section 24.

Subcommands: selftest (G0), zero (G1), validate (G2).
selftest does not use CODE V. All output goes to runs/canon_p1.

canon_p2.py does all the work and does not change. This script loads its own copy of that module, so that other users
of canon_p2 do not see P1 data. load() corrects one rule of its trace. Then this script replaces only the names in
REPLACED. In canon_p2.py the tested LED is called F1 and its zoom Z2. p1_text exchanges the names in every text for
CODE V: F1 and F2, Z1 and Z2.
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs" / "canon_p1"
P2_SCRIPT = "9b1966372159ad56f0ca44b0d6bcda30426601c28acdff36980b11afb4ddbe06"  # the script that validated P2
# Rule 1 of 22.4: from S10 on, a ray takes the crossing nearest to the vertex. canon_p2.py takes d.n > 0 there. This is
# the same crossing for all light that goes to the lens, but not for a ray that goes away from it (direction z > 0).
SIDE_P2 = "-b + root if k < 6 else -b - root"
SIDE = "np.where((k < 6) | ((k > 6) & (e[:, 2] > 0)), -b + root, -b - root)"


def load():
    """A copy of canon_p2 with the correct rule 1. The file does not change."""
    path = HERE / "canon_p2.py"
    data = path.read_bytes()
    text = data.decode("ascii")
    if hashlib.sha256(data).hexdigest() != P2_SCRIPT or text.count(SIDE_P2) != 1:
        raise SystemExit("STOP: canon_p2.py is not the script that validated P2.")
    module = ModuleType("canon_p1_base")
    module.__file__ = str(path)
    exec(compile(text.replace(SIDE_P2, SIDE), str(path), "exec"), vars(module))
    return module


c = load()

# Predicted before the P1 run (24.4). Launch, chief ray and centroid at S22 (mm), RMS diameter (um), then VUY VLY VUX VLX
TABLE = {
    28: (-0.144256579709539, 0.321304858401636, 0.849187975497, 1.097118914583, 0.849230597455, 1.097316237631, 20.378112,
         0.0258892, 0.0249613, 0.2490646, 0.2516246),
    1: (-0.208486631008622, 0.321417578749646, 1.701644244718, 1.100556179518, 1.701800014870, 1.100755319173, 13.612687,
        0.0035885, 0.0026227, 0.2552885, 0.2582767),
    6: (-0.124102303844285, 0.321125278825339, 0.624132480908, 1.084457510319, 0.624144582550, 1.084653131802, 27.342269,
        0.0397152, 0.0387993, 0.2618422, 0.2644851),
    37: (-0.188030388918794, 0.321410895157966, 1.400180574294, 1.109104039976, 1.400296919961, 1.109303440091, 10.350516,
         0.0048097, 0.0038498, 0.2402012, 0.2428491),
    42: (-0.103899793889625, 0.321036743419380, 0.342038002878, 1.092267017809, 0.342012393924, 1.092462817700, 35.670880,
         0.0401956, 0.0393105, 0.2440611, 0.2464064),
    201: (-0.273170572970614, 0.314476809402586, 3.157128504637, 1.062560483870, 3.157469423032, 1.062756326744, 31.206606,
          0.0082317, 0.0075700, 0.2736499, 0.2781290),
    203: (-0.190427939918165, 0.314419567700813, 2.022451571508, 1.048249042349, 2.022645412900, 1.048441698813, 11.046270,
          0.0463166, 0.0456001, 0.2907058, 0.2947198),
    210: (-0.118443128436717, 0.313489665493761, 0.883701075797, 1.123725772075, 0.883744712678, 1.123923133451, 40.900476,
          0.0213367, 0.0207195, 0.1570866, 0.1591449),
    212: (-0.037962380165404, 0.312849366737631, -0.102079121802, 1.103386520471, -0.102169740633, 1.103579995021, 73.403665,
          0.0540985, 0.0535811, 0.1552634, 0.1572121)}
HIT = (-3.141083808506470, -1.370782397207382, 0.773214498340079)  # chief ray at the zero pose: S4, S5 and S6
HIT_S9 = (-0.010696397857708, -0.013819343592137)
CODEV_CHIEF = (0.858050106, 1.108524195)  # from CODE V, HANDOFF 1a: zero pose with S9 = 25.37241481075184
# 24.5. Launch and class. Direction z at S9 is positive for 8001, 8002, 8004, 8008 to 8010, 8012 and 8013.
CONTROLS = {8001: (0.22545148, 0.32130486, -4),
            8002: (0.22520035, 0.32130486, 10),
            8003: (-0.7443, 0.9213, 4),
            8004: (-0.0503, 0.0193, -4),
            8005: (-0.0694, 0.01734, 4),
            8006: (0.0582, 0.3488, 10),
            8007: (-0.1503, 0.2828, 15),
            8008: (0.2192, 0.3008, 15),  # known from CODE V, G1 attempt 1
            8009: (0.2211, 0.2315, -4),
            8010: (0.2140, 0.2705, 15),
            8011: (-0.1265, 0.2820, 15),
            8012: (0.0720, 0.3200, 10),
            8013: (0.1890, 0.1485, -4)}
RAYSIN_ENDS = [10, 10, 4, 10, 4, 10, 15, 15, 0, 15, 15, 10, 15]  # surface where RAYSIN loses the ray. 0: none
# Points of 8009 at S9, S16 and S22 (mm)
R8009 = (-1.588949439855, -0.638559023621, -1.130937695288, -0.430816870676, -1.386246844148, 2.124288111753)


# ---------------------------------------------------------------- names in the texts for CODE V
def p1_text(text):
    for old, new in (("SET VIG N Y", "SET VIG Y N"), ("RAYTRA(2,1,1,", "RAYTRA(1,1,1,"), ("RAYSIN(2,1,", "RAYSIN(1,1,"),
                     ("RMSSPOT(2,1,1,", "RMSSPOT(1,2,1,")):
        text = text.replace(old, new)
    return re.sub(r"\b([FZ])([12])\b", lambda name: name[1] + "21"[int(name[2]) - 1], text)


def check_macro(text, m, allow_zero=False, base=c.check_macro):
    """Check the text with the names of canon_p2, exchange the names, and give SET VIG a start value for F1 in Z1.

    SET VIG stops for the complete zoom if CODE V does not find one of its chief rays. F1 is the first field of Z1.
    """
    text = p1_text(base(text, m, allow_zero))
    if "\nSET VIG Y N\n" in text:
        text = text.replace("\nSET VIG Y N\n", "\nCRA W1 Z1 F1 0 0 {} {}\nSET VIG Y N\n".format(*map(c.g17, m.f1_start)))
        text = text.replace("\nRTN\n", "\nDEL CRA W1 Z1 F1\nRTN\n")
    return text


def f1_model(m):
    """The same lens with the LED of F1."""
    other = c.SimpleNamespace(**vars(m))
    other.xob, other.yob = (float(m.head[name][0]) for name in ("XOB", "YOB"))
    return other


def f1_start(m, s3, t0):
    """Point of the F1 chief ray on S1 (mm). First guess: F1 and F2 cross the plane y = 0 at the same point."""
    other = f1_model(m)
    led = np.array([other.xob, other.yob])
    ratio = 1 + m.thi[0] * t0[1] / m.yob  # y on S1 / y of the LED, for F2
    guess = t0 + (1 - ratio) * (np.array([m.xob, m.yob]) - led) / m.thi[0]
    return led + m.thi[0] * c.aim(other, s3, [[0.0, 0.0]], guess[None], "s16")[0]


class Runner(c.Runner):
    def vig(self, sess, stem, att, pid, *args, **options):
        g = self.ctx.geo(pid)
        self.ctx.m.f1_start = f1_start(self.ctx.m, g.s3, g.t0)
        return super().vig(sess, stem, att, pid, *args, **options)


class Session(c.Session):
    def command(self, text, strict=True):  # DEL CRA is the only direct command with a field and a zoom
        if text.startswith("SLI"):  # sides for run.log, in no check (24.5). SLI lists one zoom, SID gives each zoom
            text = "SLI S4..22 ALL" + "".join(f";EVA (SID S{k} Z{z})" for z in (1, 2) for k in (5, 6, 10, 15, 21))
        return super().command(p1_text(text) if text.startswith("DEL CRA") else text, strict)


class Checks(c.Checks):
    def add(self, name, value, limit, ok):
        return super().add(p1_text(name).replace("P2 baseline against the 22.4", "P1 baseline against the 24.4"), value, limit, ok)


def write_json(path, obj):
    text = json.dumps(c.plain(obj), indent=1)
    c.write_atomic(path, text.replace('"vuy_f2_z1"', '"vuy_f1_z2"').replace('"p2_', '"p1_'))


# ---------------------------------------------------------------- data of P1
def parse_model(text, base=c.parse_model):
    """The lens in zoom Z1 with the LED of field F2, stored under the names of canon_p2 (F1, Z2).

    In Z1 the mirror is S4, in air. S5 and S6 are dummy surfaces with the same shape and no distance. The trace of
    canon_p2 reflects at S5. S4, S5 and S6 are at one place, so this gives the same ray and the same hits.
    """
    m = base(text)
    for (name, key), v in m.zoo.items():
        if key.startswith("S") and name in ("THI", "CUY", "K"):
            {"THI": m.thi, "CUY": m.c, "K": m.K}[name][int(key[1:])] = v[0]
    m.xob, m.yob = float(m.head["XOB"][1]), float(m.head["YOB"][1])
    m.n_eye = 1.0
    m.zoo = {(name, {"F1": "F2", "F2": "F1"}.get(key, key)): v[::-1] for (name, key), v in m.zoo.items()}
    m.epd = m.zoo["EPD", ""][1]
    m.vig = {(f, v): m.zoo[v, f][1] for f in ("F1", "F2") for v in ("VUY", "VLY", "VUX", "VLX")}
    return m


def check_model_table(m, base=c.check_model_table, base_parse=c.parse_model):
    """The file has the values of 22.2, and P1 has the values of 24.2. Return the list of differences."""
    bad = base(base_parse(c.MODEL.read_bytes().decode("ascii")))
    front, conic = 1 / 7.880402425807968, -0.2623181731074862
    for name, value, want in (
            ("LED", [m.xob, m.yob, m.thi[0]], [0.548479531211296, -9.588602539753657, 38.9937200698235]),
            ("THI S4 to S6", m.thi[4:7], [0, 0, 0]), ("CUY S4 to S6", m.c[4:7], [front, 0.1268970727592597, front]),
            ("K S4 to S6", m.K[4:7], [conic] * 3), ("EPD", [m.epd], [0.158885]),
            ("mode of S4 and S5", [m.zoo["RMD", s][1] for s in ("S4", "S5")], ["REFL", "REFR"]),
            ("glass of S4 to S6", [m.surf[k]["extra"] for k in (4, 5, 6)], [["REFL"], ["AIR"], []])):
        if [*value] != want:
            bad.append(name)
    return bad


def load_staged():
    data = np.genfromtxt(c.STAGED / "expected" / "C2_rays_P1.csv", delimiter=",", names=True)
    data = data[np.abs(data["Df"] - c.DF_R) < 1e-9]
    for a in "xy":  # P1 hits the eye once: S4, S5 and S6 have the same point
        data[f"rear_{a}"] = data[f"front2_{a}"] = data[f"front1_{a}"]
    out = {p: data[data["pose"] == p] for p in range(1, 51)}
    for p, d in out.items():
        if len(d) != 61 or np.any(d["error"] != 0):
            raise RuntimeError(f"Staged table: pose {p} has {len(d)} usable rays, not 61")
    return out


class Context(c.Context):
    def __init__(self, out=OUT, indices=None):
        super().__init__(out, indices)


def build_tables(run, base=c.build_tables):
    result = base(run)  # the manifest already has the P1 file names, see write_json
    for path in run.ctx.out.glob("p2_*"):
        c.replace_retry(path, path.with_name("p1_" + path.name[3:]))
    return result


# ---------------------------------------------------------------- comparison with CODE V
def raysin_ends(m, s3, t):
    """The surface where RAYSIN loses each ray, 0 if none. RAYSIN goes on after an aperture."""
    return c.trace(c.SimpleNamespace(**{**vars(m), "cir": {}}), s3, t).rt


def evaluate_rays(ctx, pid, lst, raw, header, s3=None, base=c.evaluate_rays):
    """The checks of canon_p2, with the surface where RAYSIN loses each ray. Two facts are new in P1 (24.5):
    CODE V can report a ray as lost and as blocked at one surface. A ray that goes away from the lens crosses the dummy
    surfaces S5 and S6 twice, so the control rays are not compared there."""
    ends = raysin_ends(ctx.m, ctx.geo(pid).s3 if s3 is None else s3, lst.t)
    wrong = int((raw[:, 2:4] != ends[:, None]).any(1).sum())
    raw = raw.copy()
    raw[(raw[:, 1] > 0) & (raw[:, 4] == raw[:, 1]), 4] = 0
    control = lst.set == "K"
    raw[control, 9:13] = np.tile(raw[control, 7:9], 2)
    chk, row = base(ctx, pid, lst, raw, header, s3)
    chk.eq("rays that RAYSIN loses at another surface", wrong, 0)
    return chk, row


# ---------------------------------------------------------------- G0
def selftest(_):
    ctx, chk = c.Context(), c.Checks()
    m, zero = ctx.m, ctx.geo(28)
    chk.eq("model table differences", c.check_model_table(m), [])
    listed = [s.split(maxsplit=1) for s in (c.STAGED / "MANIFEST.local.sha256").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    chk.eq("changed staged files", [n for h, n in listed if c.sha(c.STAGED / n.strip().lstrip("*")) != h.lower()], [])
    worst = c.top([c.staged_error(c.staged_from_trace(c.trace(m, c.pose_s3(ctx.poses[p].A, ctx.poses[p].X), c.staged_launch(d))), d)
                   for p, d in ctx.staged.items()])
    chk.le("staged rays, poses 1-50 (mm)", worst, 1e-9)
    saved = np.array([m.vig["F1", v] for v in ("VUY", "VLY", "VUX", "VLX")])
    chk.le("factors that CODE V saved in the model file", np.abs(zero.vig - saved).max(), 1e-8)
    old = c.parse_model(ctx.model_bytes.decode("ascii"))
    old.thi[9] = c.S9_CALC
    xy = c.trace(old, zero.s3, c.chief_ray(old, 0, 0)[None]).pos[22][0, :2]
    chk.le("chief ray of CODE V at the calculated S9 (mm)", np.abs(xy - CODEV_CHIEF).max(), 1e-9)

    tr = c.trace(m, zero.s3, zero.t0[None])
    chk.le("24.4 zero-pose hits (mm)", c.top([*(np.abs(tr.pos[k][0] - HIT).max() for k in (4, 5, 6)),
                                             np.abs(tr.pos[9][0, :2] - HIT_S9).max()]), 1e-9)
    uv, w = c.ring_set(6, 16)
    errors = []
    for pid, want in TABLE.items():
        g = ctx.geo(pid)
        xy, width = c.moments(c.trace(m, g.s3, c.aim_from(m, g.s3, uv * c.R_STOP, g.t0)).pos[22][:, :2], w)
        got = np.concatenate([g.t0, c.trace(m, g.s3, g.t0[None]).pos[22][0, :2], xy, [width], g.vig])
        errors.append(np.abs(got - want))
    e = np.max(errors, axis=0)
    chk.le("24.4 table positions (mm)", e[:6].max(), 1e-9)
    chk.le("24.4 table diameters (um)", e[6], 1e-5)
    chk.le("24.4 table factors", e[7:].max(), 5.1e-8)

    p6, d6 = ctx.poses[6], ctx.staged[6]
    s3 = c.pose_s3(p6.A, p6.X)
    for name, args in (("BDE = -A", dict(s3=c.pose_s3(-p6.A, p6.X))), ("XOD = 0", dict(s3=s3, xod=0.0)),
                       ("YDE omitted", dict(s3=s3 * [1, 0, 1, 1, 1, 1])), ("no RET", dict(s3=s3, ret=False))):
        err = c.staged_error(c.staged_from_trace(c.trace(m, args.pop("s3"), c.staged_launch(d6), **args)), d6) * 1e6
        chk.add(f"wrong mapping is found: {name} (nm)", err, "> 1", err > 1)
    m.f1_start, other, r16 = f1_start(m, zero.s3, zero.t0), f1_model(m), []
    for g in map(ctx.geo, c.RUN):
        tr = c.trace(other, g.s3, (f1_start(m, g.s3, g.t0) - [[other.xob, other.yob]]) / m.thi[0])
        r16.append(np.hypot(*tr.pos[16][0, :2]) if tr.rt[0] == 0 else np.inf)
    chk.le("start values of the other LED: distance from the stop centre, 19 poses (mm)", max(r16), 1e-7)
    t = [v[:2] for v in CONTROLS.values()]
    tr = c.trace(m, zero.s3, t)
    chk.eq("control ray classes", tr.rt.tolist(), [v[2] for v in CONTROLS.values()])
    chk.eq("control rays, surface where RAYSIN ends", raysin_ends(m, zero.s3, t).tolist(), RAYSIN_ENDS)
    chk.le("control ray 8009 at S9, S16 and S22 (mm)", np.abs(np.concatenate([tr.pos[k][8, :2] for k in (9, 16, 22)]) - R8009).max(), 1e-9)
    planned = [(ctx.geo(p).s3, ctx.launch(p, p in c.F_POSES)) for p in c.RUN]
    away = [c.trace(m, s3, lst.t[lst.set != "K"], 9).dir[9][:, 2].max() for s3, lst in planned]
    chk.le("largest direction z at S9 of the other rays, 19 poses", max(away), -0.99)

    bad, grid = 0, [(a, x) for a in np.linspace(-c.A_MAX, c.A_MAX, 51) for x in np.linspace(-1.5, 1.0, 6)]
    for i, (a, x) in enumerate(grid, 1000):
        ctx.poses[i] = c.SimpleNamespace(A=a, X=x)
        lst = ctx.launch(i)
        rt = c.trace(m, ctx.geo(i).s3, lst.t).rt
        bad += len(lst.lost) + int((~np.isin(rt, (0, -16)) | (np.isin(lst.set, list("CQTD")) & (rt != 0))).sum())
    chk.eq(f"scan of A and X, {len(grid)} poses: rays with another class", bad, 0)

    # The three macros as CODE V gets them. They go to the folder selftest for the audit.
    texts = {"lens": c.macro_lens(m, "lens.txt")[0], "a": c.macro_a(m, zero.s3, "launch.txt", "a.txt", 5),
             "b": c.macro_b("b.txt", True, (1.0, 2.0))}
    for name, text in texts.items():
        c.write_atomic(OUT / "selftest" / f"macro_{name}.seq", c.check_macro(text, m, True))
    passed = []
    for line in ("AUT", 'SAV "x"', "SET EPD", "SET VIG", "EPD Z2 0.05", "THI S9 25", "DEZ 2", "WRL x", "RES x",
                 "VUY F1 Z2 0.5", "OUT N;AUT", "BDE S3 25.1", "BDE S3 -25.1"):
        try:
            c.check_macro(texts["a"] + line + "\n", m)
            passed.append(line)
        except ValueError:
            pass
    chk.eq("forbidden macro lines that were accepted", passed, [])
    return c.save_gate(ctx, "G0", chk, {"canon_p2": P2_SCRIPT})


REPLACED = dict(
    __file__=__file__, __doc__=__doc__, OUT=OUT, CHIEF0=np.array(TABLE[28][:2]), CONTROLS=CONTROLS,
    STAGED_LED=(0.10048108167179458, -9.605242151350458, 24.729817344994817),
    T4={28: TABLE[28]}, T4_ZERO=dict.fromkeys((4, 5, 6), HIT), T4_S9=HIT_S9,  # the zero-pose values that G1 needs
    parse_model=parse_model, check_model_table=check_model_table, load_staged=load_staged, check_macro=check_macro,
    write_json=write_json, build_tables=build_tables, selftest=selftest, Checks=Checks, Context=Context, Session=Session,
    Runner=Runner, evaluate_rays=evaluate_rays)
assert all(hasattr(c, name) for name in REPLACED)
vars(c).update(REPLACED)

if __name__ == "__main__":
    sys.exit(c.main())
