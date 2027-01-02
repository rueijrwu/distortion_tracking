"""Check the Canon forward trace of the native library. One command, no build and no CODE V necessary:

    python native/tests/check_canon.py [--library PATH] [--codev-only]

1 Files     The reference files and the model file have the recorded hashes. The library names the same model.
2 Lens      The built-in lens equals the model file (read by Script/canon_seq.py). Only the last digit may differ (1e-15 of
            the value), because Windows and Linux can round sine and cosine differently.
3 Rays      (cornea edge 7.0 mm, as in these CODE V runs) Every stored CODE V ray except the control rays: passed, outside the stop or invalid as in CODE V, and
            position within 1 nm.
4 Spots     The CODE V pose table: chief ray, centroids and RMS diameter within 1 nm.
5 General   CODE V rays for P1 and P2 from both LEDs (Z1 to Z4 of the model file): all eye movements, other LEDs, camera and
            eye, a rear offset and tilt, and the cornea edge, within 1 nm. The parameters go through Script/canon_rig.py.
            Then random rigs and poses against Script/canon_seq.py.
6 Faults    Four wrong lens numbers must fail check 3.
7 Interface Larger angles, errors, repeatability, threads. Speed is only printed.
8 Rig       The default parameters give the built-in lens bit for bit. A fit finds changed values again (needs SciPy).

The default library is the tracked one in native/bin. Use --library to check a new build.
--codev-only leaves out check 2, the random part of 5, and 8. --write-lens writes native/src/canon_lens.inc from the model file.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "Script"))
MODEL = ROOT / "codev_finite_pupil" / "p2_canon_model.seq"
REFERENCE = ROOT / "codev_finite_pupil" / "reference"
LENS_FILE = ROOT / "native" / "src" / "canon_lens.inc"
SPOTS = {1: ("p1", "LED1, zoom Z1"), 2: ("p2", "LED2, zoom Z4")}
NM = 1e6            # nm per mm
CODEV_NM = 1.0      # limit against CODE V
PYTHON_NM = 1e-4    # limit against Python
OLD_EDGE_MM = 7.0    # cornea edge of the file of the 19 poses
OLD_MODEL = "8d652d880ca88fcbe7555df9b4cdfdca88733d8cad2e1db4bea530295f66e1d1"  # file of the 19 poses, Git commit 060014c
S9_MM = 24.21582086309779  # help plane S9 of the old file, behind the first lens vertex. The stored rays have its crossings
failed = []


def check(name, ok, text=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{': ' if text else ''}{text}")
    if not ok:
        failed.append(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- the lens data and their one source
def parsed(spot):
    """The model file as the values of the C struct, in the order of the struct."""
    from canon_seq import DEC, Model
    m = Model(MODEL.read_bytes().decode("latin-1"), spot)
    s = m.surf
    place = lambda k: [s[k].dec["XDE"], s[k].dec["YDE"], s[k - 1].THI + s[k].dec["ZDE"]]
    tilt = lambda k: [s[k].dec[n] for n in ("ADE", "BDE", "CDE")]
    plain = all(not any(s[k].dec.values()) and not s[k].kind for k in range(1, m.sensor + 1) if k not in (1, 3, 7, 8))
    if (m.front, m.rear, m.out, m.label["CAM_F"], m.stop, m.sensor, s[7].ret, s[0].THI, s[2].THI, plain) != (4, 5, 6, 8, 14, 20, 2, 0, 0, True):
        raise SystemExit("The model file does not have the surfaces of Section 25.")
    new = [None, None, None, None, 4, 5, 6, None, None, None, *range(8, 21)]      # surface of the file for S0 to S22
    column = lambda f, empty: [empty if k is None else f(k) for k in new]
    thickness = column(lambda k: s[k].THI, 0.0)
    thickness[8:10] = -S9_MM, S9_MM
    clear = column(lambda k: np.inf if k in (m.out, m.sensor) else s[k].cir, np.inf)
    return [m.place(), [-s[3].dec["XOD"], 0.0 - s[3].dec["YOD"], s[3].THI], tilt(4), [s[5].dec["XDE"], s[5].dec["YDE"]], tilt(5), place(8), tilt(8), thickness,
            column(lambda k: s[k].c, 0.0), column(lambda k: s[k].K, 0.0), column(lambda k: m.index[k], 1.0), clear]


def same_numbers(a, b):
    """Equal, except for the last digit: sine and cosine are not rounded the same on all systems."""
    return np.shape(a) == np.shape(b) and bool(np.isclose(a, b, rtol=1e-15, atol=0).all())


def same_text(a, b):
    """The same text, with same_numbers() for its decimal numbers."""
    number = r"-?\d+\.\d+(?:e[+-]?\d+)?"
    return (re.sub(number, "#", a) == re.sub(number, "#", b)
            and same_numbers(np.array(re.findall(number, a), float), np.array(re.findall(number, b), float)))


def lens_text():
    """The text of canon_lens.inc. repr() gives each double exactly."""
    def number(v):
        return "kInf" if np.isinf(v) else repr(float(v))

    def group(v):
        return number(v) if np.isscalar(v) else "{" + ", ".join(map(number, v)) + "}"
    lines = ["// Generated by native/tests/check_canon.py --write-lens. Do not edit.",
             "// Source: codev_finite_pupil/p2_canon_model.seq. Glass indices at 850 nm: read from CODE V."]
    lens = []
    for spot, (_, where) in SPOTS.items():
        values = parsed(spot)
        lens += [f"    {{sizeof(p2f_canon_lens), {spot},  // P{spot}: {where}",
                 *("     " + group(v) + "," for v in values[:-1]), "     " + group(values[-1]) + "},"]
    lines += [f'constexpr char kModelSha256[] = "{sha(MODEL)}";', "constexpr p2f_canon_lens kLens[] = {", *lens, "};"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the CODE V reference
def reference(name):
    lines = gzip.decompress((REFERENCE / f"{name}_rays.csv.gz").read_bytes()).decode().splitlines()
    head, table = lines[0].split(","), np.array([s.split(",") for s in lines[1:]])
    with open(REFERENCE / f"{name}_poses.csv", newline="") as f:
        poses = {int(r["pose"]): r for r in csv.DictReader(f)}
    col = {n: table[:, i] for i, n in enumerate(head)}
    number = {n: col[n].astype(float) for n in ("tx", "ty", "sx", "sy", "l22", "m22", *(f"{a}{k}" for k in (4, 5, 6, 9, 16, 22) for a in "xy"))}
    pose = np.where(col["set_id"] == "K", -1, col["pose"].astype(int))  # K: control rays, no light of the spot
    return poses, {p: ({n: v[pose == p] for n, v in number.items()}, col["class"][pose == p]) for p in poses}


def compare_rays(model, poses, rays, surfaces):
    """Number of rays, class differences, largest error (nm)."""
    n = kinds = 0
    worst = 0.0
    for p, (v, names) in rays.items():
        state, k = model.trace(float(poses[p]["A_deg"]), float(poses[p]["X_mm"]), np.column_stack([v["tx"], v["ty"]]))
        n += len(k)
        kinds += int((np.select([k == 0, k == -16], ["PASS", "STOP"], "invalid") != names).sum())
        pairs = [(state[:, surfaces.index(s), i], v[f"{a}{s}"]) for s in (4, 5, 6, 9, 16, 22) for i, a in enumerate("xy")]
        pairs += [(state[:, surfaces.index(22), 3 + i], v[a]) for i, a in enumerate(("l22", "m22"))]
        nine = state[:, surfaces.index(9), 3:]
        pairs += [(nine[:, i] / nine[:, 2], v[a]) for i, a in enumerate(("sx", "sy"))]
        for ours, codev in pairs:
            worst = max(worst, np.nanmax(np.abs(ours - codev), initial=0) * NM)
    return n, kinds, worst


def check_spot(spot, args):
    from canon_native import SURFACES, CanonModel
    name, where = SPOTS[spot]
    model = CanonModel(spot, args.library)
    print(f"P{spot} ({where}), {model.library}")
    gates = [json.loads((REFERENCE / f"{name}_{g}.json").read_text()) for g in ("G1", "G2")]
    general = json.loads((REFERENCE / "general.json").read_text())
    check("1 the library, the model file and the CODE V run name one model",
          model.model_sha256 == sha(MODEL) == general["model_sha256"] and {g["model"] for g in gates} == {OLD_MODEL}
          and all(g["result"] == "PASS" for g in (*gates, general)))
    poses, rays = reference(name)
    edge = model.lens.clear_radius_mm[4:6]

    if not args.codev_only:
        ours = [getattr(model.lens, f[0]) for f in model.lens._fields_[2:]]
        check("2 the built-in lens equals the model file",
              all(same_numbers(np.array(a), np.array(b)) for a, b in zip(ours, parsed(spot), strict=True)))
        check("2 the glass indices are the values read from CODE V",
              all(model.lens.index[int(k)] == float(v) for k, v in gates[0]["indices"].items()))

    model.lens.clear_radius_mm[4:6] = [OLD_EDGE_MM] * 2
    n, kinds, worst = compare_rays(model, poses, rays, SURFACES)
    check("3 CODE V rays", n > 60000 and kinds == 0 and worst <= CODEV_NM,
          f"{n} rays, {kinds} class differences, largest {worst:.1e} nm")

    pose = np.array([(float(r["A_deg"]), float(r["X_mm"])) for r in poses.values()])
    r = model.spots(pose[:, 0], pose[:, 1])
    table = {k: np.array([float(q[k]) for q in poses.values()]) for k in
             ("chief_x", "chief_y", "cen_x", "cen_y", "cenflux_x", "cenflux_y", "rms_d_um", "omega_sr")}
    error = {f: max(np.abs(r[f][:, i] - table[f"{t}_{a}"]).max() for i, a in enumerate("xy")) * NM
             for f, t in (("chief_mm", "chief"), ("centroid_mm", "cen"), ("flux_centroid_mm", "cenflux"))}
    error["rms_diameter_mm"] = np.abs(r["rms_diameter_mm"] * 1e3 - table["rms_d_um"]).max() * 1e3
    solid = np.abs(r["solid_angle_sr"] / table["omega_sr"] - 1).max()
    ring = all(q["method"] == "ring" for q in poses.values())
    check("4 CODE V pose table", ring and max(error.values()) <= CODEV_NM and solid <= 1e-6,
          f"{len(pose)} poses, " + ", ".join(f"{k} {v:.1e} nm" for k, v in error.items()) + f", solid angle {solid:.1e}")

    model.lens.clear_radius_mm[4:6] = edge
    check_general(spot, args)

    for label, change in (("camera roll with the other sign", lambda q: q.camera_tilt_deg.__setitem__(2, -q.camera_tilt_deg[2])),
                          ("camera 0.001 mm to the side", lambda q: q.camera_mm.__setitem__(1, q.camera_mm[1] + 1e-3)),
                          ("one glass index + 1e-6", lambda q: q.index.__setitem__(20, q.index[20] + 1e-6)),
                          ("conic of the cornea = 0", lambda q: q.conic.__setitem__(slice(None), [0] * 23))):
        wrong = CanonModel(spot, args.library)
        wrong.lens.clear_radius_mm[4:6] = [OLD_EDGE_MM] * 2
        change(wrong.lens)
        _, kinds, worst = compare_rays(wrong, poses, rays, SURFACES)
        check("6 fault is found: " + label, kinds > 0 or worst > CODEV_NM, f"{kinds} classes, largest {worst:.1e} nm")

    check_interface(model, CanonModel(spot, args.library))


def check_general(spot, args):
    from canon_native import SURFACES
    from canon_rig import Rig
    from canon_seq import CASES, Model
    table = list(csv.DictReader(gzip.decompress((REFERENCE / "general_rays.csv.gz").read_bytes()).decode().splitlines()))
    places = [SURFACES.index(k) for k in (4, 5, 6, 16, 22)]
    text, rng = MODEL.read_bytes().decode("latin-1"), np.random.default_rng(spot)
    with open(REFERENCE / "p1_poses.csv", newline="") as f:
        old = {r["pose"]: (*(float(r[k]) for k in ("xde", "yde", "zde")), 0.0, float(r["bde"]), 0.0) for r in csv.DictReader(f)}

    def model(rig, led):
        m = rig.model(spot, args.library, led)
        m.stage_axis = (1.0, 0.0, 0.0)                      # these poses give the place of the eye along x, y and z
        return m
    for led in (1, 2):
        zoom, n, worst, wrong = 2 * (spot - 1) + led, 0, 0.0, 0
        cases = {}
        for r in table:
            if r["zoom"] == str(zoom):
                cases.setdefault(r["case"], []).append([float(v) for k, v in r.items() if k not in ("case", "zoom")])
        for name, rows in cases.items():
            (x, y, z, v, a, t), change = CASES.get(name) or (old[name], {})
            rows = np.array(rows)
            state, kind = model(Rig(change), led).trace(a, x, rows[:, :2], Y=y, Z=z, V=v, T=t)
            n, wrong = n + len(rows), wrong + int((np.isin(kind, (0, -16), invert=True) != (rows[:, 2] != 0)).sum())
            worst = np.maximum(worst, np.nanmax(np.abs(state[:, places, :2].reshape(len(rows), -1) - rows[:, 3:]), initial=0) * NM)
        expected = 97 * (len(CASES) + (len(old) if led != spot else 0))
        check(f"5 CODE V rays of Z{zoom}, P{spot} from LED{led}", n == expected and wrong == 0 and worst <= CODEV_NM,
              f"{n} rays, {wrong} edge differences, largest {worst:.1e} nm")
    if args.codev_only:
        return
    size, worst, count = {"led": 0.5, "camera": 0.5, "cornea": 0.3, "pivot": 0.3, "front": 0.1, "rear": 0.1}, 0.0, 0
    for i in range(60):
        rig, led = Rig(), 1 + i % 2
        rig.set({k: v + rng.uniform(-1, 1) * size.get(k.split(".")[0].rstrip("12"), 0) for k, v in rig.p.items()})
        rig.set({"eye.thickness": rng.uniform(0.45, 0.65)})
        x, y, z, v, a, t = pose = rng.uniform(-1, 1, 6) * (1, 1, 1, 10, 20, 20)
        m, more = model(rig, led), dict(Y=y, Z=z, V=v, T=t)
        r = m.spots(a, x, **more)
        if r["status"]:
            continue
        launch = np.vstack([r["launch"], m.aim(a, x, [[1.2, 0], [0, 1.2], [-1.2, 0], [0, -1.2]], **more)[0]])
        f = Model(text, spot, led)
        f.put(f.values(rig.p, pose))
        ours, theirs = m.trace(a, x, launch, **more)[0][:, places, :2], f.trace(launch, edges=False)[:, [4, 5, 6, 14, 20], :2]
        count, worst = count + 1, np.maximum(worst, np.abs(ours - theirs).max() * NM)
    check("5 random rigs and poses against Python", count >= 30 and worst <= PYTHON_NM, f"{count} poses, largest {worst:.1e} nm")


def check_rig(args):
    from canon_native import CanonModel
    from canon_rig import RIG, Rig, fit
    print("Rig (P1 and P2 together)")
    check("8 the default parameters give the built-in lens bit for bit",
          all(bytes(Rig().model(s, args.library).lens) == bytes(CanonModel(s, args.library).lens) for s in SPOTS))
    try:
        import scipy.optimize  # noqa: F401
    except ImportError:
        print("  ----  8 the fit was not checked: SciPy is not installed")
        return
    rng = np.random.default_rng(3)
    true = Rig({n: Rig().p[n] + rng.uniform(-1, 1) * (0.002 if n.startswith("stage") else 0.2) for n in RIG})
    a, x = (q.ravel() for q in np.meshgrid(np.linspace(-25, 25, 11), [-1.5, 0.0, 1.0]))
    r = fit(Rig(), true.pixels(a, x), RIG, A=a, X=x)
    error = max(abs(r["values"][n] - true.p[n]) for n in RIG)
    check("8 a fit of made data finds the changed values", r["converged"] and error < 1e-6, f"{len(RIG)} values, largest error {error:.1e}")


def check_interface(model, changed):
    rng = np.random.default_rng(1)
    a, x = rng.uniform(-25, 18, 2000), rng.uniform(-1.5, 1, 2000)
    start = time.perf_counter()
    r = model.spots(a, x)
    seconds = time.perf_counter() - start
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(lambda i: model.spots(a[i::4], x[i::4]), range(4)))
    same = all(p.tobytes() == r[i::4].tobytes() for i, p in enumerate(parts)) and model.spots(a, x).tobytes() == r.tobytes()
    check("7 a repeat and four threads give the same bits", same)

    def raises(kind, call):
        try:
            call()
        except kind:
            return True
        return False
    wide = model.spots(np.append(np.arange(-60, 19), 180), 0)  # larger angles work; at 180 deg there is no spot
    changed.lens.clear_radius_mm[4] = model.spots(0, 0)["eye_radius_mm"][0] - 1e-6   # the chief ray passes, one stop ray does not
    part, lost = changed.spots(0, 0), wide[-1]
    check("7 poses outside the CODE V range are calculated", not wide["status"][:-1].any() and np.isfinite(wide["chief_mm"][:-1]).all())
    fan, kind = model.trace(0, 0, model.spots(0, 0)["launch"] + np.column_stack([np.linspace(-1, 1, 201)] * 2))
    good = np.isin(kind, (0, -16))                          # the other rays are invalid
    check("7 an invalid ray and a pose without a complete spot give only NaN",
          good.any() and not good.all() and np.isfinite(fan[good]).all() and np.isnan(fan[~good]).all()
          and all(q["status"] == 4 and all(np.isnan(q[n]).all() for n in q.dtype.names[:-2]) for q in (lost, part))
          and all(np.isnan(v).all() for v in model.aim(0, 0, [[30, 0]])))
    changed.lens.struct_size = 1
    check("7 a wrong struct size and an unknown spot are refused",
          all(raises(RuntimeError, call) for call in (lambda: changed.spots(0, 0), lambda: changed.aim(0, 0, [[0, 0]]), lambda: changed.trace(0, 0, [[0, 0]])))
          and all(raises(ValueError, lambda: type(model)(n, model.library)) for n in (0, 1, 3, 9) if n not in SPOTS))
    xy = np.array([[0, 0], [1.2, 0], [0, -1.2]])
    t, weight = model.aim(5, 0.3, xy)
    state, k = model.trace(5, 0.3, t)
    columns = np.asfortranarray(t)                          # the same pairs in the other memory order
    check("7 pairs in column order give the same rays", np.array_equal(model.trace(5, 0.3, columns)[0], state)
          and np.array_equal(model.aim(5, 0.3, np.asfortranarray(xy))[0], t))
    check("7 aim and trace refuse more than one pose", all(raises(TypeError, lambda: f([0.5, 0.5], [0.3, 0.3], v)) for f, v in ((model.aim, xy), (model.trace, t))))
    check("7 aimed rays cross the stop at the given points", np.abs(state[:, 10, :2] - xy).max() < 1e-10 and not k.any() and (weight > 0).all())
    print(f"  Time per pose: C++ {seconds / 2000 * 1e3:.2f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", help="default: P2_FINITE_LIBRARY or the tracked library in native/bin")
    ap.add_argument("--codev-only", action="store_true")
    ap.add_argument("--write-lens", action="store_true")
    args = ap.parse_args()
    if args.write_lens:
        LENS_FILE.write_bytes(lens_text().encode("ascii"))
        print(f"Written: {LENS_FILE}. Build the library again.")
        return 0
    listed = [line.split(maxsplit=1) for line in (REFERENCE / "SHA256SUMS").read_text().splitlines()]
    wrong = [name for value, name in listed if sha(REFERENCE / name) != value]
    check("1 the reference files have the recorded hashes", bool(listed) and not wrong, ", ".join(wrong) or f"{len(listed)} files")
    if not args.codev_only:
        check("2 canon_lens.inc is the text made from the model file",
              same_text(LENS_FILE.read_bytes().replace(b"\r\n", b"\n").decode("ascii"), lens_text()))
    from p2_finite_native import library_path
    native = ROOT / "native"
    files = [native / "CMakeLists.txt", *sorted(f for d in ("include", "src") for f in (native / d).iterdir() if f.suffix in (".h", ".hpp", ".cpp", ".inc"))]
    source = hashlib.sha256(b"".join(f.read_bytes() for f in files).replace(b"\r", b"")).hexdigest().encode()
    for path in {library_path(args.library), *(native / "bin").glob("*/*")}:
        check(f"1 built from the present source: {path.parent.name}/{path.name}", source in path.read_bytes())
    for spot in SPOTS:
        try:
            check_spot(spot, args)
        except (RuntimeError, ValueError) as error:
            check(f"P{spot}: the checks ran to the end", False, str(error))
    if not args.codev_only:
        check_rig(args)
    print(f"{'FAIL: ' + '; '.join(failed) if failed else 'PASS'}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
