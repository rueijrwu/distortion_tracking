"""CODE V check of p2_canon_model.seq: all four zooms (P1 and P2 from LED1 and LED2). It starts its own CODE V.

1 The 19 stored poses, the chief ray and 96 stop rays for each zoom. 2 The cases of canon_seq.py: all eye movements, other LEDs, camera
and eye, rear offset and tilt, and poses at the cornea edge. The launch comes from the C++ model, the expected crossings come from
canon_seq.py and, for Z1 and Z4, from the stored CODE V rays. Limit: 1 nm at the cornea, stop and sensor. Output: runs/canon_general.
reference/general.json and general_rays.csv.gz in codev_finite_pupil are the copy of the official run.
"""
import csv
import gzip
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import canon_p2 as c
from canon_rig import Rig
from canon_seq import CASES, EYE, Model, chief_start

ROOT = Path(__file__).resolve().parents[1]
FILE, REF = ROOT / "codev_finite_pupil" / "p2_canon_model.seq", ROOT / "codev_finite_pupil" / "reference"
LIMIT_NM = 1.0
ORDER = (28, 201, 203, 210, 212, 25, 30, 1, 6, 37, 42, 202, 204, 205, 206, 207, 208, 209, 211)
ZOOMS = ((1, 1), (1, 2), (2, 1), (2, 2))               # spot, LED of Z1 to Z4


def stop_points():
    r = c.R_STOP * np.sqrt((1 + np.polynomial.legendre.leggauss(6)[0]) / 2)
    a = (np.arange(16) + 0.5) * np.pi / 8
    return np.vstack([[0, 0], np.stack([np.outer(r, np.cos(a)).ravel(), np.outer(r, np.sin(a)).ravel()], 1)])


def macro(zoom, commands, launch, out, n, surfaces):
    q = "Q\"" + " ".join(["'3e.22e'"] * 16) + '"'
    eye = [name.split() for name in EYE]
    lines = ["LCL NUM ^i ^id ^tx ^ty ^rs", "OUT N", *commands, f'OPE OLD U^2 "{launch}"', f'OPE NEW U^1 "{out}"',
             f"WRI U^1 {q} -1 " + " ".join(f"({v} {k})" for v, k in eye) + " " + f"(XOD S1 Z{zoom}) (YOD S1 Z{zoom}) (THI S1 Z{zoom})" + " 0" * 6,
             f"FOR ^i 1 {n} 1", "REA U^2 ^id ^tx ^ty", f"^rs == RAYSIN({zoom},1,0,0,^tx,^ty)",
             "IF ^rs = 0", f"WRI U^1 {q} ^id ^rs (RER) (BLS) ^tx ^ty " + " ".join(f"(X S{s}) (Y S{s})" for s in surfaces),
             "ELSE", f"WRI U^1 {q} ^id ^rs (RER) (BLS) ^tx ^ty" + " 999" * 10, "END IF",
             "END FOR", f"WRI U^1 {q} -2 {n}" + " 0" * 14, "CLO U^2", "CLO U^1", "OUT Y", "RTN", ""]
    return "\n".join(lines)


def sensor(cv, zoom):
    return np.array([float(cv.cv.EvaluateExpression(f"({a} S20 Z{zoom} W1 F1 R1)")) for a in "XY"])


def stored(spot):
    poses = {int(r["pose"]): r for r in csv.DictReader(open(REF / f"p{spot}_poses.csv", newline=""))}
    rays = {}
    with gzip.open(REF / f"p{spot}_rays.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["set_id"] in ("C", "Q"):
                rays.setdefault(int(r["pose"]), []).append([float(r[k]) for k in ("tx", "ty", *(f"{a}{k}" for k in (4, 5, 6, 16, 22) for a in "xy"))])
    return poses, {p: np.array(v) for p, v in rays.items()}


def main():
    data = FILE.read_bytes()
    text, stamp = data.decode("latin-1"), datetime.now().strftime("%m%d_%H%M%S")
    out = ROOT / "runs" / "canon_general" / stamp
    out.mkdir(parents=True)
    c.MODEL, c.MODEL_SHA256 = FILE, c.sha(data)              # the session of canon_p2 protects this file now
    ref, base, jobs = {s: stored(s) for s in (1, 2)}, Rig(), []
    for name in (*ORDER, *CASES):
        for spot, led in ZOOMS:
            if name in CASES:
                pose, change = CASES[name]
            else:
                row, change = ref[1][0][name], {}
                pose = (*(float(row[k]) for k in ("xde", "yde", "zde")), 0.0, float(row["bde"]), 0.0)
            rig = Rig(change)
            m = rig.model(spot, led=led)
            m.stage_axis, m.lens.clear_radius_mm[4], m.lens.clear_radius_mm[5] = (1.0, 0.0, 0.0), np.inf, np.inf
            x, y, z, v, a, t = pose
            old = name not in CASES and spot == led
            launch = ref[spot][1][name][:, :2] if old else m.aim(a, x, stop_points(), Y=y, Z=z, V=v, T=t)[0]
            f = Model(text, spot, led)
            first, want = f.values(base.p, (0,) * 6), f.values(rig.p, pose)
            f.put(want)
            surfaces = [f.front, f.rear, f.out, f.stop, f.sensor]
            at = f.trace(launch, edges=False)[:, surfaces, :2]
            blocked = (np.hypot(*at[:, 0].T) > f.surf[f.front].cir) | (np.hypot(*at[:, 1].T) > f.surf[f.rear].cir)
            at = at.reshape(len(launch), -1)
            if old:
                assert np.abs(at - ref[spot][1][name][:, 2:]).max() * 1e6 < 1e-3, "the file does not give the stored rays"
                at = ref[spot][1][name][:, 2:]
            commands = [f"{k} {c.g17(v)}" for k, v in want.items() if k in EYE or v != first[k]]
            jobs.append((str(name), f, pose, commands, launch, at, blocked, surfaces))
    table, results, own, ctx = [], [], [], SimpleNamespace(out=out, model_bytes=data, m=None)
    with c.Session(ctx) as cv:
        cv.command(f'RUN "{out / "model.seq"}";GO')
        for z in range(1, 5):                               # the chief rays that CODE V finds with the CRA lines of the file
            cv.command(f"RSI S20 Z{z} W1 F1 0 0")
            own.append(sensor(cv, z))
        for i, (name, f, pose, commands, t, want, blocked, surfaces) in enumerate(jobs):
            if name in CASES:                               # start from the file again
                cv.command(f'RUN "{out / "model.seq"}";GO')
                if name == "G4" and f.spot == 2:            # the rear surface gets its own offset and tilt in this session only
                    for k in (f"DAR S{f.rear}", *(f"ZOO {n} S{f.rear} 0 0 0 0" for n in ("XDE", "YDE", "ADE", "BDE"))):
                        cv.command(k)
            launch, result = out / "rays" / f"j{i:03d}.txt", out / "raw" / f"j{i:03d}.txt"
            s = f.source(t)                                 # CODE V takes the tangents along the axes of the source
            launch.write_text(c.launch_text(range(len(t)), s), encoding="ascii")
            path = out / "macro" / f"j{i:03d}.seq"
            path.write_text(macro(f.zoom, commands, launch, result, len(t), surfaces), encoding="ascii")
            cv.command(f'RUN "{path}";GO')
            rows = np.array([[float(v) for v in line.split()] for line in result.read_text().splitlines() if line.strip()])
            head, raw = rows[0], rows[1:-1]
            assert len(raw) == len(t) and rows[-1, 0] == -2 and np.abs(raw[:, 4:6] - s).max() < 1e-14
            assert np.abs(head[1:7] - pose).max() < 1e-12, "the eye pose in CODE V is wrong"
            led = [f.surf[1].dec["XOD"], f.surf[1].dec["YOD"], f.surf[1].THI]
            assert np.abs(head[7:10] - led).max() < 1e-12, "the source place in CODE V is wrong"
            own_nm = None
            if not blocked.any() and name not in ("G3", "G4"):   # CODE V searches the chief ray from the CRA line of this pose
                cv.command(chief_start(text, f.spot, f.led, t[0]))
                cv.command(f"RSI S20 Z{f.zoom} W1 F1 0 0")
                own_nm = np.abs(sensor(cv, f.zoom) - raw[0, 14:16]).max() * 1e6
                if name == "28":
                    own_nm = max(own_nm, np.abs(own[f.zoom - 1] - raw[0, 14:16]).max() * 1e6)
            lost, edge = int((raw[:, 1] != 0).sum()), int(((raw[:, 3] != 0) != blocked).sum())
            nm = np.abs(raw[:, 6:] - want).max(0).reshape(-1, 2).max(1) * 1e6
            ok = lost == edge == 0 and nm.max() <= LIMIT_NM and (own_nm is None or own_nm <= LIMIT_NM)
            if name in CASES or f.spot != f.led:
                table += [[name, f.zoom, *(c.g17(v) for v in a), int(b[3] != 0), *(c.g17(v) for v in b[6:])] for a, b in zip(t, raw)]
            results.append(dict(case=name, zoom=f.zoom, rays=len(t), lost=lost, blocked=int(blocked.sum()), edge_differences=edge, max_nm=nm.max(), own_chief_nm=own_nm,
                                chief_mm=raw[0, 14:16].tolist(), result="PASS" if ok else "FAIL"))
            print(f"{results[-1]['result']}  Z{f.zoom} {name}: {len(t)} rays, lost {lost}, blocked {blocked.sum()} (differences {edge}), largest {nm.max():.1e} nm, own chief ray {own_nm}", flush=True)
        version = cv.version
    with open(out / "general_rays.csv.gz", "wb") as raw_file, gzip.GzipFile(fileobj=raw_file, mode="wb", mtime=0, filename="") as g:
        rows = [["case", "zoom", "tx", "ty", "blocked", *(f"{a}{k}" for k in surfaces for a in "xy")], *table]
        g.write("".join(",".join(map(str, r)) + "\n" for r in rows).encode("ascii"))
    good = all(r["result"] == "PASS" for r in results)
    (out / "result.json").write_text(json.dumps(dict(model_sha256=c.sha(data), codev=version, limit_nm=LIMIT_NM, result="PASS" if good else "FAIL", cases=results), indent=1))
    print("PASS" if good else "FAIL", len(results), "jobs, largest", max(r["max_nm"] for r in results), "nm", out)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
