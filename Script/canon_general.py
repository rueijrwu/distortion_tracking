"""CODE V check of the general model file (one origin, S1). It starts its own CODE V. Output: runs/canon_general.
reference/general.json and general_rays.csv in codev_finite_pupil are the copy of the official run.

Check 1: the 19 stored poses of the old file, chief ray and 96 stop rays, P1 and P2.
Check 2: new poses that use the new freedoms. Limit: 1 nm at the cornea, stop and sensor surfaces.
"""
import csv
import gzip
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import canon_p2 as c
from canon_seq import DEC, Model

ROOT = Path(__file__).resolve().parents[1]
FILE, REF = ROOT / "codev_finite_pupil" / "p2_canon_model.seq", ROOT / "codev_finite_pupil" / "reference"
LIMIT_NM = 1.0
ORDER = (28, 201, 203, 210, 212, 25, 30, 1, 6, 37, 42, 202, 204, 205, 206, 207, 208, 209, 211)
OLD = {4: "CorneaF", 5: "CorneaB", 6: "CorneaF_R", 16: "CAM_SS"}                    # surface of the stored rays: label


def eye(*v):
    return {f"{n} S2": x for n, x in zip(DEC, v)}


NEW = {  # CODE V commands of each new pose
    "G1 all eye movements": eye(0.8, 0.6, -1.2, 8, 10, 15),
    "G2 other signs": eye(-1.2, -0.7, 1.5, -9, -12, -20),
    "G3 other LEDs, camera and eye": {**eye(0.5, -0.4, -0.6, 4, -5, -10), "XOB F2": 0.2, "YOB F2": -9.2, "THI S0 Z1": 39.5,
        "XOB F1": 0.1, "YOB F1": 11.9, "THI S0 Z2": 38.0, "XDE S7": -69.5, "YDE S7": 0.4, "THI S6": -63.9, "ADE S7": -0.55,
        "BDE S7": -53.2, "XDE S3": -0.4, "YDE S3": 0.2, "THI S2": -13.6, "RDY S3": 7.7, "K S3": -0.35, "RDY S4 Z2": 4.5,
        "K S4 Z2": -0.1, "THI S3 Z2": 0.5},
    "G4 rear offset and tilt": {**eye(-0.5, 0.5, 0.8, -6, 8, 12), "RDY S4 Z2": 6.5, "K S4 Z2": -0.3, "XDE S4 Z2": 0.12,
        "YDE S4 Z2": -0.08, "ADE S4 Z2": 1.5, "BDE S4 Z2": -2.0}}


def stop_points():
    r = c.R_STOP * np.sqrt((1 + np.polynomial.legendre.leggauss(6)[0]) / 2)
    a = (np.arange(16) + 0.5) * np.pi / 8
    return np.vstack([[0, 0], np.stack([np.outer(r, np.cos(a)).ravel(), np.outer(r, np.sin(a)).ravel()], 1)])


def macro(spot, commands, launch, out, n, surfaces):
    z, f = spot, 3 - spot
    q = "Q\"" + " ".join(["'3e.22e'"] * 16) + '"'
    lines = ["LCL NUM ^i ^id ^tx ^ty ^ox ^oy ^d ^rs", "OUT N", *commands, f"^ox == (XOB F{f} Z{z})", f"^oy == (YOB F{f} Z{z})",
             f"^d == (THI S0 Z{z})", f'OPE OLD U^2 "{launch}"', f'OPE NEW U^1 "{out}"',
             f"WRI U^1 {q} -1 " + " ".join(f"({v} S2)" for v in DEC) + " ^ox ^oy ^d" + " 0" * 6,
             f"FOR ^i 1 {n} 1", "REA U^2 ^id ^tx ^ty", f"^rs == RAYSIN({z},1,^ox+^d*^tx,^oy+^d*^ty,^tx,^ty)",
             "IF ^rs = 0", f"WRI U^1 {q} ^id ^rs (RER) (BLS) ^tx ^ty " + " ".join(f"(X S{s}) (Y S{s})" for s in surfaces),
             "ELSE", f"WRI U^1 {q} ^id ^rs (RER) (BLS) ^tx ^ty" + " 999" * 10, "END IF",
             "END FOR", f"WRI U^1 {q} -2 {n}" + " 0" * 14, "CLO U^2", "CLO U^1", "OUT Y", "RTN", ""]
    return "\n".join(lines)


def stored(spot):
    poses = {int(r["pose"]): r for r in csv.DictReader(open(REF / f"p{spot}_poses.csv", newline=""))}
    rays = {}
    with gzip.open(REF / f"p{spot}_rays.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["set_id"] in ("C", "Q"):
                rays.setdefault(int(r["pose"]), []).append(r)
    return poses, rays


def main():
    data = FILE.read_bytes()
    text, stamp = data.decode("latin-1").replace("\r\n", "\n"), datetime.now().strftime("%m%d_%H%M%S")
    out = ROOT / "runs" / "canon_general" / stamp
    out.mkdir(parents=True)
    c.MODEL, c.MODEL_SHA256 = FILE, c.sha(data)              # the session of canon_p2 protects this file now
    zero = {s: Model(text, s) for s in (1, 2)}
    surfaces = [zero[1].label[n] for n in OLD.values()] + [zero[1].sensor]
    jobs = []
    ref = {s: stored(s) for s in (1, 2)}
    for p in ORDER:
        for s in (1, 2):
            row, rays = ref[s][0][p], ref[s][1][p]
            t = np.array([[float(r["tx"]), float(r["ty"])] for r in rays])
            want = np.array([[float(r[f"{a}{k}"]) for k in (*OLD, 22) for a in "xy"] for r in rays])
            assert all(r["class"] == "PASS" for r in rays)
            jobs.append((f"pose {p}", s, eye(*(float(row[k]) for k in ("xde", "yde", "zde")), 0, float(row["bde"]), 0), t, want))
    xy = stop_points()
    for name, change in NEW.items():
        for s in (1, 2):
            t = np.array([[float(r["tx"]), float(r["ty"])] for r in ref[s][1][28] if r["set_id"] == "C"])
            for k in range(1, 41):                          # follow the chief ray from the zero pose to the new pose
                m = Model(text, s)
                if "XDE S4 Z2" in change: m.surf[4].kind = "DAR"
                start = {**{f"{n} S{i}": m.surf[i].dec[n] for i in (2, 3, 4, 7) for n in DEC}, f"THI S0 Z{s}": m.surf[0].THI, f"THI S3 Z{s}": m.surf[3].THI, "THI S2": m.surf[2].THI, "THI S6": m.surf[6].THI,
                         f"XOB F{3 - s}": m.led[0], f"YOB F{3 - s}": m.led[1], "RDY S3": 1 / m.surf[3].c, "K S3": m.surf[3].K}
                if s == 2: start.update({"RDY S4 Z2": 1 / m.surf[4].c, "K S4 Z2": m.surf[4].K})
                for n, v in change.items():
                    a = start.get(n, start.get(n.removesuffix(" Z2"), v))
                    m.set(n, a + (v - a) * k / 40)
                t = m.aim(xy[:1], t)
            launch = m.aim(xy, t)
            jobs.append((name, s, change, launch, m.trace(launch)[:, surfaces, :2].reshape(len(xy), -1)))
    table, results, ctx = [], [], SimpleNamespace(out=out, model_bytes=data, m=None)
    with c.Session(ctx) as cv:
        def run(tag, body, result):
            path = out / "macro" / f"{tag}.seq"
            path.write_text(body, encoding="ascii")
            cv.command(f'RUN "{path}";GO')
            return np.array([[float(v) for v in line.split()] for line in result.read_text().splitlines() if line.strip()])
        for i, (name, s, change, t, want) in enumerate(jobs):
            if name in NEW:                                 # start from the file again
                cv.command(f'RUN "{out / "model.seq"}";GO')
                if "XDE S4 Z2" in change:                   # the rear surface gets its own offset and tilt in this session only
                    for k in ("DAR S4", *(f"ZOO {n} S4 0 0" for n in ("XDE", "YDE", "ADE", "BDE"))):
                        cv.command(k)
            launch, result = out / "rays" / f"j{i:03d}.txt", out / "raw" / f"j{i:03d}.txt"
            launch.write_text(c.launch_text(range(len(t)), t), encoding="ascii")
            rows = run(f"j{i:03d}", macro(s, [f"{k} {c.g17(v)}" for k, v in change.items()], launch, result, len(t), surfaces), result)
            head, raw = rows[0], rows[1:-1]
            assert len(raw) == len(t) and rows[-1, 0] == -2 and np.abs(raw[:, 4:6] - t).max() < 1e-14
            assert np.abs(head[1:7] - [change[f"{n} S2"] for n in DEC]).max() < 1e-12, "the eye pose in CODE V is wrong"
            lost = int((raw[:, 1] != 0).sum() + (raw[:, 3] != 0).sum())
            nm = np.abs(raw[:, 6:] - want).max(0).reshape(-1, 2).max(1) * 1e6
            ok = lost == 0 and nm.max() <= LIMIT_NM
            if name in NEW:
                table += [[name[:2], s, *(c.g17(v) for v in (*a, *b[6:]))] for a, b in zip(t, raw)]
            results.append(dict(case=name, spot=s, rays=len(t), lost=lost, max_nm=nm.max(), chief_mm=raw[0, 14:16].tolist(), result="PASS" if ok else "FAIL"))
            print(f"{results[-1]['result']}  P{s} {name}: {len(t)} rays, lost {lost}, largest {nm.max():.1e} nm (S3, S4, S5, stop, sensor: {' '.join(f'{v:.0e}' for v in nm)})", flush=True)
        cv.command(f'RUN "{out / "model.seq"}";GO')
        vig = out / "raw" / "vig.txt"
        other = Model(text, 1)                              # SET VIG needs a start point for the unused field F1 of zoom 1
        guess = np.array([[float(r["tx"]), float(r["ty"])] for r in ref[1][1][28] if r["set_id"] == "C"])
        for k in range(1, 41):
            other.led = zero[1].led + (zero[2].led - zero[1].led) * k / 40
            guess = other.aim(xy[:1], guess)
        cross = other.led + other.surf[0].THI * guess[0]
        names = [f"({v} F{3 - s} Z{s})" for s in (1, 2) for v in ("VUX", "VLX", "VUY", "VLY")]
        fmt = "Q\"" + " ".join(["'3e.22e'"] * 8) + '"'
        rows = run("vig", "\n".join([f'OPE NEW U^1 "{vig}"', f"WRI U^1 {fmt} " + " ".join(names), f"CRA W1 Z1 F1 0 0 {c.g17(cross[0])} {c.g17(cross[1])}", "SET VIG", "DEL CRA W1 Z1 F1", f"WRI U^1 {fmt} " + " ".join(names), "CLO U^1", "RTN", ""]), vig)
        print("Vignetting factors, file:   ", rows[0].round(5), "\nVignetting factors, SET VIG:", rows[1].round(5), "\nLargest change", np.abs(rows[1] - rows[0]).max())
        version = cv.version
    with open(out / "general_rays.csv", "w", newline="") as f:  # the CODE V rays of the new poses
        csv.writer(f, lineterminator="\n").writerows([["case", "spot", "tx", "ty", *(f"{a}{k}" for k in surfaces for a in "xy")], *table])
    good = all(r["result"] == "PASS" for r in results)
    (out / "result.json").write_text(json.dumps(dict(model_sha256=c.sha(data), codev=version, limit_nm=LIMIT_NM, result="PASS" if good else "FAIL", cases=results), indent=1))
    print("PASS" if good else "FAIL", out)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
