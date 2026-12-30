#!/usr/bin/env python3
"""Gates G1 to G7 (plan 7): CODE V output against the expected values. numpy only; runs on both machines, next to input/ and expected/.
  fp_compare_codev.py --part C [--out DIR]     fp_compare_codev.py --part A [--out DIR]
-> OUT/GATES.json (part A: GATES_A.json)"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "expected").exists() else HERE
RIG = json.loads((ROOT / "input/rig.json").read_text())
FIELDS = ["pose", "Df", "error", "p_x", "p_y", "bench_x", "bench_y", "front1_x", "front1_y", "front1_z", "rear_x", "rear_y", "rear_z",
          "front2_x", "front2_y", "front2_z", "cam2_x", "cam2_y", "foc_x", "foc_y", "si_x", "si_y"]
Q = {k: i for i, k in enumerate(FIELDS)}
NM, D, S = 1e-6, RIG["Df"]["apex"], RIG["spots"]["x_P1"]["S"]
POSES = {int(r["pose"]): r for r in csv.DictReader(open(ROOT / "input/poses.csv"))}
CASES = json.loads((ROOT / "expected/focus_cases.json").read_text())
cols = lambda *k: [i for n in k for i in (Q[f"{n}_x"], Q[f"{n}_y"], *([Q[f"{n}_z"]] if f"{n}_z" in Q else []))]


def camera(cam):
    a, b, c = -np.radians([cam[k] for k in ("ade", "bde", "cde")])
    X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return X @ Y @ np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])


def light(t, p):
    """pupil area x cos^3 x |det dt/dp| from a cubic polynomial t(p) (plan 2.7), relative to the mean"""
    x, y = (p / abs(p).max()).T; P = [(i, j) for i in range(4) for j in range(4 - i)]; c = np.linalg.lstsq(np.stack([x ** i * y ** j for i, j in P], -1), t, rcond=None)[0]
    gx, gy = np.stack([i * x ** max(i - 1, 0) * y ** j for i, j in P], -1) @ c, np.stack([j * x ** i * y ** max(j - 1, 0) for i, j in P], -1) @ c
    w = abs(gx[:, 0] * gy[:, 1] - gx[:, 1] * gy[:, 0]) * (1 + (t ** 2).sum(1)) ** -1.5
    return w / w.mean()


def path(T, spot):
    """optical path LED to pupil point, from the hit points of the table (plan 4.2)"""
    cam, e = RIG["spots"][spot], RIG["eye"]; M, out = camera(cam), []
    c = np.array([RIG["e_lat"], 0, RIG["pivot"]])
    for r in T:
        q = POSES[int(r[0])]; b = np.radians(float(q["A_deg"])); B = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        eye = lambda v: c + B @ (v - (np.array(RIG["t0"]) + float(q["X_mm"]) * np.array(RIG["uX"])) - c)
        a, z = eye(np.array(cam["led"])), eye(np.array(cam["stop"]) + M[:, :2] @ r[[Q["cam2_x"], Q["cam2_y"]]]); f, g, h = (r[cols(k)] for k in ("front1", "rear", "front2")); g = g + [0, 0, e["thickness"]]; d = lambda u, v: np.linalg.norm(u - v)
        out.append(d(a, f) + d(f, z) if spot.endswith("P1") else d(a, f) + e["index"] * (d(f, g) + d(g, h)) + d(h, z))
    return np.array(out)


def spread(xy, w):
    """widths, correlation, skewness, radii with 50 and 90 % of the light"""
    w = w / w.sum(); m = w @ xy; d = xy - m; s = np.sqrt(w @ d ** 2); r = np.hypot(*d.T); o = np.argsort(r); c = np.cumsum(w[o])
    return m, s, np.r_[w @ (d[:, 0] * d[:, 1]) / s.prod(), w @ d ** 3 / s ** 3], np.interp([.5, .9], c, r[o])


def read(out, name):
    f = out / f"{name}.txt"
    return np.loadtxt(f, ndmin=2) if f.exists() else None


def part_c(out):
    G, tab = {}, {}
    def gate(k, value, limit, **info): G[k] = dict(value=float(value), limit=limit, passed=bool(value <= limit), **info)
    top = lambda d: float(np.max(d)) if np.size(d) and np.isfinite(d).all() else float("inf")
    for n in ("C1_mirror", "C2_rays_P1", "C3_rays_P2", "C4_spots_P1", "C5_spots_P2"):
        c, e = read(out, n), np.loadtxt(ROOT / "expected" / f"{n}.csv", delimiter=",", skiprows=1)
        if c is None: G[f"{n} file"] = dict(passed=False, note="missing"); continue
        if len(c) < len(e):                                                       # stopped early: only the finished poses
            done = [k for k in np.unique(c[:, 0]) if (c[:, 0] == k).sum() == (e[:, 0] == k).sum()]; G[f"{n} complete"] = dict(passed=False, note=f"{len(done)} finished poses used")
            c, e = c[np.isin(c[:, 0], done)], e[np.isin(e[:, 0], done)]
        if c.shape != e.shape or top(abs(c[:, [0, 1, 3, 4]] - e[:, [0, 1, 3, 4]])) > 1e-9: G[f"{n} order"] = dict(passed=False, note="poses or pupil points differ"); continue
        tab[n] = c, e
    depth = all((c[:, Q["front1_z"]] != 999).any() for n, (c, e) in tab.items() if n[1] in "2345")
    no_z = [] if depth else [Q[k] for k in ("front1_z", "rear_z", "front2_z")]
    if "C1_mirror" in tab:
        c, e = tab["C1_mirror"]; a, b = c[:, 0] <= 4, c[:, 0] > 4; f, si = cols("cam2", "foc"), cols("si")
        gate("G2 camera frame, mm", top(abs(c[a][:, f] - e[a][:, f])), NM); gate("G4a point in focus, mm", top(abs(c[b][:, si] - e[b][:, si])), NM)
    for n, spot in (("C2_rays_P1", "x_P1"), ("C3_rays_P2", "x_P2"), ("C4_spots_P1", "x_P1"), ("C5_spots_P2", "x_P2")):
        if n not in tab: continue
        c, e = tab[n]; kind = np.array([POSES[int(k)]["set"] for k in c[:, 0]]); centre = np.hypot(c[:, 3], c[:, 4]) < 1e-9; near = kind != "far"
        use = [i for i in cols("bench", "front1", "cam2", "foc", *(("rear", "front2") if spot.endswith("P2") else ())) if i not in no_z]; si = cols("si"); s = spot[2:]
        gate(f"{n} failed rays", (c[near][:, 2] != 0).sum(), 0)
        atD = abs(c[:, 1] - D) < 1e-6
        gate(f"G3 chief rays {n}, mm", top(abs(c - e)[near & centre & atD][:, use + si]), NM)
        if n[1] in "23":
            g = kind == "grid"; gate(f"G4b pupil rays {s}, mm", top(abs(c - e)[g][:, use]), NM); gate(f"G4b sensor through the CODE V lens {s}, mm", top(abs(c - e)[g][:, si]), NM)
            g = kind == "focus"; gate(f"G5 three focus planes {s}, mm", max(top(abs(c - e)[g][:, cols("foc")]), top(abs((c - e)[g][:, cols("foc")] * S / c[g][:, 1:2]))), NM)
            bad = 0; both = near & (c[:, 2] == 0)
            for i, k in enumerate(("front1", "rear", "front2") if spot.endswith("P2") else ("front1",)):
                r, q = (np.hypot(*v[both][:, cols(k)[:2]].T) for v in (c, e))
                for lim in (4.10, 4.50, float(np.median(q))): bad += int((((r > lim) != (q > lim)) & (abs(q - lim) > NM)).sum())
            gate(f"G6 blocked rays with another status {s}", bad, 0); f = kind == "far"; gate(f"G6 failed at A -40 and +40, another status {s}", ((c[f][:, 2] == 0) & (e[f][:, 2] != 0)).sum(), 0, note=f"{int(((c[f][:, 2] != 0) & (e[f][:, 2] == 0)).sum())} rays found only by Python (no failure)")
        else:
            w = dict(ray=0., weight=0., path=0., width=0., shape=0., radius=0., curve=0., centre=0.); led = np.array(RIG["spots"][spot]["led"])
            for k in np.unique(c[:, 0]):
                P = [v[v[:, 0] == k] for v in (c, e)]; lw = [light((v[:, cols("bench")] - led[:2]) / -led[2], v[:, 3:5]) for v in P]; w["weight"] = max(w["weight"], top(abs(lw[0] / lw[1] - 1)))
                if depth: L = [path(v, spot) for v in P]; o = np.argmin(np.hypot(*P[0][:, 3:5].T)); w["path"] = max(w["path"], top(abs((L[0] - L[0][o]) - (L[1] - L[1][o]))))
                for df in CASES.values():
                    xy = [S * ((v[:, cols("foc")] - v[:, cols("cam2")]) / D + v[:, cols("cam2")] / df) for v in P]; a, b = (spread(u, v) for u, v in zip(xy, lw))
                    w["ray"] = max(w["ray"], top(abs(xy[0] - xy[1]))); w["centre"] = max(w["centre"], top(abs(a[0] - b[0])), top(abs(xy[0].mean(0) - xy[1].mean(0)))); w["width"] = max(w["width"], top(abs(a[1] / b[1] - 1)))
                    w["shape"] = max(w["shape"], top(abs(a[2] - b[2]))); w["radius"] = max(w["radius"], top(abs(a[3] / b[3] - 1)))
                    for ax in (0, 1):
                        g = np.linspace(*np.percentile(xy[1][:, ax], (0, 100)), 200) + 1e-9; cum = [np.array([v[u[:, ax] <= t].sum() for t in g]) / v.sum() for u, v in zip(xy, lw)]; w["curve"] = max(w["curve"], top(abs(cum[0] - cum[1])))
            for k, lim in dict(ray=NM, weight=1e-3, path=NM, width=1e-3, shape=1e-3, radius=1e-3, curve=1e-3, centre=NM).items():
                if k == "path" and not depth: G[f"G7 path {s}"] = dict(passed=False, note="no depth from CODE V: calculate it on LINUX"); continue
                gate(f"G7 {k} {s}", w[k], lim)
    if not depth: G["depth"] = dict(passed=True, note="no z from CODE V; z not compared")
    return G


def part_a(out):
    G = {}; a, z, t, r = (read(out, n) for n in ("A1_old_lens", "A3_speed", "A2_toy", "A2_roll"))
    if a is not None: G["G1 old lens (size and sign only; LINUX compares with the stored rays)"] = dict(passed=bool(len(a) == 6 and (a[:, 3] == 0).all() and abs(abs(a[:2, 5]) - .11023).max() < 1e-5 and a[0, 5] * a[1, 5] < 0), sensor_y=a[:2, 5].tolist())
    if z is not None:
        v, R, K = z[0], 7.77, -.15; rr = v[1] ** 2 + v[2] ** 2; want = rr / R / (1 + np.sqrt(1 - (1 + K) * rr / R ** 2))
        if v[3] == 999: G["G1 depth of a hit"] = dict(passed=bool(v[0] == 0), note="not available: CODE V gave no z")
        else: G["G1 depth of a hit, mm"] = dict(value=float(abs(v[3] - want)), limit=NM, passed=bool(v[0] == 0 and abs(v[3] - want) <= NM))
    if t is not None:
        ok = len(t) == 10 and (t[:, 3] == 0).all(); G["G1 toy pupil, mm"] = dict(value=float(abs(t[:, 4:6] - t[:, 1:3]).max()), limit=NM, passed=bool(ok and abs(t[:, 4:6] - t[:, 1:3]).max() <= NM))
        G["G1 toy lens module, mm"] = dict(value=float(abs(t[:, 10:12]).max()), limit=NM, passed=bool(ok and abs(t[:, 10:12]).max() <= NM)); q = -90 / 112.5 * t[:, 6:8] - (t[:, 8:10] - t[:, 10:12]); G["G1 toy focus-plane point (use if the module fails), mm"] = dict(value=float(abs(q).max()), limit=NM, passed=bool(ok and abs(q).max() <= NM))
    if r is not None:
        d = float(abs(r[0, 1:] - r[1, 1:]).max()) if len(r) == 2 else float("inf"); G["G1 same ray from another start point, mm"] = dict(value=d, limit=NM, passed=bool(len(r) == 2 and (r[:, 0] == 0).all() and d <= NM))
        G["roll sign"] = dict(passed=bool(r[0, 0] == 0), use="lens_plus" if r[0, 1] > 0 else "lens_minus", sensor_x=float(r[0, 1]))
    return G


def main():
    a = sys.argv; part = a[a.index("--part") + 1]; out = Path(a[a.index("--out") + 1]) if "--out" in a else ROOT / "out"
    G = dict(A=part_a, C=part_c)[part](out)
    for k, v in G.items(): print("PASS" if v["passed"] else "FAIL", k, *(f"{v[n]:.3g}" if isinstance(v[n], float) else v[n] for n in ("value",) if n in v), f"(limit {v['limit']:g})" if "limit" in v else "", v.get("note", ""), v.get("use", ""))
    ok = bool(G) and all(v["passed"] for v in G.values()); (out / ("GATES_A.json" if part == "A" else "GATES.json")).write_text(json.dumps(dict(all_passed=ok, gates=G), indent=1)); print("ALL PASS" if ok else "NOT ALL PASSED")


if __name__ == "__main__":
    main()
