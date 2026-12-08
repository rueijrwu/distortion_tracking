"""Solve the F1 chief ray from the finite object point to the physical stop."""

from uuid import uuid4

import numpy as np


def single_ray(z, tx="^tx", ty="^ty"):
    return [f"^xt == ^ox + ^dist*({tx})", f"^yt == ^oy + ^dist*({ty})",
            f"^stat == RAYSIN({z},1,^xt,^yt,{tx},{ty})", "^rer == (RER)",
            "IF ^stat <> 0", "^ok == 0", "END IF", "IF ^rer <> 0", "^ok == 0", "END IF"]


def stop_probe(z, tx, ty, a, b):
    return [*single_ray(z, tx, ty), "IF ^ok = 1", f"^{a} == (x s9)", f"^{b} == (y s9)", "END IF"]


def aperture_check(z):
    return ["^in(1) == ^xt", "^in(2) == ^yt", "^in(3) == ^tx", "^in(4) == ^ty",
            f"^ap == RAYTRA({z},1,1,^in,^result)", "IF ^ap <> 0", "^ok == 0", "ELSE",
            "^err == (^result(1)-^ix)**2 + (^result(2)-^iy)**2",
            "IF ^err > 1e-12", "^ok == 0", "END IF", "END IF"]


def shoot_explicit(table, poses, geometry, good, folder, run_macro, estimate_seed):
    """Validate a matched control, then solve the explicit launch at the target radius."""
    job = folder / f"explicit_chief_{uuid4().hex[:8]}.seq"
    out = job.with_suffix(".txt")
    rows = np.flatnonzero(~good)
    lines = [
        "LCL NUM ^ok ^stat ^rer ^bls ^ap ^phase ^i ^j ^step ^eps ^ox ^oy ^dist ^tx ^ty ^xt ^yt",
        "LCL NUM ^x0 ^y0 ^xp ^yp ^xq ^yq ^j11 ^j12 ^j21 ^j22 ^det ^ux ^uy ^stop2",
        "LCL NUM ^ix ^iy ^sx ^sy ^err ^referr ^refstop ^objerr ^rad ^rx ^ry ^ra ^rb ^ang ^dz",
        "LCL NUM ^in(4) ^result(8)", f'OPE NEW U^1 "{out}"', "OUT N", "^eps == 1e-6"]
    for t in rows:
        keys = [0, 2, 3, 4, 5, 6]
        other = np.flatnonzero(good & np.all(table[:, keys] == table[t, keys], axis=1))
        if not len(other):
            raise ValueError(f"No same-pose control for explicit trace of row {t}")
        eye = int(table[t, 1])
        target_r, depth = geometry[eye]
        source = other[np.argmin(abs(geometry[table[other, 1].astype(int), 0] - target_r))]
        source_r = geometry[int(table[source, 1]), 0]
        z = int(table[t, 5])
        ray = f"R1 F1 Z{z}"
        lines += [f"RDY S4 {source_r:.15g}", "K S4 -0.15", f"THI S2 {depth:.15g}",
                  f"THI S3 {-depth:.15g}"]
        for c, value in zip(("XDE", "YDE", "ADE", "BDE"), poses[t], strict=True):
            lines.append(f'{c} S"RC" {value:.15g}')
        sx, sy = table[source, 16:18]
        ix, iy = table[source, 14:16]
        lines += ["^phase == 1", "^ok == 1", "^step == 0", "^ap == 999", "^err == 999", "^referr == 999",
                  "^refstop == 999", "^objerr == 999", "^bls == 999", "^x0 == 0", "^y0 == 0",
                  "^ix == 0", "^iy == 0", "^sx == 0", "^sy == 0", "^tx == 0", "^ty == 0",
                  "^stat == 999", f"CRA W1 Z{z} F1 0 0 {sx:.17g} {sy:.17g}", f"RSI {ray}",
                  "^rer == (RER)", "IF ^rer = 0", f"^tx == (l {ray} s0)/(n {ray} s0)",
                  f"^ty == (m {ray} s0)/(n {ray} s0)", f"^ox == (x {ray} s0)",
                  f"^oy == (y {ray} s0)", f"^dist == (thi s0 z{z})",
                  "ELSE", "^ok == 0", "END IF", f"DEL CRA W1 Z{z} F1",
                  "IF ^ok = 1", *single_ray(z), "END IF", "IF ^ok = 1",
                  "^bls == (BLS)", "^ix == (x si)", "^iy == (y si)",
                  f"^referr == (^ix-({ix:.17g}))**2 + (^iy-({iy:.17g}))**2",
                  "^refstop == (x s9)**2 + (y s9)**2", "^objerr == (^ox-2)**2 + ^oy**2",
                  "IF ^referr > 1e-12", "^ok == 0", "END IF",
                  "IF ^refstop > 1e-12", "^ok == 0", "END IF",
                  "IF ^objerr > 1e-14", "^ok == 0", "END IF", "IF ^bls <> 0", "^ok == 0", "END IF",
                  *aperture_check(z), "END IF"]
        # S1 is a flat surface tilted about X. Transform its estimated local
        # intercept into an object-space launch and remeasure the physical stop.
        launch_xy = estimate_seed(t, table, poses, geometry, good)
        if launch_xy is None:
            raise ValueError(f"Missing independent S1 seed for row {t}")
        x, y = launch_xy
        lines += ["IF ^ok = 1", "^phase == 2", f"^step == {target_r:.15g}", "RDY S4 ^step",
                  f"^ang == (ade s1 z{z})*0.017453292519943295",
                  f"^dz == ^dist-({y:.17g})*SINF(^ang)",
                  f"^tx == (({x:.17g})-^ox)/^dz", f"^ty == (({y:.17g})*COSF(^ang)-^oy)/^dz",
                  "FOR ^j 1 6 1", "IF ^ok = 1", *stop_probe(z, "^tx", "^ty", "x0", "y0"),
                  "IF ^ok = 1", "^stop2 == ^x0*^x0 + ^y0*^y0", "IF ^stop2 > 1e-18",
                  *stop_probe(z, "(^tx+^eps)", "^ty", "xp", "yp"), "IF ^ok = 1",
                  *stop_probe(z, "^tx", "(^ty+^eps)", "xq", "yq"), "END IF", "IF ^ok = 1",
                  "^j11 == (^xp-^x0)/^eps", "^j21 == (^yp-^y0)/^eps",
                  "^j12 == (^xq-^x0)/^eps", "^j22 == (^yq-^y0)/^eps",
                  "^det == ^j11*^j22-^j12*^j21", "IF ^det*^det < 1e-20", "^ok == 0", "ELSE",
                  "^ux == (^j22*^x0-^j12*^y0)/^det", "^uy == (^j11*^y0-^j21*^x0)/^det",
                  "^tx == ^tx-^ux", "^ty == ^ty-^uy", "END IF", "END IF", "END IF",
                  "END IF", "END IF", "END FOR", "END IF"]
        lines += ["IF ^ok = 1", "^phase == 3", *single_ray(z), "END IF", "IF ^ok = 1",
                  "^x0 == (x s9)", "^y0 == (y s9)", "^ix == (x si)", "^iy == (y si)",
                  "^sx == (x s1)", "^sy == (y s1)", "^bls == (BLS)",
                  "^objerr == ((x s0)-^ox)**2 + ((y s0)-^oy)**2",
                  "IF ^x0*^x0+^y0*^y0 > 1e-12", "^ok == 0", "END IF",
                  "IF ^objerr > 1e-14", "^ok == 0", "END IF", "IF ^bls <> 0", "^ok == 0", "END IF",
                  *aperture_check(z), "END IF", f"^rad == (rdy s4 z{z})",
                  '^rx == (xde s"RC")', '^ry == (yde s"RC")', '^ra == (ade s"RC")', '^rb == (bde s"RC")',
                  'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 25)
                  + f'" {t} ^ok ^rer ^rad ^rx ^ry ^ra ^rb ^ix ^iy ^sx ^sy ^x0 ^y0'
                  + ' ^phase ^stat ^bls ^ap ^err ^referr ^refstop ^objerr ^tx ^ty ^step']
    job.write_text("\n".join(lines + ["CLO U^1", "OUT Y", "RTN", ""]), encoding="ascii")
    run_macro(job)
    report = np.loadtxt(out, ndmin=2)
    if report.shape != (len(rows), 25) or not np.isfinite(report).all():
        raise ValueError(f"Incomplete explicit-ray report in {out}")
    return report[:, :14], {
        "rows": rows.tolist(), "report_file": out.name,
        "diagnostic_columns": ("phase", "RAYSIN", "BLS", "RAYTRA", "aperture_image_diff2_mm2",
                               "control_image_diff2_mm2", "control_stop2_mm2", "field_diff2_mm2",
                               "launch_tx", "launch_ty", "last_radius_mm"),
        "diagnostics": report[:, 14:].tolist(),
    }
