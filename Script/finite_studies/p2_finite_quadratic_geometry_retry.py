"""Re-aim failed radius-sweep rays along short steps from a validated neighbor."""

from pathlib import Path

import numpy as np


def target_poses(table, shifts, angles, eval_poses):
    pose = np.empty((len(table), 4))
    cal = table[:, 0] == 0
    indices = table[:, 2:5].astype(int)
    pose[cal, :2] = shifts[indices[cal, 0]]
    pose[cal, 2:] = angles[indices[cal, 1:]]
    pose[~cal] = eval_poses[indices[~cal, 0]]
    return pose


def usable(table, pose):
    stop = np.linalg.norm(table[:, 18:20], axis=1)
    return ((table[:, 11] == 0) & (table[:, 12] == 1) & (table[:, 13] == 1)
            & np.isfinite(table[:, 14:21]).all(axis=1) & (stop <= 1e-6)
            & (np.abs(table[:, 20] - stop) <= 1e-10)
            & (np.max(np.abs(table[:, 7:11] - pose), axis=1) <= 1e-9))


def choose_seed(target, table, poses, good, attempted, angle_step, shift_step):
    same_channel = (table[:, 1] == table[target, 1]) & (table[:, 5] == table[target, 5])
    possible = np.flatnonzero(good & same_channel)
    if attempted:
        possible = possible[~np.isin(possible, list(attempted))]
    if not len(possible):
        raise ValueError(f"No independent valid seed for row {target}")
    delta = np.abs(poses[possible] - poses[target])
    travel = np.maximum(delta[:, :2].max(axis=1) / shift_step,
                        delta[:, 2:].max(axis=1) / angle_step)
    return int(possible[np.argmin(travel)])


def seed_at_radius(target, table, geometry, good):
    keys = [0, 2, 3, 4, 5, 6]
    match = np.flatnonzero(good & np.all(table[:, keys] == table[target, keys], axis=1)
                           & (table[:, 1] != table[target, 1]))
    if len(match) < 2:
        return None
    dr = geometry[table[match, 1].astype(int), 0] - geometry[int(table[target, 1]), 0]
    powers = np.vander(dr, N=min(4, len(match)), increasing=True)
    return np.linalg.lstsq(powers, table[match, 16:18], rcond=None)[0][0]


def corrected_seed(target, table, poses, geometry, good):
    estimate = seed_at_radius(target, table, geometry, good)
    if estimate is None or table[target, 0] != 0:
        return estimate
    # Measure the local error of extrapolating S1 across radii on both sides
    # of a missing BDE (or ADE) node, then apply that correction to the aim.
    for dim, fixed_angle_col in ((3, 3), (2, 4)):
        keys = [0, 1, 2, 5, 6, fixed_angle_col]
        neighbors = np.flatnonzero(good & np.all(table[:, keys] == table[target, keys], axis=1))
        distances, residuals = [], []
        for n in neighbors[np.argsort(abs(poses[neighbors, dim] - poses[target, dim]))]:
            guess = seed_at_radius(n, table, geometry, good)
            if guess is not None:
                distances.append(poses[n, dim] - poses[target, dim])
                residuals.append(table[n, 16:18] - guess)
                if len(residuals) >= 4 and min(distances) < 0 < max(distances):
                    powers = np.vander(distances, N=4, increasing=True)
                    return estimate + np.linalg.lstsq(powers, residuals, rcond=None)[0][0]
    return estimate


def accept_report(report, table, poses, geometry, targets):
    recovered = 0
    if report.shape != (len(targets), 14) or not np.isfinite(report).all():
        raise ValueError("Incomplete or nonfinite recovery report")
    for row, target in zip(report, targets, strict=True):
        i, ok, rer, actual_r = row[:4]
        if i != target or (ok == 1 and abs(actual_r - geometry[int(table[target, 1]), 0]) > 1e-9):
            raise ValueError(f"Recovery returned wrong ray or radius for row {target}")
        stop = np.hypot(*row[12:14])
        if ok == 1 and rer == 0 and stop <= 1e-6 and np.allclose(row[4:8], poses[target], atol=1e-9, rtol=0):
            table[target, 7:11] = row[4:8]
            table[target, 11:14] = (0, 1, 1)
            table[target, 14:20] = row[8:14]
            table[target, 20] = stop
            recovered += 1
    return recovered


def run_retries(pairs, table, poses, geometry, angle_step, shift_step, folder, tag, run_macro,
                seed_overrides=None, radius_step=.01):
    filename = folder / f"aim_{tag}.seq"
    output = folder / f"aim_{tag}.txt"
    lines = ["LCL NUM ^i ^f ^ok ^r ^x ^y ^sx ^sy ^dx ^dy ^q ^rx ^ry ^ra ^rb ^rad",
             f'OPE NEW U^1 "{output}"', "OUT N"]
    previous_eye = None
    for target, source in pairs:
        eye = int(table[target, 1])
        z = int(table[target, 5])
        if eye != previous_eye:
            radius, depth = geometry[eye]
            lines.extend([f"RDY S4 {radius:.15g}", "K S4 -0.15",
                          f"THI S2 {depth:.15g}", f"THI S3 {-depth:.15g}"])
            previous_eye = eye
        start, end = poses[source], poses[target]
        delta = end - start
        source_r = geometry[int(table[source, 1]), 0]
        radius_change = geometry[eye, 0] - source_r
        steps = max(1, int(np.ceil(max(np.max(abs(delta[:2])) / shift_step,
                                       np.max(abs(delta[2:])) / angle_step,
                                       abs(radius_change) / radius_step))))
        sx, sy = (seed_overrides or {}).get(target, table[source, 16:18])
        ray, aim = f"R1 F1 Z{z}", f"W1 Z{z} F1"
        lines.extend([f"^sx == {sx:.17g}", f"^sy == {sy:.17g}", "^ok == 1", "^r == 999",
                      "^x == 0", "^y == 0", "^dx == 0", "^dy == 0",
                      f"FOR ^i 1 {steps} 1", "IF ^ok = 1", f"^f == ^i/{steps}"])
        if radius_change:
            lines.append(f"RDY S4 ({source_r:.15g} + ^f*({radius_change:.15g}))")
        for command, left, change in zip(("XDE", "YDE", "ADE", "BDE"), start, delta, strict=True):
            lines.append(f'{command} S"RC" ({left:.15g} + ^f*({change:.15g}))')
        lines.extend([f"CRA {aim} 0 0 ^sx ^sy", f"RSI {ray}", "^r == (RER)",
                      "IF ^r = 0", f"^dx == (x {ray} s9)", f"^dy == (y {ray} s9)",
                      "^q == ^dx*^dx + ^dy*^dy", "IF ^q <= 1e-12",
                      f"^x == (x {ray} si)", f"^y == (y {ray} si)",
                      f"^sx == (x {ray} s1)", f"^sy == (y {ray} s1)",
                      "ELSE", "^ok == 0", "END IF", "ELSE", "^ok == 0", "END IF",
                      f"DEL CRA {aim}", "END IF", "END FOR",
                      '^rx == (xde s"RC")', '^ry == (yde s"RC")',
                      '^ra == (ade s"RC")', '^rb == (bde s"RC")', f"^rad == (rdy s4 z{z})",
                      'WRI U^1 Q"' + " ".join(["'3e.22e'"] * 14) + f'" {target} ^ok ^r'
                      + ' ^rad ^rx ^ry ^ra ^rb ^x ^y ^sx ^sy ^dx ^dy'])
    filename.write_text("\n".join(lines + ["CLO U^1", "OUT Y", "RTN", ""]), encoding="ascii")
    run_macro(filename)
    report = np.loadtxt(output, ndmin=2)
    recovered = accept_report(report, table, poses, geometry, [t for t, s in pairs])
    print(f"Recovery {tag}: {recovered}/{len(pairs)} accepted", flush=True)
    return recovered


def repair_rows(rows_path, geometry_path, directory, run_macro, resume=False, geometries_mm=None):
    """Retain accepted records and replace exclusively failed/skipped ones by traced rays."""
    from p2_finite_quadratic_geometry_raytrace import EVAL_POSES, GAZE_AXIS_DEG, SHIFTS_MM

    if geometries_mm is None:
        from p2_finite_quadratic_geometry_raytrace import GEOMETRIES_MM
        geometry = np.asarray(GEOMETRIES_MM, dtype=float)
    else:
        geometry = np.asarray(geometries_mm, dtype=float)

    table = np.loadtxt(rows_path, ndmin=2)
    geometry_table = np.loadtxt(geometry_path, ndmin=2)
    if geometry.ndim != 2 or geometry.shape[1] != 2:
        raise ValueError("Expected geometry data with radius and pivot columns")
    if table.shape[1] != 21 or geometry_table.shape != (len(geometry) * 4, 12):
        raise ValueError("Incomplete initial tables for selective re-aiming")
    poses = target_poses(table, SHIFTS_MM, GAZE_AXIS_DEG, EVAL_POSES)
    good = usable(table, poses)
    pending = np.flatnonzero(~good)
    summary = {"initial_accepted": int(good.sum()), "initial_failed_or_skipped": int(len(pending)),
               "initial_records": table[pending][:, [0, 1, 2, 3, 4, 5, 11, 12, 13]].astype(int).tolist(),
               "attempts": []}
    if not len(pending):
        return Path(rows_path), summary
    folder = Path(directory).resolve()
    history = {int(i): set() for i in pending}
    counter = 0
    radius_modes = ("direct_radius_seed", "walk_radius", "corrected_radius_seed")
    completed_modes = set()
    if resume:
        # Resume exclusively from verified endpoint outputs from this captured run.
        previous = sorted(folder.glob("aim_[0-9]*.txt"), key=lambda p: int(p.stem[4:]))
        previous += [folder / f"aim_{mode}.txt" for mode in radius_modes
                     if (folder / f"aim_{mode}.txt").is_file()]
        for f in previous:
            report = np.loadtxt(f, ndmin=2)
            targets = report[:, 0].astype(int)
            if not np.all(np.isin(targets, pending)):
                raise ValueError(f"Unexpected retry targets in {f}")
            accepted = accept_report(report, table, poses, geometry, targets)
            summary["attempts"].append(("replayed", f.name, len(targets), accepted))
            tag = f.stem[4:]
            if tag.isdigit():
                counter = max(counter, int(tag))
            else:
                completed_modes.add(tag)
        good = usable(table, poses)
    # A separate first-ray run checks the generated commands and measured stop
    # before issuing any larger batch. Subsequent passes change the seed/direction.
    schedule = () if resume else ((0.75, .06), (.30, .03), (.12, .015), (.06, .008))
    for angle_step, shift_step in schedule:
        remaining = np.flatnonzero(~good)
        chunks = ([remaining[:1], *np.array_split(remaining[1:], max(1, int(np.ceil((len(remaining)-1)/120))))]
                  if counter == 0 else np.array_split(remaining, max(1, int(np.ceil(len(remaining)/120)))))
        for chunk in chunks:
            if not len(chunk):
                continue
            pairs = []
            for target in chunk:
                seed = choose_seed(target, table, poses, good, history[int(target)], angle_step, shift_step)
                history[int(target)].add(seed)
                pairs.append((int(target), seed))
            counter += 1
            n = run_retries(pairs, table, poses, geometry, angle_step, shift_step,
                            folder, counter, run_macro)
            summary["attempts"].append((angle_step, shift_step, len(pairs), n))
            good = usable(table, poses)
        if np.all(good):
            break
    # At the limits of the aperture, the same-pose S1 intercepts from other
    # radii can provide a more accurate launch estimate than any angular neighbor.
    # Only the initial aim is interpolated. Each recorded image is traced at the
    # requested radius, translation and rotation and must pass both checks.
    for mode in radius_modes:
        if mode in completed_modes:
            continue
        missing = np.flatnonzero(~good)
        pairs, overrides = [], {}
        for t in missing:
            keys = [0, 2, 3, 4, 5, 6]
            match = np.flatnonzero(good & np.all(table[:, keys] == table[t, keys], axis=1))
            if not len(match):
                continue
            other = geometry[table[match, 1].astype(int), 0]
            dr = other - geometry[int(table[t, 1]), 0]
            if mode == "direct_radius_seed" and len(match) >= 2:
                powers = np.vander(dr, N=min(3, len(match)), increasing=True)
                fit = np.linalg.lstsq(powers, table[match, 16:18], rcond=None)[0]
                overrides[int(t)] = fit[0]
                pairs.append((int(t), int(t)))
            elif mode == "corrected_radius_seed":
                estimate = corrected_seed(t, table, poses, geometry, good)
                if estimate is not None:
                    overrides[int(t)] = estimate
                    pairs.append((int(t), int(t)))
            elif mode == "walk_radius":
                pairs.append((int(t), int(match[np.argmin(abs(dr))])))
        if pairs:
            accepted = run_retries(pairs, table, poses, geometry, .25, .03, folder, mode,
                                   run_macro, seed_overrides=overrides)
            summary["attempts"].append((mode, len(pairs), accepted))
            good = usable(table, poses)
    if not np.all(good):
        from p2_finite_explicit_chief import shoot_explicit

        missing = np.flatnonzero(~good)
        report, diagnostics = shoot_explicit(table, poses, geometry, good, folder,
                                            run_macro, corrected_seed)
        n = accept_report(report, table, poses, geometry, missing)
        summary["attempts"].append(("explicit_F1_to_stop", len(missing), n))
        summary["explicit"] = diagnostics
        good = usable(table, poses)
    if not np.all(good):
        missing = np.flatnonzero(~good)
        raise RuntimeError(f"{len(missing)} unresolved rows after fine ray aiming. First IDs: {missing[:12]}")
    result_path = folder / "rays_repaired.txt"
    np.savetxt(result_path, table, fmt="%.17g")
    return result_path, summary
