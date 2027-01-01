# Manifest

Project-specific facts for DistortionTracking. Agent workflow rules live in `CLAUDE.md`.

## Current project map

| Work | Starting point | Role |
| --- | --- | --- |
| Finite-source P1/P2 tracking | [Final model and usage](MODEL_P1_P2.md) · [Single command-line entry point](Script/p2_finite.py) | Calibrate corneal geometry from P1 and P2, then jointly estimate gaze and lateral translation. |
| Full Canon lens model of the artificial-eye bench | [Handoff](codev_finite_pupil/HANDOFF.md) · [Python binding](Script/canon_native.py) | Forward trace of P1 and P2 through the full Canon lens in C++, validated against CODE V. |
| Earlier finite-source studies | [Study record](Script/finite_studies/STUDIES.md) · [Replay directory](Script/finite_studies/) | Single-axis sweeps, figures, polynomial and radius tests, difference-only gaze, and estimator comparisons. |
| P4 gaze tracking | [Theory](P4_MODEL.md) · [Implementation](P4_IMPLEMENTATION.md) | The accepted FL model, its F/quadratic fallback, and the preserved selection evidence. |
| Experiment history | [Record](Record.md) · [Plan and handoffs](CURRENT_PLAN.md) | Prior decisions, test protocols, and project provenance. |

## Documents
- `CURRENT_PLAN.md` is the only plan file. Section 20 covers the finite-source handoff. Sections 17 and 18 cover the P4 handoff and its completed cleanup.
- `P4_MODEL.md`: theory. `P4_IMPLEMENTATION.md`: procedures, constants, results. `Record.md`: experiment records.
- `ALTERNATIVE_MODEL.md` gives the design of the alternative gaze-only tilt model. The user requested a separate file as an exception to the plan-file rule.
- In the alternative P4 tilt study the audited L0 baseline is complete. Its hypothesis is **NOT SUPPORTED**. FL remains the default. L1 awaits user approval.
- Obsolete, do not recreate: `CURRENT_MODEL.md`, `Theory.md`, `P4_SPEC.md`.

## P4 state
- FL is the default gaze model; F/quadratic is the fallback.
- Preserve the strict result `L0=True, L1=True, L2=False, CLOSE: F`; do not relax gates.
- Gaze comes from a polynomial on the eight-point mean; the centre-correction goal is dropped.

## Scripts
- For finite-source work, run `python Script/p2_finite.py --help`. The same entry point handles calibration, forward prediction, frame tracking, CODE V reference acquisition, and independent validation.
- The [C++ shared library and Python binding](native/README.md) expose prediction, pose estimation and the sensitivity matrix. Run `python Script/p2_finite.py benchmark --frames 2048` to measure end-to-end calls from Python with centroids supplied in memory.
- `Script/canon_native.py` is the thin binding of the Canon trace in the C++ library. `python Script/canon_native.py grid` writes a table over A −25 to +25 deg and X −1.5 to +1.0 mm.
- `Script/canon_rig.py` holds the named parameters of the rig and the eye, for a changed setup or a fit. `Script/led_spot.py` makes the pixel image for the fiber source.
- `Script/canon_general.py` checks the present CODE V file. `Script/canon_seq.py` is its independent reader and trace, and prints the `CRA` lines for a pose.
- `python native/tests/check_canon.py` checks the library against the stored CODE V rays. It needs no build and no CODE V. Run it after each pull or source change.
- `Script/canon_p1.py` and `Script/canon_p2.py` are the CODE V validation records. Do not change them: their hashes are part of the gate results. They read only the old model file (Git commit `060014c`).
- To list or replay historical finite experiments, use `python Script/finite_studies --list` or `python Script/finite_studies STUDY [original arguments]`. The protected P4 scripts from the earlier handoff remain separate.
- `Script\p4_tiltA0.py` implements the alternative tilt model. In round 1 (round number not audited), it supports only rung L0. Its options are `--rung L0` and `--selftest`.
- The FL entry point is `Script\p4_linA.py`. Import chain: `p4_linA` -> `p4_final` -> `p4_accom_test` plus the `p4_a0_*` helpers.
- Of the retained scripts, only `p4_linA` and `p4_final` use the shard input (`data\p4_raytrace`). The other `p4_a0_*` scripts still default to a stale `p4_raytrace_251x251_12p5_A4.pkl`.
- The finite-source numerical regression check is `python Script/p2_finite.py validate`. The retained P4 self-check is `python Script/p4_linA.py --selftest`.

## Layout
- `data\`, `docs\`, `archive\` and the run-output folder are gitignored.
- `native/bin/` holds the built libraries for 64-bit Windows and Linux. Make both again when the C++ source changes.
- `codev_finite_pupil/reference/` holds the CODE V reference rays. `SHA256SUMS` identifies the files.
- `Lens\` holds the CODE V `.seq`, `.len` and `.env` files.
- `data/p2_raytrace/` holds retained finite-source reference, held-out, and historical ray data. Reproducing new optical rays requires CODE V. Calibration, tracking, and validation from saved rays run in Python.
- `figures/` contains experimental recordings and fixation analysis alongside optical figures. The measured data and the simulated validation have distinct origins.
