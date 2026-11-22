# Manifest

Project-specific facts for DistortionTracking. Agent workflow rules live in `CLAUDE.md`.

## Documents
- `CURRENT_PLAN.md`: the only plan file (Section 18 is the operational contract, Section 17 the scientific one).
- `P4_MODEL.md`: theory. `P4_IMPLEMENTATION.md`: procedures, constants, results. `Record.md`: experiment records.
- `ALTERNATIVE_MODEL.md` gives the design of the alternative gaze-only tilt model. The user requested a separate file as an exception to the plan-file rule.
- Audited L0 status. The baseline is complete. The hypothesis is **NOT SUPPORTED**. FL remains the default. L1 awaits user approval.
- Obsolete, do not recreate: `CURRENT_MODEL.md`, `Theory.md`, `P4_SPEC.md`.

## P4 state
- FL is the default gaze model; F/quadratic is the fallback.
- Preserve the strict result `L0=True, L1=True, L2=False, CLOSE: F`; do not relax gates.
- Gaze comes from a polynomial on the eight-point mean; the centre-correction goal is dropped.

## Scripts
- `Script\` holds 12 scripts. The 11 retained scripts must stay byte-for-byte unchanged. The counts are not audited.
- `Script\p4_tiltA0.py` implements the alternative tilt model. In round 1 (round number not audited), it supports only rung L0. Its options are `--rung L0` and `--selftest`.
- The FL entry point is `Script\p4_linA.py`. Import chain: `p4_linA` -> `p4_final` -> `p4_accom_test` plus the `p4_a0_*` helpers.
- Of the retained scripts, only `p4_linA` and `p4_final` use the shard input (`data\p4_raytrace`). The other `p4_a0_*` scripts still default to a stale `p4_raytrace_251x251_12p5_A4.pkl`.
- No tests, linter or formatter exist. The only self-check for the retained scripts is `Script\p4_linA.py --selftest`.

## Layout
- `data\`, `docs\`, `archive\` and the run-output folder are gitignored.
- `Lens\` holds the CODE V `.seq`, `.len` and `.env` files.
