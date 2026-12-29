# Handoff for the Artificial-Eye Purkinje Optical Bench

**Last updated** 2026-12-29 · **Workspace** `/home/aplab/p2`

## 1. Current goal and status

**Extend the forward model from a camera pinhole to a small finite entrance pupil.** Determine how aperture averaging and defocus change the four Purkinje spots and how much of the measured X-dependent gaze error they explain. Start offline with XIMEA and keep the fitted rig fixed for the comparison.

The ray path was checked in the native and Python code. The finite-pupil extension is **implemented offline for XIMEA and waits for the CODE V validation** (section 1a). The physical parameter sweeps and the pinhole comparison with real square waves are complete. Their errors, recording details and output links are in [RECORD, section 0000d](RECORD.md#0000d-pinhole-model-and-real-data-checks). The recording files remain at their original paths.

## 1a. Next step: CODE V validation (XIMEA only)

**Goal:** show with CODE V 2024.03 SR1 that the forward model is correct. The user runs the package on the CODE V machine. The colour camera comes only after all XIMEA gates pass (user, 2026-12-29).

1. Take `fp_package_v1.zip` (SHA-256 `aa2d9eb953a0e39c25eb55b11336913473e5a4fab07200464c6b9210a1adeed7`). Unpack it to `C:\fp` and check it: [plan, section 6.2](PLAN_FINITE_PUPIL_CODEV_OPUS.md).
2. Do Part A (plan 1.2 and 1.3). Its roll test chooses `lens_plus` or `lens_minus`. Then do Part C (plan 6.2). All lines to type are in `RUN_LIST.txt`.
3. If CODE V rejects the first line of a Part C macro (`LCL NUM` with 32 names), split it into two `LCL NUM` lines. Correct only syntax, never a number. Copy changed files and notes to `C:\fp\out`.
4. Bring back `fp_return_v1.zip`. LINUX then runs `fp_compare_codev.py` and `fp_linux_gates.py` in `runs/a_xtrans_sqwave/finite_pupil/`. Main limit: 1 nm for ray positions and path lengths.

**State:** the package passed a dry run with a Python stand-in, not with CODE V. Offline result, final only after the gates: on a smooth eye the full bundle, the known source and the real Gaussian fit change the gaze by 0.0045′ or less (limit 0.05′). The cause of the error in the real spots stays open. CODE V checks the ray tracing, not the shape of the real eye.

## 2. How the current ray trace works

- The December 23 rig builds the smooth PMMA corneal surfaces and the fixed LED/camera geometry. Input pose is eye angle `A` and translation `X`. The current assay uses dim P1 and P2 from each camera. [Rig builder](runs/a_xtrans_sqwave/phys_forward_polygn.py#L69) · [Fitted rig](runs/a_xtrans_sqwave/out_cal_x11_13_shape/joint_fit/on_rig_free/joint.json)
- The solver starts at the camera entrance-pupil centre and adjusts two ray slopes until the backward ray reaches the LED centre. **P1** reflects at the front cornea. **P2** refracts through the front, reflects at the rear, then refracts back out through the front. The camera projects the solved slopes with the signed scale `S = -magnification × distance`, then applies pixel pitch and offsets. The eye's clear radius is a separate surface limit. [Native ray path](distortion_tracking/native/src/optics.cpp#L228) · [Native sensor projection](distortion_tracking/native/src/optics.cpp#L426)
- Start the extension in the vectorized Python trace. It exposes each ray crossing and supports LED-position offsets. The existing `image_shape` helper probes the effect of LED size. Its source offset is a modeling input. [Python tracer](runs/a_xtrans_sqwave/leak_review/shape_trace.py#L217) · [LED shape helper](runs/a_xtrans_sqwave/leak_review/shape_trace.py#L299)

## 3. Finite-pupil plan and checks

This is the first outline. Where it differs, [the CODE V plan](PLAN_FINITE_PUPIL_CODEV_OPUS.md) is in force.

1. **Sample the camera entrance pupil.** Start with 19 symmetric, area-weighted points on a circular disk, then use denser sampling to check convergence. Shift the ray origin along the camera's local x and y axes and solve again to the same LED point. Preserve the pupil centre, camera axes and LED geometry. XIMEA's 50 mm lens at f/14 gives an estimated starting diameter of about 3.6 mm. The colour-camera entrance diameter and both cameras' focus distances at the recorded settings still need independent evidence.
2. **Project off-centre rays to a fixed sensor.** For a pupil offset vector `p` in mm, backward slope `s`, and positive focus distance `Df` from the entrance pupil, use `S × (s + p/Df)` in sensor mm. Keep the signed channel scale and use one focus distance per camera for both spots. The current thin-lens object distance is a starting approximation for `Df`. A point at that focus distance must land at the same location for every pupil sample.
3. **Measure the aperture effect.** Save the centroid, geometric spot width, pupil area fraction passed, and P1 and P2 footprints. Check all three P2 crossings, including the first front hit omitted by the current P2 visibility test. Track blocked rays and failed solves separately. Uniform area weights are the geometric baseline. Add finite LED size in a separate test using supported dimensions. Include diffraction, pixel integration and the same clipped Gaussian fit when comparing simulated widths to image-fit widths. For the scratch, report footprint overlap and conditional slope sensitivity while the 2D groove profile is unknown. The earlier 0.112 mm full horizontal XIMEA P1 footprint was a small-shift estimate for f/14. [Footprint check](runs/a_xtrans_sqwave/out_std1/noise_gain/log_noise_gain.txt#L12)
4. **Run controls first.** Check the zero-radius limit against the current native and Python chief-ray outputs, then check pupil symmetry, an in-focus point, an off-focus point with known geometric blur, ray closure and sampling convergence. Establish focus and aperture from optical evidence or state the assumptions. Keep gaze leakage out of that fit.
5. **Compare with stored images.** Use the same nominal two-camera inverse with no correction curve for both traces. Compare archived widths and the same three recorded square waves at matched X stops. Report centroid shift, X-dependent and full-wave RMSE, and measured step size before and after. The real-data comparison script, exact recordings and metrics are in [RECORD, section 0000d](RECORD.md#0000d-pinhole-model-and-real-data-checks). Consider a native port after the Python model and controls pass.

## 4. Reader and data in use

| Item | Current use |
|---|---|
| **Rig in use / no curve** | December 23 camera, LED and eye fit. The no-curve inverse solves A and X from the four spots without an A-only correction. The wide lookup is `out_std1/live_model_wide3.pkl`. [Inverse](runs/a_xtrans_sqwave/leak_review/live_check.py#L26) |
| **C2 filled** | Frozen standard for the two-camera A-only reader. Keep `curve_c_filled.pkl` (SHA-256 starts `70a910563218e1be`). New-data places are −2.0° to +2.3°. The scratch is flagged at −1.1° to −0.6°. Curve B is the backup. [Reader](runs/a_xtrans_sqwave/leak_review/a_only_reader.py) |
| **S-A** | Frozen XIMEA-only signal using dim P1 and P2. Built from still-X rows and solves X from spots. `signal_frozen.json` SHA-256 `e4578cfdc50650e585841b8c5932346c446495a17250ab9142884cfe6cf4cb91`. Valid for A −5° to +4°, X ±0.4 mm and place below about +3.8°. [Reader](runs/a_xtrans_sqwave/leak_review/frozen_signal.py) |
| **Baseline S3** | Older two-camera rig plus a spot table from five still-X rows. Keep the name distinct from S-A and from the current pinhole reference. |

- `x11_13` is the reference for A and X. Align other recordings by one image-derived offset in A and X, with separate A offsets below and above zero. Raw stage labels need the recorded gear-play and rescan zero corrections. Use the existing registered coordinates in the saved comparison inputs. [Alignment log](runs/a_xtrans_sqwave/out_std1/log_align_x11_13.txt)
- The nominal trace can provide geometry and visibility over ±2 mm. The December 25–26 static rows had scored X ranges of 10.10–13.60 mm and 10.10–13.50 mm, with no full ±2 mm reader measurement. The old reader simulation above ±1 mm remains withdrawn. See [RECORD, section 0000c](RECORD.md#0000c-motion-simulation-static-eye-similar-positions-model-limits-2026-12-25-to-12-26-old-handoff-sections-0-and-6).
- Use the archived recordings listed in section 0000d. For run 32, leave out block `b00_sqwave`. The older moving-X material stays outside the still-image comparison. Use of the deferred recordings' stationary segments requires explicit user approval.

## 5. Bench and operating rules

- **Current work is offline.** Stage moves, scans, camera settings and aperture changes require explicit user approval. Agents never home X. A stays within ±60°. Keep the X counter between **10.0 and 13.5 mm** at **0.02 mm/s or less**. Counts were lost around 13.6–14.4 mm in both directions.
- The last recorded stage state on 2026-12-26 was **true X 12.00 mm, counter 119808, A 0°**. A restart or homing invalidates the counter reference. Locate `reference_x11_13_mid` by image. Approach X from below. If returning, go back to the X = 10 reference image before going up. Record several reference images.
- A has about 18′ of play near zero. Commands between −0.2° and +0.2° can leave the eye still. Use commands at or beyond ±0.3° in approved scans. The stage can hang at +0.4° to +1.8° on a downward approach. The recorded recovery is a 1° upward move followed by a return. Use image angles where the encoder label is unreliable. [Stage history](RECORD.md#0000c-motion-simulation-static-eye-similar-positions-model-limits-2026-12-25-to-12-26-old-handoff-sections-0-and-6)
- **Acquisition and fitting.** Use images taken while X is stationary. Save equal numbers of images per camera in any approved new scan. Fit dim P1 and P2 with a 2D Gaussian, excluding pixels ≥250 on XIMEA and ≥220 on colour. Use only the short 60 µs XIMEA images for bright P1. Mark ghost P2 frames as NaN.
- **Analysis.** Use `~/.pyenv/versions/venv/bin/python`. Keep real-eye corrections independent of known X. Evaluate physical sources separately and compare similar places across several angles. Report the error statistic explicitly. Show before/after square waves with the individual images, reference gaze and X.
- **Roles.** The main session orchestrates and implements. GPT-6.3 Astra plans and reviews, at max effort by default unless the user specifies another effort. GPT-6 Luna at low effort handles mechanical builds and runs. Use approved execution paths.
- **Protect stored outputs.** Do not run or import `std_score.py`, `std_xsim_{inputs,replay,source,predict}.py`, `std_cause.py`, `std_own_row.py`, `std_smooth_shape.py`, `std_xlocked.py` or `std_step1_gain.py`. `score_rescan*.py --score` and the `main()` functions in `offline_campaign_evals/` overwrite stored results. Do not import `motion_real.py`, `align_to_x11_13.py` or `similar_positions.py`. Use their stored outputs. The `out_std1/void_v2/` results are void.
- **Old stage scripts.** Do not run `go_home_from_14.py`, `scan_static_x2mm.py` or the existing `scan_static_x10_14.py`. The latter missed the X jump. User-only recovery and controller details are archived in [RECORD, section 0000d](RECORD.md#0000d-pinhole-model-and-real-data-checks).

## 6. Camera reference

| Item | XIMEA | Colour |
|---|---|---|
| Sensor | CB120RG-CM-X8G3, 4096 × 3072, 5.5 µm, MONO8 | AR0330, 1920 × 1080, 2.2 µm, USB 05a3:9422, `/dev/video0` |
| Lens | Canon 50 mm + 33 mm tube, f/14 | M12, 6 mm |
| Current rig magnification | 0.8415 | 0.2457 |
| Recorded settings | 2200 µs (2400 µs in `cal12` and runs 10–16), short 60 µs, 0 dB, 20 Hz | Raw YUYV at 5 Hz, auto exposure 1, exposure 1 (0.1 ms), gain 0, backlight 0, contrast 32, gamma 100, sharpness 0 |

For an approved session, set colour controls before opening the stream and verify them afterward. [Camera control](runs/a_xtrans_sqwave/xt_hw.py)
