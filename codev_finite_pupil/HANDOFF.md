# Handoff for the Artificial-Eye Purkinje Optical Bench

**Last updated** 2027-01-01 · **Windows workspace** `codev_finite_pupil` · **Linux workspace** `/home/aplab/p2`

## 1. Current goal and status

**Goal:** find how much of the measured X-dependent gaze error (0.504 arcmin RMS) comes from the finite aperture and the real Canon lens.

| Part | Status, 2027-01-01 |
|---|---|
| P1 and P2 with the full Canon lens, Python trace against CODE V | Both validated at the same 19 poses, about 64,900 rays each |
| P1 and P2 in C++ | All gates passed on the Windows PC. The independent Opus review accepted the forward model |
| General model: one origin, six eye movements, both LEDs for P1 and P2, all rig and eye values configurable | Checked with CODE V for the four combinations of LED and reflection. The fit passed on made data only, not yet on real data |
| X-leakage test with P1 and P2 | **Next step, on the other rig.** Both spots are in the library |

Results: [Record.md](../Record.md), entries 2027-01-01 and 2026-12-30. Plan and definitions: [CURRENT_PLAN.md](../CURRENT_PLAN.md), Section 25 (present model) and Sections 22 to 24 (first validation). Facts for the leakage test: Section 23.9.

## 1a. Use the C++ library on the other rig

The other rig uses the C++ library only. It needs Python 3.10 or later and NumPy 1.23 or later. It does not need CODE V, a compiler or the `runs` folder. From the project root:

```text
git fetch
git switch codev-finite-pupil
git pull
python3 native/tests/check_canon.py
```

1. The first lines show the path of the library. It must be in `native/bin`.
2. The last line must be `PASS`. If it is not `PASS`, do not use the library on that PC.
3. If the library does not load, build it from the source ([native/README.md](../native/README.md)). The Linux file needs glibc 2.35 or later (`ldd --version`). Then also set `P2_FINITE_LIBRARY` to the file that you built.

**The tracker also uses this library after the pull,** and not an older build in `runs`. The tracker code did not change. Its results were bit-identical at 1,000 poses on Windows. This comparison did not run on Linux. To keep another library, set `P2_FINITE_LIBRARY` to its path.

```python
import sys
sys.path.insert(0, "Script")
from canon_native import CanonModel

p1, p2 = CanonModel(1), CanonModel(2)        # CanonModel() without a number is P2
r = p1.spots([-5, 0, 5], 0.0)                # A in deg, X in mm
px = r["centroid_mm"] / 0.0055 + [936, 416]  # XIMEA pixels
```

**Change or fit the rig.** `canon_rig.py` has one name for each physical value, and it drives P1 and P2 together. The fit needs SciPy.

```python
from canon_rig import RIG, Rig, fit

rig = Rig()                                      # the present fitted values
rig.set({"camera.x": -69.5, "front.radius": 7.9})
px = rig.pixels([-5, 0, 5], 0.0, V=2.0)          # poses x (P1, P2) x (x, y); V: vertical angle
rig.save("rig.json"); rig = Rig.load("rig.json")
r = fit(Rig(), measured_px, RIG, A=A, X=X)       # RIG: the 15 default free values
r["rig"], r["sigma"], r["weakest"], r["blocked"]
```

Start a fit from the present values. With A from −5 to +5 deg only, give priors, because the positions do not separate all 15 values well. Since 2027-01-01 the positions are from the line of the cornea vertex: LED x and camera x are 0.68363 mm larger than in commit `74b78b4`, and `pivot.x` replaces `cornea.x`. The names and the reference point are in [CURRENT_PLAN.md](../CURRENT_PLAN.md), Section 25.

`chief_mm` is the chief ray. `centroid_mm` is the mean over the full stop. `rms_diameter_mm` is the spot size. `aim()` and `trace()` give single rays for a spot diagram, for one pose per call. A ray that misses the cornea, is blocked by it, is lost, or goes away from the camera is invalid: its class is not 0 and all its values are NaN. Class −16 is a ray outside the camera stop. Its positions are right, but it is not light on the sensor.

**Range.** The model has no angle limit. Only the cornea edges (front 6.0 mm radius, rear 4.14 mm radius), the lens and the stop limit the light. For X from −1.5 to +1.0 mm, P1 works from about −60 to +17 deg and P2 from about −92 to +56 deg. Before 2027-01-01 the front edge was 7.0 mm and P1 worked to +26 deg. To change an edge, use `front.clear_radius` or `rear.clear_radius` in `canon_rig.py`. If a part of the spot is blocked, `spots()` gives status 4 and NaN. `trace()` still gives the single rays.

**Other LED.** P1 uses the lower LED (LED1) and P2 the upper LED (LED2). `rig.pixels(A, X, leds=(2, 1))` gives P1 from LED2 and P2 from LED1.

**Comparison with CODE V.** P1 and P2, each from both LEDs, at 19 poses with A from −25 to +25 deg and X from −1.5 to +1.0 mm, 850 nm. Six more cases use vertical angle, torsion, Y, Z, other LED, camera and cornea values, a rear cornea offset and tilt, and the cornea edge. The equations are the same at every pose. The check covers the calculation. It does not show that the prescription matches the real camera. From A = +12.5 deg on, the P1 rays hit the cornea about 5 mm or more from its centre.

## 1b. The CODE V model

[p2_canon_model.seq](p2_canon_model.seq), structure by the user, 2027-01-01, SHA-256 `738b34965b95d2df5c15b0aed15d18aab2409cf4a0dac0f6af077d7497664e46`. Do not edit it without the permission of the user. A changed byte needs a new check.

- **Zooms:** Z1 is P1 from LED1 (lower), Z2 is P1 from LED2 (upper), Z3 is P2 from LED1, Z4 is P2 from LED2. There is one source on the axis.
- **LED:** S1 holds its place from S2 (XOD, YOD, THI S1) and its direction (ADE, BDE, with the other sign). To move the LED in x, change XOD and give XDE the opposite value; the same for y.
- **Reference:** S2 is the origin. The front cornea vertex at A = 0, X = 0 is at x = y = 0, z = −14.191 mm. The LED x and y are the values of the bench table. S3 holds the eye movement; its XOD 0.68363 mm is the fitted rotation axis of A. Only S1, S3 and S8 have a decenter. S7 returns to S2. S8 is the first lens vertex. For a stage movement X, S3 needs XDE = 0.99928 X, YDE = 0.00111 X and ZDE = −0.03793 X.
- **Chief ray:** the `CRA` lines in the file are for A = 0, X = 0. For another pose, run `python Script/canon_seq.py --A -25 --X 0` and give CODE V the lines that it prints. With the lines for A = 0, CODE V can fail or find a false ray.
- **EPD** is zoomed: 0.158885 mm (P1) and 0.0701085 mm (P2). `SET VIG` gives factors at every pose. EPD and factors only set the CODE V ray sampling. The real aperture is the stop S14, `CIR 1.28879093963221` mm radius.
- **Camera distance:** the first lens vertex is 84.88 mm from the cornea vertex at A = 0, X = 0. The old file gave this distance with S9 = 24.21582086309779 mm.
- **S19** (last lens surface to the sensor) is −81.143489653 mm, chosen to match the fitted angular scale. The standalone prescription gives −80.768879473 mm.
- **P2 at A = 0, X = 0:** chief ray −0.123625306733, −0.725958406701 mm; centroid −0.123726785, −0.726079786 mm; RMS diameter 7.83 µm.
- **P1 at A = 0, X = 0:** chief ray 0.849187975, 1.097118915 mm; centroid 0.849230597, 1.097316238 mm; RMS diameter 20.38 µm.
- [canon_p1.py](../Script/canon_p1.py) and [canon_p2.py](../Script/canon_p2.py) are the first validation records. They read only the old model file (Git commit `060014c`). [canon_general.py](../Script/canon_general.py) checks the present file. These scripts need CODE V and start their own session. Close other CODE V sessions before a run.

## 1c. Earlier ideal-lens package

The folder [fp_staging](fp_staging/RUN_LIST.txt) and [its plan](PLAN_FINITE_PUPIL_CODEV_OPUS.md) use an ideal lens. Its CODE V Parts A and C did not run. The full Canon model replaces them as the next step. The offline smooth-eye result with the ideal lens is a gaze change of at most 0.0045′, against a limit of 0.05′. The cause of the error in the real spots remains open. The macros in `fp_staging` have paths of the Windows PC. The original `fp_package_v1.zip` is only in the Git history (commit `6d8950f`).

The recording details and earlier errors are in RECORD, section 0000d, in the Linux workspace. The links in the sections below point to files in that workspace.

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
