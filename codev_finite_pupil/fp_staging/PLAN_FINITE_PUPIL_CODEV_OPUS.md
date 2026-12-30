# Plan: full spot diagrams with a finite pupil (XIMEA), validated with CODE V

Local copy for the Windows fp_staging run. The release ZIP and MANIFEST.sha256 retain their original hashes. Nine output paths in eight macros and the two instruction files were adapted for this folder. MANIFEST.local.sha256 records the staged payload.

Planner: Opus 5.6 max · 2026-12-29, after review R1 (three rounds) · **Status: the calculation on LINUX is done. On a smooth eye, the finite pupil and the Gaussian fit do not explain the error (section 13). The package for the CODE V machine is reviewed. It goes out after the corrections of 13.4. Next: one visit with Parts A and C. Nothing is validated by CODE V yet.**

## 0. Start here

**Hypothesis of the user (2026-12-29), to be tested.** The gaze error that changes with X comes from two causes:

- **(a) Ray trace.** The model uses one ray per spot, through the centre of the camera pupil (the chief ray). The real light is a full bundle of rays.
- **(b) Localisation.** The real position is the centre of a Gaussian fit to an image. This centre can differ from the true centroid of the light.

**Method.** Trace the full bundle (the spot diagram). Make the spot image from it. Fit this image with the same code as the real images. Then compare the chief ray, the centroids and the fitted centre, and see how much of the real error the difference explains.

**Scope.** XIMEA only, spots P1 and P2. The fitted rig stays fixed. Nothing is tuned to the gaze error. CODE V is 2024.03 SR1, as in the stored lens files. Only the check of the rays runs on the CODE V machine. The colour camera is not in this package. Its lens data are known since 2026-12-29. Appendix C says what is possible with them. It needs the user's yes.

**Result (Python only; final when the gates pass).** On a smooth eye, the full bundle and the Gaussian fit change the gaze by 0.0045′ or less over X ±0.4 mm. The limit is 0.05′, and the real error stays 0.504′. So they are not the cause. On the real images, no other way to find the spot centre removes the error: at best it falls to 0.482′. So most of the error is not made by the fit. The spots really lie at other places than the model says. Small waves on the real surface are the best known candidate (13.3).

### Can I start on the CODE V machine now?

- **Yes, as soon as you have `fp_package_v1.zip`. One visit is enough.** The zip has all files for both parts. You type the short lines of 1.2 and 6.2. You copy no text by hand.
- **First Part A (section 1).** It tests the new pupil formula with CODE V's own lens, settles the open CODE V points (roll sign, lens module, some command forms), measures the speed, and proves that CODE V still gives the old numbers.
- **Then Part C (section 6).** It checks the rays of the real rig and makes full spot diagrams at six poses. The roll test of Part A decides which lens folder it uses. If Part A needs more than a syntax correction, do not run Part C. Bring Part A back.
- **What the visit can show:** that our rays are right. No CODE V run of this rig exists, and the next step uses the same rays. The visit will hardly change the result above, because the ray part (a) is more than 10 times below the limit.

| Part | Who | Where | What | Needs first |
|---|---|---|---|---|
| **A** | User | CODEV | Three short tests in CODE V | `fp_package_v1.zip` |
| **B1** | Main session writes, Haiku runs | LINUX | Test of the localisation with stored real images (5.1) | Done |
| **B2** | Same, and Opus reviews (R1) | LINUX | Python rays, spot images, controls, result on a smooth eye, package | Done, except the corrections of 13.4 |
| **C** | User | CODEV | Type eight lines in CODE V. Bring back one zip | Part A, on the same day |
| **D** | Main session, Haiku, Opus reviews (R2, R3) | LINUX | Gates and verdict on the hypothesis | `fp_return_v1.zip` |

| Question | CODE V does | LINUX does |
|---|---|---|
| (a) Chief ray against full bundle | Position, launch slope and path of every ray | Same rays in Python, weights, centroids, comparison |
| (b) Centroid against fitted centre | Only the check of the path lengths | Spot image, real fit code, stored real images |
| Part hidden in the rig, gaze, verdict | Nothing | All |

**If a gate fails, stop.** Do not start the next part. Use section 8. Roles: main session = Opus 5.6, Haiku = Haiku 5.5 low, reviewer = Opus 5.6 max. They replace the names in HANDOFF.md section 5.

| Word | Meaning |
|---|---|
| **LINUX** | The machine with the data, `/home/aplab/p2`. It has no CODE V. Links in this file work only there |
| **CODEV** | The Windows machine with CODE V |
| `FP/` | New folder `runs/a_xtrans_sqwave/finite_pupil/` on LINUX |
| `x_P1`, `x_P2` | The two XIMEA spots. P1 is the dim P1 (lower LED). P2 uses the upper LED |
| Spot diagram | The sensor points of all rays of one spot |
| X pattern | The part of the gaze error that changes with X. Its mean over the X stops is subtracted |
| `p` | A point in the pupil, in mm from the centre. `a` is the pupil radius |
| `s` | Slope of the ray in the camera frame, between pupil and eye |
| `Df` | Distance from the pupil to the plane that is in focus, in mm, positive |
| `S` | Fitted scale of the camera, in mm, negative |

## 1. Part A: first tests on the CODE V machine

The blocks below use the commands of the stored CODE V files, with a few exceptions (appendix A, "Not yet proven"). **They were not run in CODE V.** If CODE V rejects a line, write down the line and the message, correct only the syntax, and run again. Never change a number.

### 1.1 Prepare

1. Verify the prepared staging folder in step 1 of 6.2. Then go to 1.2.
2. Use the staged macros in `C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging`. Before rerunning a macro, delete its old output files from the out folder.

`A1_old_lens.seq` (the old lens, chief rays, three poses):

```text
LCL NUM ^i ^a ^b ^r ^x ^y
OPE NEW U^1 "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out\A1_old_lens.txt"
OUT N
FOR ^i 0 2 1
  ^a == 5.0*^i
  ^b == -2.5*^i
  ADE S"RC" ^a
  BDE S"RC" ^b
  RSI R1 F1 Z1
  ^r == (RER)
  ^x == 999
  ^y == 999
  IF ^r = 0
    ^x == (x r1 f1 z1 si)
    ^y == (y r1 f1 z1 si)
  END IF
  WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e'" ^a ^b 1 ^r ^x ^y
  RSI R1 F1 Z5
  ^r == (RER)
  ^x == 999
  ^y == 999
  IF ^r = 0
    ^x == (x r1 f1 z5 si)
    ^y == (y r1 f1 z5 si)
  END IF
  WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e'" ^a ^b 5 ^r ^x ^y
END FOR
CLO U^1
OUT Y
WRI "A1 DONE"
RTN
```

`A3_speed.seq` (2000 rays through the old lens, then one hit point with its depth):

```text
LCL NUM ^i ^a ^r ^x ^y ^z
OUT N
ADE S"RC" 0
BDE S"RC" 0
FOR ^i 1 2000 1
  ^a == 0.0005*^i
  XDE S"RC" ^a
  RSI R1 F1 Z5
END FOR
XDE S"RC" 0
RSI R1 F1 Z5
^r == (RER)
^x == (x r1 f1 z5 s4)
^y == (y r1 f1 z5 s4)
^z == (z r1 f1 z5 s4)
OPE NEW U^1 "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out\A3_speed.txt"
WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e'" ^r ^x ^y ^z
CLO U^1
OUT Y
WRI "A3 DONE"
RTN
```

`toy_lens.seq` (one object point, a movable pupil, CODE V's ideal lens; no eye). The numbers are chosen so that 1/112.5 + 1/90 = 1/50:

```text
RDM;LEN
TITLE 'TOY PUPIL TEST'
NA    0.02
DIM   M
WL    850.0
REF   1
WTW   1
XOB   0.0
YOB   5.0
WTF   1.0
SO    0.0 112.5
S     0.0 0.0
  SLB "CDEC"
  XDE 0.0; YDE 0.0; ZDE 0.0
  ADE 0.0; BDE 0.0; CDE 0.0
S     0.0 0.0
  SLB "CAM"
S     0.0 0.0
  STO
  SLB "PUP"
  XDE 0.0; YDE 0.0; ZDE 0.0
  ADE 0.0; BDE 0.0; CDE 0.0
S     0.0 -112.5
  SLB "CAM2"
  RET S2
S     0.0 112.5
  SLB "FOC"
S     0.0 0.0
  SLB "LENS"
  MOD
  MFL 50.0
  MBF 50.0
  MED 10.0
  MFD 45.0
S     0.0 90.0
  SLB "LENSR"
SI    0.0 0.0
GO
```

`A2_toy.seq` (five pupil points, object in focus and 12.5 mm out of focus, then a 10° camera roll, and the same ray again from another start point):

```text
LCL NUM ^i ^j ^a ^b ^d ^r ^u ^v ^f ^g ^x ^y ^e ^h ^p ^q
OPE NEW U^1 "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out\A2_toy.txt"
OUT N
FOR ^i 0 1 1
  ^d == 112.5 + 12.5*^i
  THI S0 ^d
  FOR ^j 0 4 1
    ^a == 0.0
    ^b == 0.0
    IF ^j = 1
      ^a == 2.0
    END IF
    IF ^j = 2
      ^a == -2.0
    END IF
    IF ^j = 3
      ^b == 2.0
    END IF
    IF ^j = 4
      ^b == -2.0
    END IF
    XDE S"PUP" ^a
    YDE S"PUP" ^b
    RSI R1 F1 Z1
    ^r == (RER)
    ^u == 999
    ^v == 999
    ^f == 999
    ^g == 999
    ^x == 999
    ^y == 999
    IF ^r = 0
      ^u == (x r1 f1 z1 s4)
      ^v == (y r1 f1 z1 s4)
      ^f == (x r1 f1 z1 s5)
      ^g == (y r1 f1 z1 s5)
      ^x == (x r1 f1 z1 si)
      ^y == (y r1 f1 z1 si)
    END IF
    ^e == -90.0*((0.0-^a)/^d + ^a/112.5)
    ^h == -90.0*((5.0-^b)/^d + ^b/112.5)
    ^p == ^x-^e
    ^q == ^y-^h
    WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e' '3e.22e'" ^d ^a ^b ^r ^u ^v ^f ^g ^x ^y ^p ^q
  END FOR
END FOR
CLO U^1
THI S0 112.5
XDE S"PUP" 0.0
YDE S"PUP" 0.0
CDE S"CDEC" 10.0
RSI R1 F1 Z1
^r == (RER)
^x == 999
^y == 999
IF ^r = 0
  ^x == (x r1 f1 z1 si)
  ^y == (y r1 f1 z1 si)
END IF
OPE NEW U^1 "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out\A2_roll.txt"
WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e'" ^r ^x ^y
CRA W1 Z1 F1 0 0 0.5 0.5
RSI R1 F1 Z1
^r == (RER)
^p == 999
^q == 999
IF ^r = 0
  ^p == (x r1 f1 z1 si)
  ^q == (y r1 f1 z1 si)
END IF
DEL CRA W1 Z1 F1
WRI U^1 Q"'3e.22e' '3e.22e' '3e.22e'" ^r ^p ^q
CLO U^1
OUT Y
WRI "A2 DONE. Roll test, sensor x:" ^x
RTN
```

### 1.2 Run

Type these lines in the CODE V command window, one after the other. Do not save the lens if CODE V asks. For A3, measure the seconds until `A3 DONE`.

```text
VER
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\p2_finite.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\A1_old_lens.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\A3_speed.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\toy_lens.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\A2_toy.seq";GO
```

Expected on the screen: version 2024.03 SR1, then `A1 DONE`, `A3 DONE`, and `A2 DONE. Roll test, sensor x:` with one number.

If a macro stops with a message, type `OUT Y` first, and write the message down. Two forms are new, so they have a ready correction. The PowerShell line for each case is in `RUN_LIST.txt`. It also corrects the files of Part C.

- **CODE V rejects `Z1` in `A2_toy.seq`:** use the line that deletes every `Z1`. Then type the last two lines again.
- **CODE V rejects `(z r1 f1 z5 s4)` in `A3_speed.seq`:** use the line that removes the depth `z`. Then type the lines from `p2_finite.seq` again, without A1.

### 1.3 Read the result

| File | Columns | Pass |
|---|---|---|
| `A1_old_lens.txt`, 6 rows | ADE, BDE, zoom (1 = P1, 5 = P2), error code, sensor x, sensor y | Error code 0 in every row. In the first two rows, sensor y is 0.11023 mm in size, with opposite signs ([stored value](distortion_tracking/HANDOFF.md#L3)) |
| `A3_speed.txt`, 1 row | error code, front hit x, y, z | Error code 0. LINUX checks the depth z |
| `A2_toy.txt`, 10 rows | object distance, `p` (x, y), error code, pupil hit (x, y), focus-plane point (x, y), sensor point (x, y), **difference from the formula of 2.4 (x, y)** | Error code 0. Pupil hit = `p` within 1e-6 mm. **The last two numbers are smaller than 1e-6 mm in every row**, without their sign |
| `A2_roll.txt`, 2 rows | error code, sensor x, sensor y | Error code 0. Both rows agree within 1e-6 mm (the start point does not change the ray). Write down the sign of sensor x |

- **Sensor x positive:** CODE V has the roll sign of our code. Part C uses the folder `lens_plus`. **Negative:** CODE V has the opposite sign (4.3). Part C uses `lens_minus`.
- **Seconds of A3:** Part C takes about 12 times as long, or a little more (5.3).
- **Only the rows with `p` = 0 pass:** the lens module is not set for this magnification. Find the command for the reduction ratio of a lens module in the CODE V manual (possibly `MRD`). Add it below `MFL 50.0` with the value 0.8 (= 90/112.5). Run the last two lines again. If this does not help, go on. The plan also works without the module (4.4).
- **Any other failure:** stop there. Bring back the files and your notes. The main session finds the cause.

### 1.4 Optional checks

The plan does not need Python or COM on CODEV. These checks only show if later work can be easier. Close CODE V first. If `py` is not found, use `python` without `-3`.

```powershell
py -3 -c "import numpy; print(numpy.__version__)"
py -3 -c "import time, pythoncom, win32com.client as w; pythoncom.CoInitialize(); cv = w.DispatchEx('CodeV.Application'); cv.StartCodeV(); time.sleep(20); print(cv.Command('VER')); cv.StopCodeV()"
```

First line prints a version: you can see PASS or FAIL on the spot in Part C. Second line prints the CODE V version: COM works, and a script can type the lines for you. An error is not a problem.

### 1.5 Bring back

Write `C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out\A_notes.txt` by hand: CODE V version, sign of the roll test, seconds of A3, Python yes or no, COM yes or no, every changed line with its reason, and the module command if you needed one. If you changed a `.seq` file, copy it to `C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out` too. Include A1_old_lens.seq, A2_toy.seq, and A3_speed.seq in the return, and record the fp_staging output-path change in A_notes.txt.

Then go on with step 2 of 6.2. One zip at the end holds both parts. Only if you stop after Part A, make the zip now:

```powershell
Compress-Archive C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\partA_return.zip -Force
```

## 2. Rays through the pupil

### 2.1 What is known (checked in files on 2026-12-29)

| Fact | Source |
|---|---|
| The code traces one ray backward from the pupil centre to the LED. Sensor position = `S` × slope, with `S = -magnification × distance` | [optics.cpp](distortion_tracking/native/src/optics.cpp#L228), [line 426](distortion_tracking/native/src/optics.cpp#L426) |
| CODE V has checked only chief rays of an older rig. Largest difference: 0.00304 nm. No CODE V run of the current PMMA rig, or of a ray away from the pupil centre, was found | [distortion_tracking/HANDOFF.md](distortion_tracking/HANDOFF.md#L34) |
| The XIMEA camera has a roll of −0.46°. All stored lens files have `CDE` = 0. So CODE V has never tested the sign of this angle | [joint.json](runs/a_xtrans_sqwave/out_cal_x11_13_shape/joint_fit/on_rig_free/joint.json), [Lens](distortion_tracking/Lens) |
| The test for blocked P2 rays leaves out the first front hit in `optics.cpp` and `shape_trace.py`. `trace()` tests all three hits | [forward_model_sensitivity.py](runs/a_xtrans_sqwave/leak_review/forward_model_sensitivity.py) |
| The reader uses only the horizontal pixel. XIMEA P1 and P2 act with opposite signs, 5 to 7′ per px. So the difference between the P1 shift and the P2 shift matters most | [RECORD line 1107](RECORD.md#L1107) |
| The reader takes only the Gaussian fit. The centre of mass is only the start value of this fit | [gauss_spot.py](runs/a_resolution_sqwave/gauss_spot.py) |

### 2.2 What stored results already say about the hypothesis

| Evidence | Speaks |
|---|---|
| Run 4, before the lens was refocused: the curved X error of P1 − P2 was 2.9′ with a 7 × 7 px fit window for P2 and 4.4′ with 29 × 29 px. In runs 2, 4 and 6 this error followed the lopsided part of the P2 spot, r −0.92 to −0.96 ([report](archive_20261219/sqwave_dead_scripts_and_plans/REPORT_XIMEA_WING.md)) | for (b) |
| The P2 error pattern of that time disappeared after the refocus ([RECORD line 1413](RECORD.md#L1413)) | old data cannot decide |
| All four rescans, focus as now: with a fit window 2 px smaller on each side, the step of the XIMEA position between two X stops changes by 0.001 px or less at +2, +1 and −1°, and by up to 0.004 px (P2) at −2°. With 7′ per px this is below 0.03′ ([log](runs/a_xtrans_sqwave/out_std1/log_live_replay.txt)) | against (b) |
| Older spot simulation: X ±0.4 mm changes the focus by only ±0.05 wave (same report as above; its script is not stored) | against both, on a smooth eye |

This does not settle the question. The window test used one kind of fit and a small change of the window. It did not compare with the chief ray. No full ray bundle of the current rig exists.

### 2.3 Frames and one pupil ray

All numbers come from `input/rig.json`. Units are mm and degrees.

- **Bench frame:** z points into the eye. LEDs and the pupil have negative z.
- **Eye pose:** `q = c + Ry(A)·(v − T − c)`, with `c = (e_lat, 0, pivot)` and `T = t0 + X·uX`. `v` is a point in the bench frame, `q` is the same point in the eye frame. `Ry` is a right-handed rotation. `X` is the registered X. `t0` is the `x11_13` entry of `joint.json`.
- **Eye:** front surface at z = 0 with `x² + y² + (1+K)z² − 2Rz = 0`. Rear surface at z = 0.55, R 4.14, K 0. Index 1.484978.
- **Camera frame:** origin at the fitted stop `C`. The axes `cam_x`, `cam_y`, `cam_z` are the columns of `M = Rx(−ade)·Ry(−bde)·Rz(−cde)`. `cam_z` points from the pupil to the eye.
- **Ray:** it starts at `C + p_x·cam_x + p_y·cam_y` with the direction `M·(s_x, s_y, 1)`. P1: reflect at the front. P2: refract at the front, reflect at the rear, refract at the front. It must end at the LED centre. Newton's method finds `s`, starting from the chief ray, until the miss is below 1e-12 mm.

### 2.4 Position on the sensor

`xy = S × (s + p/Df)` and `px = xy/0.0055 + CEN − OFF`

An ideal camera images its focus plane without error. The ray crosses that plane at `Q = p + Df·s`. The image of `Q` is `(S/Df)·Q`, which is the formula above. So it holds for every camera with a perfect focus plane. With `p = 0` it is the formula in use now. **Part A tests this formula in CODE V.**

### 2.5 Camera: what is fixed and what is a case

- `C`, `M` and `S` come from the current fit and stay fixed.
- **Pupil plane:** `C` is the projection centre, so it is the centre of the entrance pupil. The pupil disk is perpendicular to `cam_z`. Its radius is `a = 50/(2·14)` mm (f/14).
- **Focus:** the focus distance at the recorded settings is **not known** ([RECORD line 1824](RECORD.md#L1824)). So it is a case:

| Focus case | `Df` |
|---|---|
| `apex` | `f(1 + 1/mag)` with f = 50 mm. This is the fitted distance `D` (rig code) |
| `canon` | `(f − δ)/(1 − f/abs(S))` with f = 51.57 mm and `δ = 28.72 − 25.46` mm, from the recorded Canon data ([RECORD line 1897](RECORD.md#L1897)) |
| `P1`, `P2` | Depth of the P1 or P2 image at A 0, X 0: the distance along `cam_z` where the bundle has its smallest horizontal width |
| `width` | The pairs of `Df` and blur for which the simulated spot widths agree with the real ones, with the known light source (3.3). **The verdict uses this case.** Result: `Df` 109.0 to 110.5 mm, best 109.5 mm (`final_widths.json`) |
| `allowed` | Every `Df` at which the simulated spot is not too wide at any of the 56 X stops (3.3). It gives the upper limit for a smooth eye (R1). Result: 109.0 to 111.0 mm |

**What depends on the focus:** FLUX, COM, FIT, the spot width, and a partly blocked pupil. **What does not:** CHIEF, and AREA if all rays pass. The names are defined in 3.1. **Never choose `Df`, `a`, the blur, the source or the weights from the gaze error.**

### 2.6 Pupil points

- **Dense set, for all spot diagrams and results:** a square grid with step `a/20` inside the disk, about 1250 rays per spot. Every point has the same pupil area.
- **Convergence:** repeat with step `a/40` (about 5000 rays) in Python. AREA, FLUX and FIT may change by 0.001 px or less, the widths by 0.2 % or less. If not, halve the step again for all results.
- **Ring set, as a separate check:** the centre and five rings of twelve (61 points), Gauss-Legendre points in `u = r²/a²`, equal angles. AREA and FLUX must agree with the dense set within 0.001 px.

### 2.7 Weight, blocked and failed rays

- **Light of a ray:** pupil area × `cos³θ` × `abs(det(∂t/∂p))`, for a small source with even radiation. `t` is the launch slope at the source in the bench frame and `θ` is its angle to the bench z axis. Get `∂t/∂p` from a cubic polynomial fit of `t(p)`.
- **The source is a fibre tip** (user, 2026-12-29): core 0.400 mm, NA 0.39. It sends light into a cone of ±23°. CHIEF and AREA do not depend on this. FLUX and the image do. But the camera pupil takes only about 0.3° (P1) and 0.1° (P2) of the cone, so the light is nearly even there, and the weight above stays. The exception is the edge of the cone, where the light falls fast. The used rays leave the tips at about 19° (P1) and 24° (P2) from the bench z axis (launch slopes in `spots_python/`). So it is important where the tips point (question 2). The check `slope` (3.3) gives an upper value for the effect.
- **Blocked:** the hit radius is larger than the clear radius at the first front hit (`front1`), the rear hit (`rear`) or the second front hit (`front2`). Use 4.10 mm. If a ray is blocked, repeat with 4.50 mm, because the real clear radius is an open question ([RECORD line 2201](RECORD.md#L2201)).
- **Two ways to count (R1).** Python counts the hits from the pupil. CODE V counts them from the LED. So for P2, `front1` in Python is surface `FRONT2` in CODE V (4.2), and `front2` is `FRONT1`. `fp_compare_codev.py` must exchange them.
- **Failed:** no solution exists. Never mix the two. Save one status per ray: `ok`, `front1`, `rear`, `front2`, `failed`.

### 2.8 Not in the model

The colour pupil, surface waves, scratch, cover glass, lens errors, changes of the reflection loss across the pupil, and a new rig fit.

## 3. From the rays to the fitted position

### 3.1 Five positions

| Name | Meaning |
|---|---|
| **CHIEF** | The ray through the pupil centre. The model in use |
| **AREA** | Mean of all rays, the same weight for every pupil point |
| **FLUX** | Mean of all rays, weighted with their light. This is the true centroid |
| **COM** | Centre of mass of the simulated image: light above 30 % of the peak in the fit window |
| **FIT** | Gaussian-fit centre of the simulated image, with the code of the real data |

- **(a) Ray trace = FLUX − CHIEF. (b) Localisation = FIT − FLUX. Total = FIT − CHIEF.**
- Report AREA, FLUX, COM and FIT side by side, as differences from CHIEF, against X and A, for P1 and P2, in px.
- A constant offset does not make an X leak. So the score is the part that changes with X: subtract the mean over the X stops of each recording.

### 3.2 The spot image

**Diffraction is now a fixed part of the plan.** The true centroid does not need it: the centroid of a diffraction image is FLUX ([Mahajan 1985](https://opg.optica.org/abstract.cfm?URI=josaa-2-6-833)). But the fitted centre depends on the shape of the spot. XIMEA works with an effective f-number of about 25.7 ([RECORD line 1110](RECORD.md#L1110)), so diffraction is expected to be a large part of the width.

1. **One LED point, one wavelength:** `I(x) = abs( Σ √w · exp(i·k·(L − dist(Q(x), P))) )²`, summed over all pupil points `P`. `w` is the light of the ray, `L` its path from the LED to `P` (in glass: length × index), `k = 2π/λ`. `√w` is right only for points of equal pupil area (the dense set). Other sets need area × √(light per area) (R1). `Q(x)` is the point of the focus plane that the lens images on the sensor point `x`. In the camera frame it is `(x·Df/S, y·Df/S, Df)`.
2. **Source size:** spread this image over the image of the source: a round, evenly bright disk of 0.400 mm (filter `2·J1(q)/q`, as in `fp_final.py`). Trace the source edges as `image_shape()` does in [shape_trace.py](runs/a_xtrans_sqwave/leak_review/shape_trace.py#L299).
3. **Pixels:** average over each pixel. Put the spot at the measured place inside the pixel, for each X stop and each gaze level. The model position alone can be wrong by about 1 px. All five positions move together, so their differences stay correct. This step is necessary: the fit window moves in whole pixels, so the fitted centre of a spot that is not a perfect Gaussian depends on its place inside the pixel (R1).
4. **Camera:** scale to the stored brightness and background. The bias comes from an image without noise and without rounding. Copies with noise, rounded to 8 bit, are only necessary if somebody needs the scatter.

### 3.3 Inputs of the image: supported or assumed

| Input | Value | Support |
|---|---|---|
| Aperture setting | f/14 | Recorded in `config.json`. True pupil size not measured. Check `a` ± 5 % |
| Iris shape | round | Assumed. The archived report names a 7-blade iris. Check a 7-sided pupil |
| Wavelength | 850 nm, 30 nm wide (FWHM) | [Datasheet M850F3](reference/mtn022843-s01.pdf). Check with 830 + 850 + 870 nm: no effect |
| Pixel | 5.5 µm | Recorded. Even sensitivity over the pixel is assumed |
| Noise | variance 0.23 + 0.0152 (P1) or 0.0126 (P2) × counts above the dark level 8 | Measured, run 14 ([log](runs/a_xtrans_sqwave/out_std1/log_photon.txt)) |
| Brightness, background | `amp`, `bg` of the stored fits | Measured |
| **Focus distance** | cases of 2.5 | **Not recorded** (question 1). The real widths leave about 109 to 111 mm |
| **Light source** | round, 0.400 mm, evenly bright, the same for both spots. **Fixed, never fitted** | User: Thorlabs M850F3 with a 400 µm, 0.39 NA cable. A bare tip is assumed (question 2) |
| Wide halo | measured, added to every image | Outside 5 px: 29 to 32 % of the P1 light, 18 to 32 % of the P2 light (`stops.csv`). For P1 most of this is the spot itself, because 5 px is only about 1.5 σ |

- **Width test.** Two free numbers: `Df` in steps of 0.5 mm, and one round blur, σ 0 to 1.5 px, the same for both spots. The blur stands for the true f-number, the lens and the pixels. Keep the pairs for which `σx` and `σy` of both spots agree with the real means within 5 %. These pairs are the case `width`. The real means are 3.04 × 3.35 px (P1) and 2.21 × 2.21 px (P2) ([log](runs/a_xtrans_sqwave/out_std1/log_noise_step1.txt#L1)). So two free numbers meet four widths. **Result:** four pairs, `Df` 109.0, 109.5, 110.0 and 110.5 mm, all with a blur of 1.25 px. Best: 109.5 mm, largest difference 2.1 % (`final_widths.json`). A 200 µm core does not fit (`round.json`).
- **Upper limit for a smooth eye (case `allowed`).** More blur can only make a spot wider. So exclude each `Df` at which the simulated spot, with the known source, the halo and no blur, is more than 5 % too wide at one or more of the 56 X stops. **Use all stops, not the means of the rescans (R1).** Nothing shows a change of focus between the recordings: `run32 +1` and `rescan +1` see the same place on the eye, and their widths agree within 0.3 % (`stops.csv`). **Result:** 109.0 to 111.0 mm. At 108.5 and 111.5 mm the spot is 9.8 and 9.5 % too wide (`final_widths.json`).
- **Halo (R1):** the real even part replaces the simulated one far from the centre: weight 0 inside 2 σ of the real spot, weight 1 outside 3 σ, smooth between them. An earlier hard edge at 5 px was an error in the plan.
- **The last image run is done, once, in this order:** halo edge and control 13; width test; freeze (5.4); gaze for the accepted pairs, for every allowed `Df` without blur, and for one step of 0.5 mm on each side for information; direct test with the new standard error (9.2). The old square sources are withdrawn. The four named focus cases were not repeated, because they lie inside the range.
- **Checks, one at a time,** at the best pair, only for `rescan +1` and `run25 -3`: without the halo, and `slope`. If a check changes the size of the total by more than 0.01′, use it in all results. **Result:** 0.0005′ or less (`out_final/verdict.json`). Pupil ± 5 %, a 7-sided pupil and three wavelengths: 0.003′ or less (`out_verdict/verdict.json`).
- **Check `slope`, for uneven light from the fibre:** fit a straight line to `ln(amp·σx·σy)` of the real spot (`stops.csv`) against the horizontal launch slope of the chief ray, over the X stops of the same recording. Its gradient is `g`. Multiply the light of each ray by `1 + g × (its horizontal launch slope − that of the chief ray)`. The peak of P1 rises by 10 to 26 % from the lowest to the highest X stop in every recording. The check counts all of this as uneven light, so it gives an upper value.

### 3.4 The same fit as the real data

Import `quick_peak()` and `fit_one(img, x, y, "ximea", "dim" or "p2")` from [gauss_track.py](runs/a_xtrans_sqwave/gauss_track.py#L142). They call `fit_spot()` in [gauss_spot.py](runs/a_resolution_sqwave/gauss_spot.py). Do not copy or change them. Settings: rotated 2D Gaussian with constant background, equal weight for all pixels, window 21 × 21 px for P1 and 15 × 15 px for P2, pixels of 250 counts or more excluded.

### 3.5 The part that is already hidden in the rig

The rig was fitted to Gaussian-fit positions of four calibration sessions with the chief-ray model ([fit](runs/a_xtrans_sqwave/leak_review/led_free_refit.py), [residuals](runs/a_xtrans_sqwave/leak_review/led_from_bright_fit.py)). It has 33 free numbers: 24 for rig and eye, and 3 positions for each of three sessions. So a smooth difference between FIT and CHIEF is probably hidden in these numbers already. If we add the full shift to the fixed rig, we count this part twice.

`fp_absorb.py` estimates the hidden part. It does not change the rig and does not use real spot positions:

1. Calculate the shift `b` (XIMEA; colour and bright P1 = 0) at the poses of the rig fit. Use a grid with 1° and 0.5 mm steps, put each spot on a pixel centre, and interpolate. The pixel centre stays (R1): the fit has 1302 poses, so the place inside the pixel averages out, and 33 smooth numbers cannot copy it. Use the clear radius 4.50 mm here, as the stored fit does.
2. Put `b` into the complete residual vector of the fit, in the place of the measured positions: same weights, same P1 − P2 group terms, same pull on R1. Calculate `J`, the change of this vector with the 33 numbers, at the stored rig.
3. A new fit would move the numbers by `d = J⁺·b`. This moves **all four spots** (R1). So at a test pose, `b − J_test·d` is left for XIMEA, and `−J_test·d` for colour.

Give every result twice: **`raw`** (nothing hidden) and **`left`** (hidden part removed). **The verdict uses `left`.** Do the same for (a) and (b) alone.

## 4. The same rig in CODE V

### 4.1 Independence

| CODE V gets | CODE V must compute itself | CODE V must never get |
|---|---|---|
| LED, pupil and eye numbers, camera axes, pose list, pupil points, `Df`, `S` | Ray aiming, eye pose, all surface hits, refraction, reflection, the points in the pupil plane and the focus plane, the sensor point through its own lens | Slopes, hits, sensor positions or weights from Python |

CODE V traces forward from the LED. Python traces backward from the pupil. `cv_make_files.py` writes the CODE V files only from the rig, the poses and the pupil points. It must not import `fp_trace.py` or read `expected/`. The reviewer checks this at R1.

### 4.2 Surfaces

Two lens files, `x_P1.seq` and `x_P2.seq`, without zooms or pick-ups, with one field (`XOB 0`, `YOB 0`). Both have the same surface numbers.

| No. | Label | Shape and medium | Thickness after it | Decentre and tilt |
|---|---|---|---|---|
| 0 | (LED) | object on axis | `−z_LED` | |
| 1 | `BDEC` | plane | 0 | `XDE −x_LED`, `YDE −y_LED` |
| 2 | `BENCH` | plane, z = 0 of the bench | `T_z + pivot` | |
| 3 | `RC` | plane, turning point | `−pivot` | `XDE T_x + e_lat`, `YDE T_y`, `BDE A` |
| 4 | `APEX` | plane | 0 | `XDE −e_lat` |
| 5 | `FRONT1` | R1, K1. P1: `REFL`. P2: glass | P1: 0. P2: 0.55 | |
| 6 | `REAR` | P1: plane, air. P2: R 4.14, K 0, `REFL` | P1: 0. P2: −0.55 | |
| 7 | `FRONT2` | P1: plane, air. P2: R1, K1, air | 0 | |
| 8 | `BENCH2` | plane | `C_z` | `RET S2` |
| 9 | `CDEC` | plane | 0 | `XDE C_x`, `YDE C_y`; `ADE BDE CDE` = camera |
| 10 | `CAM` | plane, axes of the camera | 0 | |
| 11 | `PUP` | plane, `STO` | 0 | `XDE p_x`, `YDE p_y` |
| 12 | `CAM2` | plane | `+Df` | `RET S10` |
| 13 | `FOC` | plane, focus plane | `−Df` | |
| 14 | `LENS` | lens module, front | 0 | |
| 15 | `LENSR` | lens module, rear | `S` (the fitted scale) | |
| 16 | `SI` | sensor | | |

- The macro sets each pose with `THI S2`, `XDE`, `YDE` and `BDE S"RC"`, and each pupil point with `XDE` and `YDE S"PUP"`. Then it traces `RSI R1`. CODE V aims this ray at the centre of `PUP`. The lens and the sensor do not move. For the dense set the macro makes the grid itself, with two loops.
- **Start points.** The aiming starts from the crossing point of CODE V's own last ray at surface 1 (`CRA`), as in the stored macros. The miss at the centre of `PUP` must be ≤ 1e-6 mm.
- **Wrong solutions (R1).** CODE V's own first aim can end on a second solution outside the aperture. This happened with two P2 rays of the older rig ([MODEL_P1_P2.md](distortion_tracking/MODEL_P1_P2.md#L46)). So each macro starts at A 0, X 0 (the stored jobs also start at A 0) and follows the ray from there. It accepts a chief ray only if CODE V's own hits on the eye lie inside 4.10 mm. If not, it takes the next start point. The true hits lie inside 3.9 mm (P1) and 2.4 mm (P2) at all poses except ±40° (`expected/`).
- **Read-out (R1).** Read all values of a ray before `DEL CRA`, as the stored 187,272-ray macro does.
- Give the glass a private name such as `'EYE1'` in the `PRV` block (850 nm, 1.484978). CODE V can have its own entry with the name PMMA.
- **From CODE V points only:** `CAM2` gives `p`. `(FOC − CAM2)/Df` gives the slope `s`. `(BENCH − LED)/(−z_LED)` in x and y gives the launch slope `t`, and with it the weight. The hit points (x, y, z) give the path length `L`.
- **Focus cases:** the focus changes only the last straight part of the ray. One trace per pupil point gives the sensor points of all focus cases, from CODE V's own `CAM2` and `FOC`. G5 checks this step with moved focus planes.

### 4.3 Sign of the camera roll

Our code uses `Rx(−ADE)·Ry(−BDE)·Rz(−CDE)`. A public patent text with the same labels (US 6,984,044) describes `ADE` and `BDE` as left-handed but `CDE` as right-handed. The roll test of Part A decides: sensor x positive means `CDE = cde`, negative means `CDE = −cde`. Gate G2 then checks the complete camera matrix `M`.

### 4.4 Lens module

- `MFL = −f_m`, `MBF = −f_m`, with `1/f_m = 1/Df + 1/abs(S)`. The stored law for the chief ray is `thickness + MFL − MBF` ([source](distortion_tracking/Script/p1_finite_analytic_calibration.py#L199)), which gives `S`. The signs are negative because the light goes toward −z.
- The module must be perfect at the working magnification. Part A shows if it needs an extra command for this.
- **If the module fails in Part A or at G4a:** use the `FOC` point times `S/Df` as the sensor position. CODE V still traces the complete eye path. Write "lens not checked by CODE V" in the report.

### 4.5 Mirror test lens

`mirror_x.seq` tests the camera without the eye. In place of surfaces 3 to 7, it has one plane mirror at bench z = −5 mm and four dummy planes. An object at `(V_x, V_y, −10 − V_z)` then has its mirror image at `V`. This image is a perfect point at a known place. The correct answer needs only vector algebra: `V_cam = Mᵀ(V − C)` and `s = (V_cam,xy − p)/V_cam,z`.

- **Frame points (G2):** `V` = (0,0,0), (3,0,0), (0,3,0), (0,0,4), with `p` = 0 and ±1 mm in x and y.
- **Focus points (G4a):** `V` in the focus plane, on axis and 3 mm off axis along `±cam_x` and `±cam_y`, with the ring set. These places come from `rig.json` only, not from a Python trace.

## 5. Part B: LINUX

New files go only into `FP/`. Use `~/.pyenv/versions/venv/bin/python`. All scripts refuse to overwrite an output, save the command, versions and input hashes in a JSON file, and stop with an error if a check fails.

### 5.1 B1: test the localisation with real images (no CODE V, no simulation)

`fp_real_spots.py`. It answers: does the measured position depend on the way we locate the spot, and does this change with X?

- **Images:** the XIMEA images behind the eight recordings in `motion_inputs.pkl["score"]`, X within ±0.42 mm: `rescan +2, +1, -1, -2` (PNG files, six images per pose) and `run24 +1`, `run25 -3`, `run32 +1`, `run33 -3` (saved 48 × 48 px windows). Leave out block `b00_sqwave` of run 32. Control: the standard fit gives the stored positions within 1e-5 px.
- **Five ways to locate a spot, in every image:** FIT (3.4); FIT with a small window (P1 13 × 13, P2 9 × 9 px); FIT with a large window (P1 29 × 29, P2 23 × 23 px); COM above 30 % of the peak; COM of all light above the background. Both COM are for information only (R1). The 30 % threshold makes its own change of 0.03 to 0.15′, also on a perfect spot (`com_check.json`). COM of all light also moves with wide stray light. COM is only a test tool here, not a new reader.
- **Score:** the change of (method − FIT) with X, in px, and in arcmin through the inverse of 9.1 with the colour spots unchanged. Take out the noise part, from the scatter between images.
- **First answer, before CODE V:** if the two other windows stay below 0.05′ in all seven deciding recordings, (b) is unlikely. **Result: the large window passes in all seven, the small window in six. `run25 -3` has 0.089′.** So (b) stays open.
- **Spot shape at each X stop, from the mean image:** `σx`, `σy`, lopsided part (odd part of the horizontal profile, 4 to 8 px from the centre, in % of the peak), light outside 5 px.
- **Ceiling:** fit a quadratic in X to the real X pattern (real − pinhole). On a smooth eye, the shift from (a) and (b) changes smoothly over 0.8 mm. So the part that the quadratic cannot follow does not come from them (only the error from the position inside the pixel is not smooth; control 12 gives its size). This gives the largest share that the hypothesis can explain on a smooth eye. `run32` and `run33` have only three stops in this range, so they have no ceiling. Check later that a quadratic follows the simulated total within 0.01 px.

### 5.2 Scripts, in run order

Only the row marked **A** needs the results of Part A. The package works for both roll signs (R1).

| Script | Input → output | Must check |
|---|---|---|
| `fp_real_spots.py` | 5.1 → `real_spots.npz`, `real_test.json`, figure | Stored positions repeated |
| `fp_export_rig.py` | `joint.json` (through `shape_trace.Rig`), `motion_inputs.pkl` → `rig.json`, `poses.csv`, pupil points | Hashes of appendix B. A rig built again from `rig.json` equals `Rig` within 1e-12. XIMEA and eye numbers only |
| `fp_trace.py` | Module, numpy only: spot, poses, `p`, `Df`, one clear radius per crossing → status, hits, `s`, `t`, path length, focus point, sensor point | Write it in the bench frame, like `led_miss()` in [check_forward_model.py](runs/a_xtrans_sqwave/leak_review/check_forward_model.py). Use curvature 1/R, so a plane mirror is 1/R = 0 |
| `fp_image.py` | Module: rays → weights, image, five positions | 3.1 to 3.4 |
| `fp_controls.py` | → `expected/*.csv`, `controls.json` | Controls of 5.4 |
| `fp_spots.py` | All poses `stops`, all cases → `spots_python/*.npz` with **every ray** (`p`, status, sensor x and y for each focus case, weight, path length), `positions.csv`, spot diagram plots | Convergence of 2.6 |
| `fp_final.py` | Real widths → accepted pairs and allowed focus, `final_widths.json`. Then the frozen shifts at the 56 stops and at the poses of the rig fit → `final_shifts.npz`, `final_shifts.json` | 3.2, 3.3, freeze rule of 5.4. Widths only, never the gaze. It replaces `fp_widths.py`, `fp_round.py` and `fp_shift.py`, which stay as a record |
| `fp_absorb.py` | 3.5 → `raw` and `left` shifts | Rebuilt residuals give the stored cost 14244 ([log](runs/a_xtrans_sqwave/out_cal_x11_13_shape/joint_fit/simple/log_led_free.txt#L2)) within 0.1 %. A planted shift made only from rig numbers leaves 0 within 1e-6 px. Run it as its own process: `led_from_bright_fit.py` changes settings of `shape_trace.py` when it is imported |
| `fp_final_verdict.py` | Section 9 → `out_final/` | It replaces `fp_verdict.py` |
| `cv_make_files.py` | Rig, poses, pupil points → three lens files for each roll sign (`lens_plus`, `lens_minus`), five macros, `RUN_LIST.txt` | Only commands of appendix A. At most 25 numbers per output line. The generator uses the release package path. The two lens folders differ only in the sign of `CDE`. Start points of the chief ray: 4.2 |
| `cv_dryrun.py`, `cv_dryrun_negative.py` | Stand-in for CODE V on LINUX: it runs the lens files and macros as text → same output files | All gates pass for both roll signs. All planted errors are found. This proves the text, not CODE V |
| `fp_package.py` | → `fp_package_v1.zip` | Only the files of 6.1, with `MANIFEST.sha256` |
| `fp_compare_codev.py --part A`, `--part C` **A** | Files from CODEV → `GATES_A.json`, `GATES.json` | Section 7. Still to add on LINUX: the last check of G1, and the two LINUX points of G7 |

### 5.3 Poses

- **`stops`:** every X stop of the eight recordings inside ±0.42 mm, one pose per stop (mean registered A and X), dense set. 56 poses. Only Python does them.
- **`grid`:** A = −4, −3, −2, −1, 0, +1, +2° at X = −1.5, −1.0, −0.4, 0, +0.4, +1.0 mm, ring set.
- **`focus`:** lowest, middle and highest stop of `rescan +1` and `run25 -3` (six poses). Ring set with the focus plane at `D − 5`, `D`, `D + 5` mm. **CODE V makes its full spot diagrams (dense set) only at these six poses (R1).** **`far`:** A = ±40° (simulation only), for failed rays.
- **Size of Part C:** about 23,000 rays for both spots. The stored CODE V job had 187,272 rays.

### 5.4 Controls (gate G0)

| No. | Control | Limit |
|---|---|---|
| 1 | Zero pupil radius equals the native code and `trace()` | 1e-9 px (stored agreement: 3.06e-11 px) |
| 2 | Off-centre ray equals `shape_trace.py` with its stop moved by `p`, plus `S·p/Df` | 1e-9 px |
| 3 | Mirror test. In focus: zero width. Out of focus: RMS radius `abs(S)·(a/√2)·abs(1/Df − 1/V_cam,z)`, ring set | 1e-10 mm; 1e-9 relative |
| 4 | Symmetric test rig (LED and camera in the x–z plane, no roll): no vertical shift | 1e-10 mm |
| 5 | Shift of AREA at `a` divided by the shift at `a/2`, ring set | 4 within 1 % |
| 6 | AREA does not change with `Df` when all rays pass | 1e-10 mm |
| 7 | A forward ray from the LED hits the start point in the pupil | 1e-9 mm |
| 8 | Image of an in-focus mirror point on a pixel centre, round pupil, even light: first dark ring at radius `1.22·λ·abs(S)/(2a)`; FIT at the chief ray | 0.5 %; 0.001 px |
| 9 | Signs in the image: only a small part of the pupil (radius `a/5` around `p = (a/2, 0)`), point 5 mm out of focus. The image centre is at the ray position of 2.4 | 0.05 px |
| 10 | Half the step inside the pixel, and half the pupil step, at every focus distance that the real widths allow (3.3) (R1) | FIT changes by 0.001 px or less |
| 11 | Zero-radius gaze round trip. Gaze effect if both XIMEA spots are wrong by 1 nm, in the directions that add up | 1e-5′; 0.005′ |
| 12 | FIT error against the position inside the pixel: move the simulated P1 and P2 spots by 0 to 1 px in steps of 0.1 px. Do this for every case of the last image run, with its source, blur and halo (R1) | No limit. Result: 0.0008 px or less in all accepted and allowed cases (`final_shifts.json`) |
| 13 | Round source (R1): the image from the filter against the sum of the images of 61 single source points. Use the ring set, scaled to the core radius, and trace each point. Best pair, lowest and highest stop of `run25 -3`, P1 and P2 | The change of FIT from the lowest to the highest stop agrees within 0.002 px (about 0.01′). Result: 0.0003 px |

The script also prints the smallest distance to the 4.10 mm edge. **Stop R1** has two parts:

- **LINUX part: done on 2026-12-29** (section 13). It covers the code, the controls, B1, the last image run and the result on a smooth eye.
- **CODE V part: done on 2026-12-29.** Opus read the lens files, the macros and the comparison as text. The user gets the package when the corrections of 13.4 are in and the dry run passes again.

**Freeze rule.** Before the gaze is calculated, save in the output: the hashes of all code and inputs, the light source, the halo rule, the accepted pairs, the measured places inside the pixel, the list of cases, and all limits with the rule for the standard error (9.2). After that, change nothing. If somebody finds an error, stop and ask the reviewer before a new gaze run. A correction is allowed only if the model broke a rule that was written before. Then show both versions side by side. Mark each result "not validated by CODE V".

The limits of section 9 are fixed and do not change. Two rules were corrected after the first gaze result was seen: the unit of the standard error, and the wording of the direct test (9.2). Section 13.2 gives the reasons.

## 6. Part C: do this on the CODE V machine, with the package

CODE V alone is enough. You do not need Python, COM or a compiler.

### 6.1 The package

| Folder | Files |
|---|---|
| top | This plan; `RUN_LIST.txt` (all lines to type, the expected number of rays per macro, the two PowerShell corrections of 1.2); `MANIFEST.sha256`. For Part A: `p2_finite.seq`, `A1_old_lens.seq`, `A3_speed.seq`, `toy_lens.seq`, `A2_toy.seq` |
| `lens_plus\`, `lens_minus\` | `mirror_x.seq`, `x_P1.seq`, `x_P2.seq`, one set for each roll sign |
| `run\` | `C1_mirror.seq`, `C2_rays_P1.seq`, `C3_rays_P2.seq`, `C4_spots_P1.seq`, `C5_spots_P2.seq` |
| `input\`, `expected\`, `code\` | `rig.json`, `poses.csv`, pupil points; expected values; `fp_compare_codev.py` (only for step 6) |

### 6.2 Steps

1. **Check the staged copy** in PowerShell before any syntax corrections. A successful check prints only the hash confirmation.

```powershell
Set-Location -LiteralPath 'C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging'
$entries = @(Get-Content -LiteralPath MANIFEST.local.sha256 -ErrorAction Stop)
if ($entries.Count -ne 29) { throw "Expected 29 manifest entries" }
$bad = @($entries | ForEach-Object {
    $hash,$file = $_ -split '  ',2
    if (!(Test-Path -LiteralPath $file -PathType Leaf) -or (Get-FileHash -LiteralPath $file).Hash -ne $hash) { $file }
})
if ($bad.Count) { throw ("Hash mismatch or missing file: " + ($bad -join ", ")) }
if (!(Test-Path -LiteralPath out -PathType Container)) { throw "Missing out directory" }
"Local manifest verified"
```

   **Now do Part A:** 1.2 and 1.3. Then come back to step 2.

2. **Choose the lens folder** with the roll test of Part A, in PowerShell. Sensor x positive: `Copy-Item C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens_plus C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens -Recurse`. Negative: `Copy-Item C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens_minus C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens -Recurse`. If the folder `C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens` already exists, delete it first. If Part A needed a module command, do not add it here. LINUX then uses the focus-plane point (4.4).
3. **Type these eight lines in CODE V**, one after the other. Do not save the lens. The two `spots` lines are the long ones.

```text
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens\mirror_x.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\run\C1_mirror.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens\x_P1.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\run\C2_rays_P1.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\run\C4_spots_P1.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\lens\x_P2.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\run\C3_rays_P2.seq";GO
RUN "C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\run\C5_spots_P2.seq";GO
```

4. **Look at the screen.** After each `run\` line you must see `C1 DONE` (or `C2` to `C5`), the number of rays, the number of failed rays, and the largest miss in the pupil. The number of rays must be the number in `RUN_LIST.txt`. Failed rays must be 0. The poses at A = ±40° are counted separately and may fail. The miss must be ≤ 1e-6 mm. Files: one text file per macro in `out\`.
5. **If a macro stops, or if you must stop it:** write down the message. Type `OUT Y`. Type `CLO U^1` too, if CODE V accepts it (not tested). Keep the file of this macro, because finished poses are used. Go on with the next line.
6. **Optional, with Python and numpy:** `py -3 code\fp_compare_codev.py --part C`, and the same with `--part A`. It prints PASS or FAIL. Without Python, LINUX does this later.
7. **Bring back** `fp_return_v1.zip`. Write corrections in `out\C_notes.txt` first. Include all eight path-adjusted macros in out: A1_old_lens.seq, A2_toy.seq, A3_speed.seq, and the five .seq files in run. Record the fp_staging output-path change in the notes.

```powershell
Compress-Archive C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\out C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\fp_return_v1.zip -Force ; Get-FileHash C:\Users\rueijrwu\OneDrive\Project\DistortionTracking\codev_finite_pupil\fp_staging\fp_return_v1.zip
```

**Only to look at:** CODE V has its own spot diagram option (`SPO`; see the manual). It uses its own pupil points and weights, so it is not part of a gate.

**Corrections on this machine.** You may correct CODE V syntax. Copy the changed file to `out\` and write the reason in `C_notes.txt`. Do not change a number, a limit, `input\` or `expected\`. Such a change goes back to LINUX and needs a new package version. Send files as a zip, not through git, because git can change line ends and then the hashes change.

## 7. Gates

The limit for rays is **1 nm on every coordinate**, which is 1/5500 px. Control 11 converts it to gaze. The effect must be ≤ 0.005′, which is 1/10 of the 0.05′ limit in section 9. Older CODE V work reached 0.003 nm, so 1 nm is well above numerical noise. If control 11 fails, use a smaller limit than 1 nm. The result of each gate goes into `GATES.json`.

| Gate | Data | Pass |
|---|---|---|
| **G0** Python model | Part B | All controls of 5.4 |
| **G1** CODE V works | Part A | Old lens ≤ 0.1 nm against the stored `predict_p1` (view `p1y1`) and `predict_p2` (view `p2y1`), on LINUX. This still finds a wrong file or unit. A3 point on the stored surface (R 7.77, K −0.15) ≤ 1 nm, if CODE V gave the depth. Toy lens ≤ 1 nm in all ten rows. The two rows of `A2_roll.txt` agree within 1 nm. If the module cannot be set, the focus-plane point × (−90/112.5) must agree instead (4.4) |
| **G2** Camera frame | C1, frame points | `CAM2` and `FOC` ≤ 1 nm |
| **G3** Chief rays | C2, C3: `grid`. C4, C5: the six `focus` poses. `p` = 0 | `BENCH`, `FRONT1`, `CAM2`, `FOC`, `SI`, and for P2 also `REAR` and `FRONT2`, ≤ 1 nm |
| **G4a** Point in focus | C1, focus points, ring set | All rays of one point within 1 nm, at the position `S·V_cam,xy/Df` |
| **G4b** Pupil rays | C2, C3: `grid`, ring set | Every ray, same surfaces and limit as G3 |
| **G5** Focus | C2, C3: `focus` (`THI S12`, `THI S13`). Sensor position = `S/Df × FOC` | Every ray ≤ 1 nm, at all three focus planes |
| **G6** Blocked and failed rays | C2, C3. CODE V's own hit radius against 4.10 mm, 4.50 mm, and the median hit radius of one crossing at a time. `far` for failed rays | Same status for every ray. Only rays within 1 nm of an edge may differ. At A ±40° a ray that only CODE V does not find is a limit of its aiming: note it, it is no failure. No result uses these poses |
| **G7** Full spot diagrams | C4, C5: the six `focus` poses, dense set, all four named focus cases | See below |

**G7, CODE V against Python, for each spot, pose and focus case:**

- **Ray by ray:** same number of rays. Sensor x and y ≤ 1 nm. Weight ≤ 0.1 %. Path length relative to the chief ray ≤ 1 nm. **On LINUX also (R1):** the path length from the hit points of `expected/` against the `length` of `fp_trace.py`, ≤ 1 nm. The images use this `length`, and the script on CODEV does not test it.
- **As distributions:** RMS width in x and y ≤ 0.1 %. Correlation and skewness ≤ 0.001. Radius that holds 50 % and 90 % of the light ≤ 0.1 %. Largest difference between the two cumulative curves along x and along y ≤ 0.001 of the light.
- **As positions:** AREA and FLUX ≤ 1 nm. On LINUX, the same `fp_image.py` on both ray sets gives the same FIT and COM within 0.001 px.
- **Saved:** every CODE V ray (sensor x, y, weight, path length, status) in `spots_codev/*.npz`, and one plot per pose with both diagrams and their difference.

`Df` = `D` in G2 to G4. `D ± 5` mm is a test of the code, not a physical case. **Stop R2:** Opus reviews all gates. After R2 the rays are validated for A −4° to +2°, X −1.5 to +1.0 mm and f/14, not outside. CODE V proves the calculation. It does not prove that the real camera has the assumed `Df`, `a` or lens. It does not check the fit.

## 8. If a gate fails

Both sides solve the same geometry. So **a difference above the limit is an error, not physics.** The only allowed model difference is the lens module (4.4).

**Which side is wrong?** Use `shape_trace.py` with a moved stop on LINUX as the third opinion (control 2).

- `fp_trace.py` differs from `shape_trace.py`: error in Python. Correct it, repeat B2 and build a new package version.
- The two Python codes agree and CODE V differs: check the CODE V files first, line by line against table 4.2. If you find no error, stop and ask the reviewer. Both Python codes can share one wrong convention.
- Correct the cause. **Never add an offset or a scale to make the numbers agree.**

| What you see | Check first |
|---|---|
| Old lens fails at G1 | CODE V version, wrong file, wavelength |
| G2 fails | Roll sign, order of tilts, `RET`, sign of `BDEC` |
| G3: `FRONT1` wrong for both spots | Eye pose: sign of `BDE`, `T`, `e_lat`, pivot |
| G3: `BENCH` wrong for one spot | Upper and lower LED exchanged |
| G3: only P2 wrong | Index, thickness, rear radius, medium after `REAR` |
| `FOC` agrees but `SI` does not | Lens module, thickness to the sensor |
| Error grows in proportion to `p` | `Df`, `f_m`, thickness to the sensor |
| Error grows with `p²` | Module set for the wrong magnification |
| Rays agree but the distributions do not | Weights, a missing ray, order of the pupil points |
| P2 differs only at the two front hits | The names are not exchanged (2.7), or one code leaves out a front hit |

## 9. Part D: test of the hypothesis (LINUX)

### 9.1 The two-camera reader with a XIMEA pupil

The unchanged no-curve inverse, `Model(live_model_wide3.pkl)` with `F=None`, needs four spots.

| Simulation | XIMEA P1, P2 | Colour P1, P2 |
|---|---|---|
| Before (pinhole) | Stored pinhole prediction | Stored pinhole prediction |
| After, `raw` | Pinhole prediction + shift: (a), (b) or total | **Same as before** |
| After, `left` | Pinhole prediction + `b − J_test·d` | Pinhole prediction `− J_test·d` (3.5). A change of the rig moves these spots too (R1) |

The real images keep all four measured spots. So "after − before" is the effect of the XIMEA shift alone, as the two-camera reader sees it.

- Import [forward_model_real_comparison.py](runs/a_xtrans_sqwave/leak_review/forward_model_real_comparison.py) and use its `compare()`, `stop_levels()` and `score()`. From the new script, replace its `simulation` function and set its `RECORDINGS` to the eight names of 5.1. Keep the key `nominal` for the pinhole, because `compare()` checks it. Do not edit the stored file.
- The first output must repeat the stored X-pattern RMSE: 0.299′ (`rescan +1`), 0.718′ (`run25 -3`) and 0.857′ (`rescan -1`) ([RECORD line 40](RECORD.md#L40)). The other five have no stored value.
- **Second view, for information:** the same inverse with `cam="XIMEA"`. It uses no colour spot, so the missing colour pupil cannot disturb it.
- **`rescan -1` is shown but does not decide**, because of the scratch (user, [RECORD line 386](RECORD.md#L386)). The other seven recordings decide.

### 9.2 Scores and figures

- **Size:** the shift at each X stop minus its mean over the stops: RMS and largest value, in px for P1 and P2 and in arcmin through the inverse. For (a), (b) and total.
- **Match:** X-pattern RMSE and full-wave RMSE before and after, for each recording and pooled over the seven.
- **Standard error (SE), for every before/after comparison (R1):** the unit is the recording. Take the change of the mean-square X-pattern error in each of the seven recordings. SE = their standard deviation / √7. Also give the pooled gain without each recording in turn, because no result may rest on one angle. Resampled holds only show that a change is not camera noise. They see the same places on the eye before and after, so they say nothing about other places. `run32 +1` and `rescan +1` share one place, so this SE is still a little too small.
- **Simulated spot against real spot, at the same stops:** `σx`, `σy`, lopsided part, light outside 5 px, and the change of (method − FIT) with X for each method of 5.1. **The spot model is accepted** if the widths agree within 5 % (3.3) and, for the two other windows, the real and the simulated change agree within 0.05′ RMS.
- **Direct test of (b), without a spot model (R1):** read the real XIMEA spots with FIT, with the two other windows and with COM of all light. Compare each with the same pinhole prediction, colour unchanged. **Main cause:** a method lowers the pooled mean-square error by 50 % or more, and at least 6 of 7 recordings become better (as in 9.3). **Part of the cause:** it lowers it by at least 2 SE, at least 6 of 7 become better, and the gain stays at least 2 SE without the recording that gains most. **Otherwise:** a local effect. Report it, but do not call it a cause. The test is like `raw`: the rig was fitted with FIT, so a smooth part of the difference can be hidden in the rig. This is a diagnosis. It never chooses a new reader.
- **Figures:** (1) spot diagrams of CODE V and Python, for P1 and P2, at the lowest, middle and highest stop, for each focus case. (2) Real mean image, simulated image, difference. (3) AREA, FLUX, COM and FIT minus CHIEF against X, for each A. (4) The square wave before and after, with every image, the reference gaze and X. State that the rescans share one colour image between six XIMEA images.

### 9.3 Accept or reject

The limit for the size is **0.05′**: the RMS of the simulated shift in arcmin, in the worst of the seven recordings. This is about half of the camera noise of one image (0.11′, [RECORD line 73](RECORD.md#L73)) and 1/6 of the smallest pinhole error (0.299′). "Simulated" means `left`, in all cases of 2.5 that remain after the width test.

**First judge (a) alone, with the same limits.** It needs only the rays that CODE V has checked, not the spot image. If (a) is below 0.05′ in all four named focus cases, (a) is **rejected**, whatever the spot model says.

**Then judge the total on the smooth eye (R1).** If its size is below 0.05′ at every focus distance that the real widths allow (3.3), the smooth bundle and its fit are **rejected** as the cause. This is also true when the spot model is not accepted.

**Then judge the real spots.** Use the first row that fits:

| Spot model (9.2) | Simulated total | Verdict |
|---|---|---|
| Accepted | Size below 0.05′ | **Rejected.** The chief ray describes the fitted XIMEA position well enough at X ±0.4 mm. Keep the pinhole |
| Accepted | Lowers the pooled mean-square X-pattern error by 50 % or more, and at least 6 of 7 recordings become better | **Supported, main cause.** (a) and (b) get their own share |
| Accepted | Lowers it by at least 2 standard errors, and at least 6 of 7 become better | **Supported in part.** Report the share |
| Accepted | The pooled error does not fall by 2 standard errors | **Not the cause of the mismatch.** The effect has a known size. Add it to the noise-source table |
| Not accepted, because a method differs by 0.05′ or more | Any | **(b) open.** The real spot changes its shape with X in a way that a smooth eye does not. The direct test (9.2) says if (b) can be the main cause. Next: the ray bundle on the stored surface waves, in a new plan |
| Any other result. Examples: the widths do not agree; the verdict changes between the remaining focus or blur cases | Any | **(b) not decided.** Questions 1 and 2 are necessary |

- (a) and (b) can each be larger than the total and cancel each other. Then report both sizes next to the verdict.
- If the ceiling of 5.1 is below 50 %, "main cause" is not possible on a smooth eye. Report the ceiling first.

### 9.4 What this test cannot say

- **Hidden part:** a constant offset, or a smooth shift that the rig numbers can copy, is invisible here. A small `left` does not prove that the rig numbers are physically right, and does not show which number is wrong. If `raw` helps but `left` does not, this is not support, because the hidden part is counted twice.
- **Colour:** nothing about the colour pupil. The two-camera error contains it.
- **Smooth eye only:** surface waves and the scratch are not in the simulated bundle. Only the real images (5.1) contain them.
- **Range:** one eye, one focus setting, X ±0.4 mm.

**Stop R3:** Opus reviews the verdict. Then put it in HANDOFF.md and the details in RECORD.md. A new rig fit with FIT instead of CHIEF needs a new plan.

## 10. Rules

- This work is offline. No stage move, scan, camera or aperture change.
- Do not run or import the scripts that HANDOFF.md section 5 protects.
- Never change `distortion_tracking/` (a separate git repository with its own rules), `joint.json`, `live_model_wide3.pkl`, `motion_inputs.pkl`, `curve_c_filled.pkl`, `signal_frozen.json` or any result in `out_std1/`.
- Use images with X still only. Keep results from CODEV in `FP/from_codev/`. A new package gets a new version number.

## 11. Open questions

They do not block Parts A, B or C.

1. **XIMEA focus: closed.** It is not recorded, but the real spot widths leave 109 to 111 mm, and the result is the same in this range.
2. **Fibre tips.** Known: Thorlabs M850F3 with a 400 µm, 0.39 NA cable. Still open: is there a lens or a diffuser on the tips? Do the upper and the lower source use the same cable? Do the tips point at the eye, or along the bench axis? This does not change the result on a smooth eye (check `slope`). It matters for question 4, because uneven light can look like a wave. *Default: bare tips, the same cable, pointing at the eye. The spot widths support a bare 400 µm tip (3.3).*
3. **Colour camera: yes or no?** May we add it now (appendix C)? This means a calculation on LINUX with stored data, and eight more lines in CODE V. Helpful, but not necessary: what was this camera focused on? Does the lens have a filter or an extra stop? *Default: no. The package stays XIMEA only.*
4. **Waves: yes or no?** May Opus write a new offline plan: the full bundle on the wavy surface that the spot brightness showed ([script](runs/a_xtrans_sqwave/leak_review/sim_pattern_1_surface.py))? No new image and no stage move. The map comes from the brightness, not from the gaze. *Default: no.*

## 12. Changes from the HANDOFF plan

| HANDOFF section 3 | This plan | Why |
|---|---|---|
| Both cameras, XIMEA first | XIMEA only. Colour spots stay at the pinhole prediction. Colour can follow (appendix C) | User decision. The colour lens data were missing until 2026-12-29 |
| 19 points, then denser | Full spot diagrams with about 1250 rays. 61 ring points as a check | User request. The spot shape matters for the fit |
| Centroid shift | Chief ray, area, light-weighted, COM and Gaussian-fit centre, separated into (a) and (b) | User hypothesis. The data are fit centres |
| `Df` = thin-lens distance | Four named cases, and a range from the real spot widths | The real focus is not recorded |
| Compare with the native and Python code | Also CODE V, ray by ray and as distributions. The formula, the roll sign and the camera frame come first | User request. The camera roll was never tested in CODE V |
| Diffraction and the clipped fit only for the widths | Fixed part of every fitted position | The fit centre depends on the spot shape |
| Rig fixed | Rig fixed, and the part that the rig fit can hide is estimated and removed | The rig was fitted to Gaussian-fit positions |
| Three recordings | Eight recordings. Seven decide | No result on one angle. The scratch must not decide |

## 13. Review R1 (Opus, 2026-12-29, three rounds)

### 13.1 Results (Python only)

Sizes are the RMS of the part that changes with X, in the worst of the seven recordings. The limit is 0.05′. Files are in `FP/`.

| Question | Result | File |
|---|---|---|
| Controls (G0) | Pass. No blocked ray and no lost fit at the 56 stops | `controls_r1.json`, `final_shifts.json` |
| Focus and blur from the real widths | Four pairs, `Df` 109.0 to 110.5 mm. Allowed for the upper limit: 109.0 to 111.0 mm | `final_widths.json` |
| (a) Full bundle, smooth eye | 0.0029′ (`raw`), 0.0003′ (`left`) | `out_final/verdict.json` |
| Total, smooth eye | Case `width`: 0.0033′ (`raw`), 0.0007′ (`left`). Case `allowed`: 0.0045′ (`raw`), 0.0014′ (`left`). XIMEA alone, `left`: 0.0032′. One step outside the allowed range: 0.0070′ (`raw`) | same |
| Effect on the real error | Pooled X-pattern error 0.5040′ before, 0.5040 to 0.5041′ after | same |
| Real images, other ways to find the centre | FIT 0.504′. Small window 0.482′: 8.7 % less mean-square error, 1.4 SE, 6 of 7 better; 3.4 % without `run25 -3`. COM above 30 % 0.484′: 1.0 SE, 5 of 7. Large window 0.511′. COM of all light 0.673′ | same, `out_final/direct.csv` |
| Change with the window, real against simulated | Differs by 0.089′ for the small window and 0.028′ for the large window | `out_final/verdict.json` |
| Square wave before and after, every image, reference gaze and X | The two simulated lines lie on each other | `out_final/square_wave.png` |

### 13.2 Rulings

| Point | Ruling |
|---|---|
| **Smooth eye, wording** | "On a smooth eye with the fitted rig, the full bundle, the image of the known source and the real Gaussian fit change the X pattern of the gaze by 0.0045′ or less (0.0014′ after the part hidden in the rig is removed). This holds at every focus distance that the spot widths allow (109 to 111 mm). The limit is 0.05′. So (a) and (b) on a smooth eye are **rejected** as the cause of the mismatch." This is final when G3 to G5 and the two LINUX points of G7 pass |
| **Real spots, wording** | "(b) is open, but nothing shows that the fit is a cause. The best other method gains 1.4 standard errors. The rule needs 2. It is a local effect, mainly in `run25 -3`" |
| Package, read as text | Lens files, macros, ray counts, order of the points, independence, gates and limits follow the plan. The lens folders differ only in the sign of `CDE`. No error in the geometry was found. Corrections: 13.4 |
| Rules corrected after the first gaze result was seen | The unit of the standard error, and the wording of the direct test (9.2). Both were errors in the plan. They make "cause" harder to reach. The reason does not come from the result |
| Shifts made again after the first freeze | **Accepted.** The first version broke a rule that was written before (3.2, point 3). The last run replaces both versions |
| Halo, allowed focus, light source | 3.3. The earlier values with the hard halo edge and the square sources (up to 0.042′, `out_verdict/`) are withdrawn |

### 13.3 State of the hypothesis (not validated by CODE V)

- **(a) and (b) on a smooth eye: rejected** (13.2).
- **Real spots: the fit has a measurable effect at one place, but it is not the main cause.** In `run25 -3` the small window moves P2 by up to 0.023 px. This follows the lopsided part of the real spot, which goes from −0.9 to +0.95 % of the peak (`stops.csv`). P1 hardly reacts. Every other way to find the centre still leaves at least 0.48′ of the 0.50′. So most of the error is a real displacement of the spots against the model. This is the error of both cameras together, so a part can come from the colour spots, which are not tested here (appendix C).
- **What can displace the spots:** the best known candidate is small waves on the real surface. On 26 December the brightness of the XIMEA spots showed them: 0.29′ at 0 to +2° and 0.41′ at −1.5 to −4°, for X ±0.4 mm ([RECORD line 68](RECORD.md#L68)). This is the largest XIMEA source in that table. That work used the chief ray, which sees one point of a wave. A bundle averages the wave over its footprint. No stored result shows this difference. Here the user's idea is still open.

### 13.4 Corrections of the package, then the next steps

**Before the release (main session):**

1. **Read-out.** `ray()` in `cv_make_files.py` reads the values after `DEL CRA`. Read them before it (4.2). Without the start point, CODE V could trace the ray again to another solution.
2. **Wrong solutions.** `find()` accepts every chief ray without an error code. Add the rule of 4.2: first a chief ray at A 0, X 0, not written. Then accept a chief ray only if the miss in the pupil is ≤ 1e-6 mm and the hit radius is ≤ 4.10 mm (P1: surface 5; P2: surfaces 5, 6 and 7). If not, take the next start point. No radius test in the mirror lens and at A ±40°.
3. **Length.** C1 has 2,204 lines. C2 and C3 have 8,191 lines. No stored macro of this size was found, and a limit of CODE V is not known. Write them as a loop over the poses, with one short block `IF ^k = 1 … END IF` per pose, like [make_trace_macro()](distortion_tracking/Script/p1_p2_finite_offgrid_check.py#L79). Order of poses and points as now.
4. **Part A.** Put the four blocks of section 1 and `p2_finite.seq` into the zip (6.1). A script takes the blocks from this plan, so that the text is the same.
5. **`RUN_LIST.txt`.** List the lines of 1.2 and of 6.2. The two PowerShell corrections must also change `A2_toy.seq` or `A3_speed.seq`. Use `$_.FullName` in them, not `$_`.
6. **`fp_compare_codev.py`.** Part A: second row of `A2_roll.txt`; a depth of 999 is "not available", not a failure. Part C: A ±40° as in G6.
7. **Dry run.** Both roll signs, Part A too. Add one planted error: the first aim ends outside the aperture; the macro must recover. Store the output of `cv_dryrun_negative.py`, which is not stored now.
8. **Build the zip again with this plan.** The name v1 stays, because nobody has received the first one.

**Release: when all gates of the dry run pass and all planted errors are found. No new review is necessary.** If something else must change, ask the reviewer first.

**Then:**

1. **User:** yes or no to questions 3 and 4 (section 11), and one visit with Parts A and C. The answer to question 2 is only necessary for question 4.
2. **LINUX, can be done after the release:** the comparison of the old lens with the stored rays (G1), and the two LINUX points of G7.
3. Gates, R2, R3. Then HANDOFF.md and RECORD.md.
4. **After a yes to question 3:** colour camera (appendix C). It is the shorter step, so it comes first.
5. **After a yes to question 4:** a new plan for the full bundle on the wavy surface. **No wavy surface goes into this package.** Its CODE V form is not proven, and the plan for it does not exist yet. It also needs no visit at first: `shape_trace.py` already accepts a surface map (`hmap`), so two Python tracers can check each other.

## Appendix A. CODE V syntax

**Used in stored files.** Use these forms. Sources: [p2_finite.seq](distortion_tracking/Lens/p2_finite.seq), [p2_finite_raytrace.py](distortion_tracking/Script/p2_finite_raytrace.py), [p2_finite_joint_raytrace.py](distortion_tracking/Script/p2_finite_joint_raytrace.py), [p2_finite_explicit_chief.py](distortion_tracking/Script/finite_studies/p2_finite_explicit_chief.py).

- Lens: `RDM;LEN`, `DIM M`, `WL 850.0`, `NA`, `XOB`, `YOB`, `PRV … PWL 850.0 … 'NAME' index … END`, `SO`, `S radius thickness REFL` (radius 0.0 is a plane), `SLB "RC"`, `XDE YDE ZDE ADE BDE CDE`, `CIR`, `CON` with `K`, `RET S2`, `STO`, `MOD`, `MFL`, `MBF`, `MED`, `MFD`, `SI`, `GO`. A lens module has two surfaces: front (`MOD`) and rear.
- Macro: `LCL NUM ^i ^in(4)`, `OPE NEW U^1 "file"`, `OUT N`, `FOR ^i 0 9 1 … END FOR`, `IF … ELSE … END IF`, `^a == 1.0`, `**2`, `SQRTF`, `SINF`, `COSF` (radians), `BDE S"RC" ^b`, `THI S2 ^d`, `RDY S4 ^r`, `(bde s"RC")`, `(thi s0 z1)`, `RSI R1 F1 Z1`, `(RER)`, `(BLS)`, `(x r1 f1 z1 s9)`, `(y r1 f1 z1 si)`, `CRA W1 Z1 F1 0 0 ^x ^y`, `DEL CRA W1 Z1 F1`, `WRI U^1 Q"'3e.22e' '3e.22e'" ^a ^b` (25 numbers in one line were used), `WRI "text" ^a`, `CLO U^1`, `OUT Y`, `RTN`.
- `RAYSIN(zoom,1,^xt,^yt,^tx,^ty)` traces one ray with a given launch slope. Use it if the aiming of `RSI R1` fails.
- Run a lens file or a macro with `RUN "path";GO`. `VER` gives the version.
- `CIR` does not stop an `RSI` ray: the stored grid had no failed ray, although many rays were outside `CIR 7.0`. So use the hit radius to find blocked rays, as [the stored check](distortion_tracking/Script/p1_p2_finite_offgrid_check.py#L147) does.

**Not yet proven**

| Item | Where it is decided |
|---|---|
| Sign of `CDE` | Part A, roll test |
| `(z r1 f1 z5 s4)`, the depth of a hit point | Part A, A3. If CODE V rejects it, use the correction of 1.2. LINUX then calculates the depth from x and y |
| Command for the working magnification of the lens module (`MRD`?) | Part A, toy test, and the CODE V manual |
| `Z1` and `CRA W1 Z1 F1` with a lens that has no zooms, `THI S0 ^d`, a decentred `STO` | Part A, toy test. If CODE V rejects `Z1`, use the correction of 1.2 |
| The largest size of a macro. The longest stored macros are much shorter than 8,000 lines | Not tested. So the macros are loops (13.4) |
| `CLO U^1` typed by hand after a macro has stopped | Not tested. Only for step 5 of 6.2 |
| Meaning of `MED` and `MFD`. The stored values fit a pupil diameter and a field angle. Set `MED` to at least `2a` | CODE V manual |
| Medium after `REFL` inside glass (surface `REAR`) | G3, P2 |
| Options `SPO` and `PSF` | Not needed. CODE V manual |

## Appendix B. SHA-256 of the inputs (2026-12-29)

| File | SHA-256 |
|---|---|
| `distortion_tracking/Lens/p2_finite.seq` | `ebc68be26ac2b82d4af184fdb1179b2b1d275b47601879a9c831edd7baeca441` |
| `runs/a_xtrans_sqwave/out_cal_x11_13_shape/joint_fit/on_rig_free/joint.json` | `ec9ea2e8a4e074fa5eae3047f31a5bb8def45d3440b28fe4fba9fe6428b23597` |
| `runs/a_xtrans_sqwave/out_std1/live_model_wide3.pkl` | `6a480152938dd37ecc1c040ac75e15ee53ef6dfbfaf499eea9c3c82db601b953` |
| `runs/a_xtrans_sqwave/out_std1/motion_inputs.pkl` | `d018378fc73a5a963231d2be88c02daa6498011f8fd06551e6e683b500032aab` |
| `runs/a_xtrans_sqwave/leak_review/shape_trace.py` | `139e1d130af961980c0b6513c11b0bef1bb6e448d3ea2dc30ca20cbf797298ec` |
| `runs/a_xtrans_sqwave/leak_review/forward_model_sensitivity.py` | `2eb8a08e1cbd858897404c530f4e0f0beb80732c4653211777ae3b3d376f537d` |
| `runs/a_xtrans_sqwave/leak_review/forward_model_real_comparison.py` | `29ecf77ec538eaf6d1ddacb9b170e063a2ac786650100de1221067132fc9c333` |
| `runs/a_xtrans_sqwave/leak_review/live_check.py` | `c9bc1950db9e11b43463fd49137a91cc272c467f6da053efb78e99a514763e8e` |
| `runs/a_xtrans_sqwave/leak_review/check_forward_model.py` | `400dae504fba5d355f5b17d67ee28226894a8d231bbcba3ea0d91cf61054c263` |

`p2_finite.seq` has CRLF line ends. The hash is only correct if they are kept. `fp_real_spots.py` and `fp_absorb.py` also save the hashes of `gauss_track.py`, `gauss_spot.py`, `led_from_bright_fit.py` and `led_free_refit.py`.

## Appendix C. Colour camera: possible now, needs the user's yes (question 3)

**State.** No colour result has been calculated. The user limited this work to XIMEA because the colour lens data were missing. They came on 2026-12-29. Until the calculation is done, make no statement about the colour pupil.

| Item | Value | Support |
|---|---|---|
| Lens | 6 mm and F2.0, both fixed; M12, manual focus; 1/2.7"; 65 × 56 × 33°; 3 MP; plastic housing | Seller data (user). Nominal, not measured |
| Pupil radius | 6/(2·2.0) = 1.5 mm | Nominal |
| Pupil centre, axes, scale | In the fitted rig: distance 6·(1 + 1/`mag_c`) mm, roll −3.63°, pointing offset −5.6° | [joint.json](runs/a_xtrans_sqwave/out_cal_x11_13_shape/joint_fit/on_rig_free/joint.json). The distance rests on the nominal 6 mm. An older fit moved it by 2.99 mm ([RECORD line 1086](RECORD.md#L1086)) |
| Spots | `c_P1` = dim P1, lower LED, channel 5. `c_P2` = P2, upper LED, channel 4. **The order is not the same as for XIMEA (1, 2)** | [fit_two_camera.py](runs/a_optical_101_both_1900us_f14_0db_c0p2ms/fit_two_camera.py#L294), `CH4` in `shape_trace.py` |
| Pixel | 2.2 µm | [RECORD line 1823](RECORD.md#L1823) |
| **Not known** | Focus distance, true focal length, pupil position inside the lens, distortion, lens errors | |

| Position | Possible now? | Reason |
|---|---|---|
| **AREA − CHIEF** | **Yes** | It needs only the centre and the radius of the pupil. It does not depend on the focus if no ray is blocked (control 6). It grows with the square of the radius (control 5), so a larger radius gives an upper value |
| **FLUX − CHIEF** | Only as a range | The light is not even over the pupil, so the focus matters |
| **FIT − FLUX** | No | The focus could come from the real spot widths, as for XIMEA. But the errors of a small F2.0 lens are not known, and the real spot is bright, clipped and uneven ([RECORD line 72](RECORD.md#L72)) |

**Expected size (judgement, not calculated).** The cone is about ±2.9°, against ±0.9° for XIMEA. So the effect can be about ten times the XIMEA effect of 0.003′. That is near the limit of 0.05′. So it must be calculated.

**LINUX: stored data only, no CODE V.**

1. New script → `input/rig_colour.json`: same keys as `rig.json`, spots `c_P1` and `c_P2`, radius 1.5 mm. A rig built again equals `shape_trace.Rig` within 1e-12.
2. `fp_trace.py` stays as it is. Repeat controls 1, 2, 5, 6, 7 and 11 with the same limits.
3. Poses: the 56 stops and the poses of the rig fit, dense set. **Cases:** radius 1.5 mm and 1.8 mm. The second is the upper value. It also stands for a pupil that is nearer to the eye. FLUX at 1.5 mm, focused at the P1 image, at the P2 image and at the fitted distance.
4. Count the blocked rays at 4.10 and 4.50 mm. The colour bundle is wider on the eye, and the real clear radius is open. If a ray is blocked at a stop, AREA depends on the focus. Then give both results.
5. Hidden part: `fp_absorb.py` with the shift of `c_P1` and `c_P2` at channels 5 and 4. Its planted control must pass again.
6. Gaze through the reader of 9.1: colour shift alone, then both cameras together, `raw` and `left`. Freeze rule of 5.4.
7. **Limit: 0.05′,** as in 9.3, for AREA at both radii and for FLUX at the three distances. If all are below it, the ray part (a) of the colour camera is rejected as the cause on a smooth eye. If not, use the match of 9.2 and 9.3. Part (b) of the colour camera stays open.
8. Real colour images: repeat the test of 5.1 with a smaller and a larger fit window. It needs no focus. The rescans share one colour image between six XIMEA images.

**CODE V: a second half of the same package.**

- The same functions of `cv_make_files.py` with `rig_colour.json`: `mirror_c.seq`, `c_P1.seq` and `c_P2.seq` for both roll signs, and macros C6 to C10, built like C1 to C5. Same poses, pupil points and output columns. Radius 1.5 mm.
- Gates G2 to G7 with the same limits, without path length, FIT and COM. Control 11 decides if 1 nm is small enough for the smaller pixel.
- Eight more lines, **after** the XIMEA lines. So the XIMEA part is complete if the time is short. Part C takes about twice as long.
- Dry run, planted errors and release rule as in 13.4.
- **The XIMEA package does not wait for this half.** If the user says yes before the visit, one zip holds both halves. If not, the XIMEA package goes alone.
