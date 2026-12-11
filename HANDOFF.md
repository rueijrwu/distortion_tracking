# Handoff — estimating eye rotation and translation from P1 and P2

The tracker uses **four co-located LED/camera pairs at `±35°` in a symmetric cross** (`Y1, Y2` in the vertical `Y–Z` plane and `X1, X2` in the horizontal `X–Z` plane), each with **one centered LED field (`F1` at `(0, 0)`)**, to estimate **eye rotation and eye translation relative to the glasses**. Each arm pivots `30.8 mm` from the nominal eye rotation center `(0, 0, 13.8 mm)` behind the neutral corneal apex (`S2`), with a `3.6178 mm` camera transverse offset (`YDE S8` on `Y1/Y2`, `XDE S8` on `X1/X2`), `-5.703705 mm` rear-vertex-to-sensor spacing, and a `7.0 mm` corneal clear aperture (`CIR 7.0`). One complete frame supplies **eight labeled spots** (`P1Y1/F1, P1Y2/F1, P1X1/F1, P1X2/F1` in `Z1–Z4` and `P2Y1/F1, P2Y2/F1, P2X1/F1, P2X2/F1` in `Z5–Z8`), or **16 scalar sensor coordinates**. At neutral pose `(0, 0, 0, 0)`, P1 and P2 straddle `(0, 0)` symmetrically at `±0.11023 mm`. [CODE V prescription](Lens/p2_finite.seq)

## Why the motions can be separated

Rigid translation $\mathbf{T} = (T_x, T_y, T_z)$ shifts both corneal surfaces by the same 3D vector relative to the glasses. Eye rotation $(\alpha, \beta)$ turns the eye about its rotation center $\mathbf{C}_{\text{rot}} = (0, 0, 13.8\text{ mm})$ behind the neutral corneal apex, with $\mathbf{R}(\alpha, \beta) = \mathbf{R}_x(\alpha)\mathbf{R}_y(\beta)$. P1 reflects directly from the anterior cornea ($R_1 = 7.77\text{ mm}, K_1 = -0.150$). P2 refracts into the cornea ($n = 1.36873$ at $850\text{ nm}$), reflects from the steeper posterior surface $t = 0.55\text{ mm}$ deeper ($R_2 = 6.40\text{ mm}, K_2 = -0.275$), and refracts out again.

The two curvature centers sit at different depths along the eye axis: $7.77\text{ mm}$ behind the apex for the anterior surface and $0.55 + 6.40 = 6.95\text{ mm}$ for the posterior surface (a **$0.82\text{ mm}$** axial separation). Rotation moves those centers through different lever arms ($6.03\text{ mm}$ vs. $6.85\text{ mm}$ from the $13.8\text{ mm}$ pivot) and tilts the refracting meniscus, whereas rigid translation moves both centers equally. Even with zero conic constants ($K_1 = K_2 = 0$), this center separation produces almost all of the P1/P2 gap. The calibrated conics keep surface shape accurate across wide gaze angles (`±25°`).

The **four-arm `±Y` and `±X` cross** solves a key optical trade-off of `±35°` co-located illumination. At neutral gaze, each `±35°` arm reflects paracentrally (`r ≈ 5.1 mm`). On a prolate cornea, tangential P1/P2 separation along an arm's own tilt plane narrows near `0°` (`54 nm` on `Y1/Y2` for vertical motion), whereas the orthogonal pair (`X1/X2` for vertical motion, `Y1/Y2` for horizontal motion) samples the sagittal direction where the P1/P2 gap stays wide (`155–348 nm`). Combining both pairs makes neutral precision isotropic on both axes and keeps **4 to 8 spots inside `CIR 7.0 mm`** at every pose across `±25°` and `±1 mm`. [P1 forward model](Script/p1_finite_analytic_calibration.py) · [P2 forward model](Script/p2_finite_direct.py)

At neutral pose $(\alpha, \beta, T_x, T_y, T_z) = (0, 0, 0, 0, 0)$ for the nominal calibrated eye, scaling each motion so **Cam Y1 P1 shifts by `+1.0000 µm`** produces distinct P1/P2 patterns across the four cameras:

| Eye motion | Sensor axis | Input for `+1.0000 µm` Cam Y1 P1 shift | Cam Y1 P1 / P2 (`µm`) | Cam Y2 P1 / P2 (`µm`) | Cam X1, X2 P1 / P2 (`µm`) |
|---|---|---:|---:|---:|---:|
| $T_x$ (horizontal translation) | X | `−2.8261 µm` | `+1.0000` / **`+1.0276`** | `+1.0000` / **`+1.0276`** | `+0.8357` / `+0.8235` |
| $\beta$ (horizontal rotation) | X | `+1.6872 arcmin` | `+1.0000` / **`+1.1829`** | `+1.0000` / **`+1.1829`** | `+0.7499` / `+0.7791` |
| $T_y$ (vertical translation) | Y | `−3.3817 µm` | `+1.0000` / `+0.9854` | `+1.0000` / `+0.9854` | `+1.1966` / **`+1.2296`** |
| $\alpha$ (vertical rotation) | Y | `−2.2500 arcmin` | `+1.0000` / `+1.0390` | `+1.0000` / `+1.0390` | `+1.3335` / **`+1.5775`** |
| $T_z$ (axial translation) | Y (`Y1,Y2`) / X (`X1,X2`) | `+5.3954 µm` | `+1.0000` / `+1.0578` | **`−1.0000`** / **`−1.0578`** | `∓1.0000` / `∓1.0578` (`X1 −, X2 +`) |

When $T_x$ and $\beta$ shift Cam Y1 P1 by the same `+1.0000 µm`, $\beta$ shifts Cam Y1 and Y2 P2 **`155.3 nm` further** (`+1.1829` vs. `+1.0276 µm`). Symmetrically, when $T_y$ and $\alpha$ match Cam Y1 P1, $\alpha$ shifts Cam X1 and X2 P2 **`347.9 nm` further** (`+1.5775` vs. `+1.2296 µm`) and P1 **`136.9 nm` further** (`+1.3335` vs. `+1.1966 µm`). Axial translation $T_z$ drives opposite-side cameras in opposite radial directions (`+1.0000` on `Y1` vs. `−1.0000` on `Y2`; `−1.0000` on `X1` vs. `+1.0000` on `X2`), making it orthogonal to lateral shifts and gaze rotations at neutral.

## Calibration and frame-by-frame tracking

1. **Calibrate eye biometry at known fixations with zero translation ($T_x = T_y = T_z = 0$).** Fit anterior radius $R_1$, conic constant $K_1$, and rotation-center depth $L$ from P1. Fix those values and fit posterior radius $R_2$, conic constant $K_2$, and central thickness $t$ from P2. The source/camera geometry and corneal refractive index are known inputs. Using 25 CODE V fixations (`−20°, −10°, 0°, +10°, +20°`), calibration recovered all six nominal parameters (`7.770000 mm, −0.150000, 13.800000 mm, 6.400000 mm, −0.275000, 0.550000 mm`) without requiring physical translation calibration on the subject.
2. **Freeze the calibrated model to define the motion gains.** Once the six corneal parameters are fixed, the analytical forward model predicts all eight spots and the local pose Jacobian at any eye pose. For each new frame, label every detected reflection (`P1Y1/F1` through `P2X2/F1`) in sensor millimetres and mask missing detections.
3. **Fit pose variables per frame.** Because the P1 and P2 gains vary with gaze across `±25°`, the nonlinear solver re-evaluates the forward model and Jacobian at every iteration, starting from its calibrated lookup table (with fallback starts across `YDE` slices and opposite `ADE` signs) or the previous pose. Both the Python solver ([p1_p2_finite_calibration.py](Script/p1_p2_finite_calibration.py)) and the rig-configurable C++ shared library ([optics.cpp](native/src/optics.cpp), [native/README.md](native/README.md)) fit four pose variables in CODE V sign convention (`ADE = −α` and `BDE = −β` in degrees, `XDE = Tx` and `YDE = Ty` in millimetres, with $T_z = 0$). All source/camera positions, orientations, sensor scales, and channel counts are supplied via configuration (`p2f_rig` / `RigConfig`, saved inside the calibrated JSON) rather than hardcoded in the C++ forward model. If glasses vibration includes axial motion $T_z$, the same 8-zoom cross locally identifies all five rigid-body variables $(\alpha, \beta, T_x, T_y, T_z)$ at `75 nm` noise with `0.583–0.700 arcmin` 2D gaze RMS, `0.680–0.845 µm` per-axis `Tx/Ty` SD, and `0.139–0.375 µm` `Tz` SD across neutral and `15°` eccentric poses. [Workflow entry point](Script/p2_finite.py) · [Workflow guide](MODEL_P1_P2.md)

## What the validation establishes

- **CODE V ray-tracing stability:** Both the full `3×3×51×51` reference grid (`23,409` poses, `187,272` chief rays) and the 40 held-out off-grid poses (`320` chief rays) traced with **`0` initial CODE V ray failures** (`max stop residual ≤ 7.80e-8 mm`), needing no manual `CRA` retries. [Reference collector](Script/p2_finite_joint_raytrace.py) · [Off-grid validation](Script/p1_p2_finite_offgrid_check.py)
- **Analytical forward-model accuracy vs. CODE V:** Across the full `23,409`-pose grid inside `CIR 7.0 mm`, sensor 2D discrepancies were **`0.000250 nm` RMS / `0.00246 nm` max for P1** (`75,156` rays) and **`0.000460 nm` RMS / `0.00304 nm` max for P2** (`78,244` rays). On the 40 held-out poses using the 25-fixation calibrated eye, visibility matched CODE V on all `320` rays (`0` aperture disagreements) with max 2D error **`0.00102 nm`** on both P1 (`126` visible rays) and P2 (`130` visible rays).
- **Full-grid resolution (`23,409` poses across `±25°`, `±1 mm`):** All `23,409 / 23,409` poses (**`100.0%`**) have full `rank = 4`, keeping at least 4 visible spots everywhere (`0` blind corners).

| Grid Resolution Metric (`23,409` poses) | `75 nm` Centroid Noise | `50 nm` Centroid Noise |
|---|---:|---:|
| Neutral `(0, 0, 0, 0)` 2D gaze RMS / per-axis SD | **`0.700'`** (`0.495'`/axis) | **`0.467'`** (`0.330'`/axis) |
| Median / worst-corner 2D gaze RMS | **`0.481'`** / `1.071'` | **`0.320'`** / **`0.714'`** |
| Poses with per-axis gaze SD `< 1.0'` / 2D gaze RMS `< 1.0'` | **`100.0%`** / **`93.6%`** | **`100.0%`** / **`100.0%`** |
| Median / neutral / max per-axis `XDE, YDE` SD | **`0.63–0.64 µm`** / `0.84 µm` / `1.59 µm` | **`0.42–0.43 µm`** / `0.56 µm` / `1.06 µm` |
| Median / neutral / max 2D translation RMS | **`0.82 µm`** / `1.19 µm` / `1.89 µm` | **`0.55 µm`** / `0.79 µm` / `1.26 µm` |
| Poses with both `XDE, YDE` SD `< 1.0 µm` / 2D RMS `< 2.0 µm` | **`83.0%`** / **`100.0%`** | **`95.6%`** / **`100.0%`** |

- **Blind `75 nm` Monte Carlo validation (40 independent CODE V poses, 12 draws per pose, translation free):**

| Independent CODE V pose set | Frames solved / attempted | Pooled gaze RMS | Pooled 2D translation RMS |
|---|---:|---:|---:|
| 32 poses spread across the operating range | `384 / 384` | **`0.624 arcmin`** | **`1.091 µm`** |
| 8 poses near `CIR 7.0` aperture transitions | `96 / 96` | **`0.437 arcmin`** | **`0.748 µm`** |
| **All 40 poses** | **`480 / 480`** | **`0.592 arcmin`** | **`1.031 µm`** |

Gaze RMS pools great-circle angular error and translation RMS pools planar distance error across solved frames. All `40 / 40` noiseless poses and `480 / 480` noisy frames solved cleanly in the rig-configurable C++ library (`0.093 ms` median continuous tracking latency, `0.172 ms` p99 over `2,048` frames through Python).

## Resume the work

From the repository root in PowerShell, use the project Python environment. The retained 8-zoom reference and 40-pose validation datasets are stored locally outside Git, so calibration, prediction, tracking, and blind validation run without CODE V (`--backend auto` selects the built C++ library automatically). Use `trace reference` or `trace validation` in [p2_finite.py](Script/p2_finite.py) to re-acquire rays from [Lens/p2_finite.seq](Lens/p2_finite.seq).

```powershell
$py = 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe'
& $py Script\p2_finite.py calibrate
& $py Script\p2_finite.py predict 0 0 0 0
& $py Script\p2_finite.py track data\p2_raytrace\p1_p2_finite_eight_zoom_offgrid_40poses_continued.npz
& $py Script\p2_finite.py validate --noise-nm 75 --trials 12 --workers 1
& $py Script\p2_finite.py benchmark --frames 2048
```

The next experimental check is an artificial eye on a calibrated rotation and translation stage. Calibrate its six corneal parameters from zero-translation fixations, then translate it through known displacements at fixed gaze to measure apparent gaze drift, recovered translation error, centroid noise, and frame solve rate on physical hardware.
