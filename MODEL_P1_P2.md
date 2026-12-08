# Finite-source P1/P2 eye tracking

Use the physical front- and back-corneal reflection models to predict the individual P1 and P2 spots. During calibration the fixation angles are known and lateral translation is zero. During tracking the cornea is fixed at its calibrated geometry and each frame supplies the measurements for a joint estimate of gaze and lateral translation. The supported entry point is [p2_finite.py](Script/p2_finite.py). The [project manifest](Manifest.md) also covers the separate P4 work.

## What is fitted

| Stage | Observations | Unknowns |
| --- | --- | --- |
| Anterior calibration | P1 sensor X and Y at known fixations | Anterior corneal radius, anterior conic constant, rotation-center depth |
| Posterior calibration | P2 sensor X and Y at the same fixations | Posterior corneal radius, posterior conic constant, central corneal thickness |
| Tracking | All visible P1 and P2 sensor coordinates in one frame | ADE and BDE in degrees, XDE and YDE in millimetres |

P1 is the specular reflection from the anterior conic. P2 refracts through the anterior surface, reflects from the posterior conic, and refracts out through the anterior surface. The P2 calculation solves for the chief ray through the camera stop that reaches the known source. The posterior calibration uses the anterior parameters and pivot from the P1 fit. Camera and LED geometry and corneal refractive index are fixed. For the reference eye the index is 1.36873 at 850 nm. [CODE V lens](Lens/p2_finite.seq) · [P1 optics](Script/p1_finite_analytic_calibration.py) · [P2 optics](Script/p2_finite_direct.py)

The sensor coordinates come from two camera views and two source fields in each view. One complete frame has eight labeled XY spots, or 16 scalar measurements. Translation is the position of the rigid eye relative to the glasses. A shift of the entire camera/LED assembly to the right appears as an eye shift to the left. Fitting individual spot positions preserves the shared motion that helps identify translation. The ordinary, equally weighted fit gave the best local precision for independent, equal centroid noise. [Calibration and tracking implementation](Script/p1_p2_finite_calibration.py)

## Run the final workflow

From the repository root in PowerShell, use the project Python environment. Calibration and validation can start from the retained CODE V data. The commands print their output locations.

```powershell
$py = 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe'
& $py Script\p2_finite.py calibrate
& $py Script\p2_finite.py predict 12 -17 0.37 -0.63
& $py Script\p2_finite.py track data\p2_raytrace\p1_p2_finite_offgrid_40poses_continued.npz
& $py Script\p2_finite.py validate
```

`calibrate` writes a reusable `calibrated_cornea.json` with all optical parameters, channel order, and lens prescription hash. With no input it fits the 25 zero-translation reference fixations formed from −20°, −10°, 0°, +10°, and +20° on each axis. The recovered anterior radius, conic, and rotation-center depth were 7.770 mm, −0.150, and 13.800 mm. The recovered posterior radius, conic, and central thickness were 6.400 mm, −0.275, and 0.550 mm.

`predict` accepts ADE, BDE, XDE, and YDE in that order. It returns sensor X, sensor Y, and an aperture flag for every spot. `track` loads the saved calibration, fits a continuous pose from each measured frame, and writes `poses.csv` with the status, visible spot count, pose, sensor residual, and predicted two-dimensional gaze and translation RMS. It keeps a row for a frame with insufficient information. The tested bounds are ±25° in each rotation and ±1 mm in each translation. Use `--model` on either command to select an existing calibration.

For real measurements, run `calibrate my_fixations.npz` and then `track my_frames.npz`. Use `--model-name subject01.json` to keep a separate calibration for a subject. Convert pixel centroids to millimetres using each camera's calibrated origin, axis directions, and scale. The spot order is **P11/F1, P11/F2, P12/F1, P12/F2, P21/F1, P21/F2, P22/F1, P22/F2**. The first four are P1 and the last four are P2.

| NPZ key | Shape | Contents |
| --- | --- | --- |
| `xy_mm` | frames × 8 × 2 | Raw sensor X and Y in millimetres. Use NaN for missing spots. |
| `visible` | frames × 8 | Optional Boolean detection mask. A false entry excludes that spot. |
| `channels` | 8 | Optional labels in the order above, encoded as `p11/F1`, `p11/F2`, and so on. |
| `gaze_deg` | frames × 2 | Known ADE and BDE during calibration. Tracking uses only the measured spots. |

## CODE V acquisition and validation

To acquire new rays in CODE V, use the same entry point with `trace reference` or `trace validation`. The reference grid contains 23,409 poses from three X translations, three Y translations, and 51 samples on each rotation axis. Each pose yields both sensor coordinates for the four zooms and two fields. The collector checks the CODE V ray status and stop crossing. [Reference collector](Script/p2_finite_joint_raytrace.py)

The independent set contains 32 spread poses and eight targeted aperture-transition poses. Tracing from the neutral solution keeps each chief ray on its continuous branch. Two initial default-aim P2 rays reached out-of-aperture roots, and continuation recovered their in-aperture solutions. Of 320 traced spots, 269 were inside the physical apertures. The CODE V and physical-model visibility masks agreed on all 320. Maximum two-dimensional sensor discrepancies on admitted rays were 0.00336 nm for P1 and 0.00466 nm for P2. [Held-out acquisition and check](Script/p1_p2_finite_offgrid_check.py)

`validate` exercises the nominal simulated eye. By default it refits that eye from the 25 calibration poses and checks it against independent CODE V rays. With `--model` it compares the supplied calibration against those same nominal rays, which also verifies a saved nominal calibration after reload. A measured subject's validation requires held-out measurements from that subject. The command writes `validation_summary.csv` and the underlying pose and trial tables.

The default is 12 independent draws per pose at **75 nm** standard deviation per visible raw sensor coordinate. Noise is added before fitting. Gaze error is the angle between the estimated and true gaze directions. Translation error is the planar distance between estimated and true relative position. Each RMS is the square root of the mean of squared frame errors across recovered frames.

| Independent pose set | Frames recovered / attempted | Pooled gaze RMS | Pooled translation RMS |
| --- | ---: | ---: | ---: |
| 32 spread poses | 384/384 | **0.6062 arcmin** | **1.1743 µm** |
| 8 aperture-transition poses | 48/96 | 1.3407 arcmin | 2.5878 µm |
| Both sets | 432/480 | 0.7255 arcmin | 1.4035 µm |

At four of the eight edge poses only one P2 spot was visible. Its two sensor coordinates could not determine four pose variables. The recovered-frame RMS values describe this simulated eye, known instrument geometry, and the stated sensor noise. The spread-pose result establishes sub-arcminute pooled RMS in this simulation.

## Earlier work and implementation timing

The [study record](Script/finite_studies/STUDIES.md) preserves the evidence behind the choice of raw P1 and P2. It covers single-axis sweeps, P1−P2 at fixed translation, increased difference weighting, radius and quadratic fits, and results at other noise levels. Use `python Script/finite_studies --list` to find an earlier experiment.

On this workstation, after two warm-up calls, six fully visible frames averaged 30.6 ms for Python forward prediction and 685 ms for the blind Python inverse with a prebuilt estimator.

## Shared C++ tracker

Calibration determines a fixed corneal prescription. The shared library uses that prescription for every frame and estimates ADE, BDE, XDE, and YDE from the visible individual P1 and P2 sensor coordinates. A calling application can supply the last estimated pose as an initial guess. The lookup table is built once per calibrated eye and supports blind acquisition.

The Windows Release build reproduced the 75 nm validation across 384 noisy frames at the 32 spread poses with **0.6062 arcmin gaze RMS** and **1.1743 µm translation RMS**. On the Ryzen 5 5600, the complete Python binding call during continuous tracking with the axisymmetric reference eye took **0.086 ms median** and **0.157 ms at the 99th percentile**. One of 2,048 calls took 1.615 ms. This measures solver latency from supplied centroids. Build, Python and C++ usage are in the [native library guide](native/README.md).

