# Finite-eye tracking library

`p2_finite` predicts P1 and P2 sensor coordinates and estimates eye pose from their measured centroids. Create one tracker from the subject's calibrated cornea and reuse it. The shared library implements the optics and inverse solver in C++17. A C ABI, a C++ wrapper, and a NumPy binding use the same tracker.

## Build the shared library

From the project root on Windows with Visual Studio 2022 installed, run these commands.

```powershell
cmake -S native -B runs/p2_finite/native_build -G "Visual Studio 17 2022" -A x64
cmake --build runs/p2_finite/native_build --config Release
cmake --install runs/p2_finite/native_build --config Release --prefix C:/opt/p2finite
```

In a downstream CMake project, use `find_package(P2Finite CONFIG REQUIRED)` and `target_link_libraries(your_target PRIVATE P2Finite::p2_finite)`. Pass `-DP2Finite_DIR=C:/opt/p2finite/lib/cmake/P2Finite` when configuring the downstream project. Place the installed DLL on the application's DLL search path. The public headers are [p2_finite.h](include/p2_finite.h) for C and [p2_finite.hpp](include/p2_finite.hpp) for C++.

## Use the Python binding

Run `python -m pip install .` in the project root to build and install the binding and the platform library together. For another machine with the same platform, build an installable wheel with `python -m pip wheel . --no-deps -w runs/p2_finite/native_dist`. Supply the subject's calibrated JSON from the finite-eye workflow.

```python
from p2_finite_native import InsufficientSpotsError, NativeTracker, PoseNotFoundError

with NativeTracker.from_file("calibrated_cornea.json") as tracker:
    previous = None
    for xy_mm, visible in centroid_frames:
        try:
            result = tracker.estimate(xy_mm, visible=visible, initial_pose=previous,
                                      centroid_noise_nm=75)
        except (InsufficientSpotsError, PoseNotFoundError):
            previous = None
            continue
        previous = result.pose
        ade_deg, bde_deg, xde_mm, yde_mm = result.pose
```

The native `predict` and `linearize` methods accept the same four-element pose. They return sensor positions and the aperture mask, with a `(2 * spot_count)`-by-4 sensitivity matrix available from `linearize`. Calibration of a rotationally symmetric eye runs offline through [the finite-eye entry point](../Script/p2_finite.py).

## Canon lens trace

The library also traces P1 and P2 of the artificial-eye bench through the full Canon lens and its real stop ([p2_canon.h](include/p2_canon.h), [canon.cpp](src/canon.cpp)). The tracker does not use this part.

**Use without a build.** `native/bin` holds the built library for 64-bit Windows (`win-amd64`) and Linux (`linux-x86_64`, glibc 2.35 or later). Python takes this library first. `P2_FINITE_LIBRARY` selects another one. From the project root:

```text
python native/tests/check_canon.py
```

The last line must be `PASS`. The test compares the library with the stored CODE V rays of P1 and P2, about 64,900 each (limit 1 nm) and with the Python trace.

```python
from canon_native import CanonModel          # Script/ must be on the path
r = CanonModel(1).spots([-5, 0, 5], 0.0)     # 1 = P1, 2 = P2 (default). A in deg, X in mm
r["chief_mm"], r["centroid_mm"], r["rms_diameter_mm"]
```

**Range:** there is no angle limit. Only the cornea, the lens and the stop limit the light. A blocked spot gives status 4 and NaN. More pose values are possible: `spots(A, X, Y=, Z=, V=, T=)`. P1 uses the lower LED and P2 the upper LED; `canon_rig.py` can select the other one. The comparison with CODE V used all four combinations at 19 poses (A −25 to +25 deg, X −1.5 to +1.0 mm) and at six cases with the other freedoms and the cornea edge. An invalid ray in `trace()` gives NaN: it misses the cornea, is blocked by it, is lost, or goes away from the camera.

**Configure or fit:** [canon_rig.py](../Script/canon_rig.py) has one name for each physical value of the LEDs, the eye and the camera. It drives P1 and P2 together, saves and loads JSON, and fits measured positions. All places are from one origin, in line with the front cornea vertex at A = 0, X = 0 ([p2_canon.h](include/p2_canon.h)).

**Build from source** if the library does not load, or after a source change. This needs CMake 3.18 or later and a C++17 compiler. On Linux:

```text
cmake -S native -B runs/p2_finite/native_build -DCMAKE_BUILD_TYPE=Release
cmake --build runs/p2_finite/native_build
python3 native/tests/check_canon.py --library runs/p2_finite/native_build/libp2_finite.so
```

On Windows, use the build commands above and the file `Release/p2_finite.dll`. Do not use `-ffast-math`.

If the file in `native/bin` does not load, also set `P2_FINITE_LIBRARY` to the file that you built. Python and the tracker take `native/bin` first.

On Windows, close all programs that use the library before `git pull`. Windows does not replace a DLL that is in use.

**After a source change,** make both libraries again in the same commit: build, test with `--library`, copy the file to `native/bin/<platform>/`, and test again without `--library`. `check_canon.py --write-lens` writes `src/canon_lens.inc` from the CODE V model file. Each library contains the SHA-256 of its source, and the test fails if one library is older than the source.

## Rig-independent source and camera configuration

The C++ forward model and inverse solver contain no hardcoded source or camera positions, angles, sensor scales, or channel counts. Configure any rig of `2` to `16` channels using `p2f_source`, `p2f_camera`, `p2f_channel`, and `p2f_rig` in C/C++, or `SourceConfig`, `CameraConfig`, `ChannelConfig`, and `RigConfig` in Python. Each source and camera is specified by its 3D position (`mm`) and CODE V tilt angles `(ade_deg, bde_deg, cde_deg)` in the neutral corneal-apex bench frame (`S2`, `+Z` into the eye, local-to-bench `Rx(-ADE) Ry(-BDE) Rz(-CDE)`), plus each camera's signed rear-nodal-to-sensor scale `sensor_scale_mm` and each channel's reflection surface (`posterior = 0` for P1, `1` for P2).

- In C/C++, call `p2f_create_with_rig(&cornea, &rig, &tracker)` or `p2f_create_biconic_with_rig(&biconic, &rig, &tracker)`. Call `p2f_default_rig(channels, &rig)` (or the 2-argument `p2f_create`) to use the nominal 8-zoom `±35°` XY-cross preset.
- In Python, pass `rig=RigConfig(...)` to `NativeTracker(cornea, rig=rig)`. `Script/p2_finite.py calibrate` writes the active `"rig"` block into `calibrated_cornea.json`, and `NativeTracker.from_file(...)` loads both corneal biometry and rig configuration automatically.

## Independent corneal meridians and rotation axes

Use `BiconicCornea` in Python or `p2f_biconic_cornea` in C and C++ to supply independent X/Y radii and conic constants for each surface. The principal meridians align with the neutral eye's X and Y axes. The physical distance between the front and back vertices is `thickness_mm`. Both surfaces move as one body. Each ray hitting the anterior surface on its way into or out of the cornea sees the same shape. Camera and LED geometry stay in the glasses frame.

```python
from p2_finite_native import BiconicCornea, NativeTracker

eye = BiconicCornea(front_rx_mm=7.90, front_ry_mm=7.66, front_kx=-0.20, front_ky=-0.10,
                    back_rx_mm=6.48, back_ry_mm=6.32, back_kx=-0.32, back_ky=-0.23,
                    thickness_mm=0.55, index=1.36873, ade_depth_mm=12.5, bde_depth_mm=15.3)
with NativeTracker(eye) as tracker:
    xy_mm, visible = tracker.predict([10.0, 8.0, 0.0, 0.0])
```

Depths are measured behind the anterior apex. The ADE rotation (vertical gaze) acts about the X axis at `ade_depth_mm`. The BDE rotation (horizontal gaze) acts about the Y axis at `bde_depth_mm`. For a CODE V check use successive dummy stations at the ADE depth and BDE depth. Their spacings from the reference apex to the cornea are `ade_depth_mm`, `bde_depth_mm - ade_depth_mm`, and `-bde_depth_mm`. The neutral spacing sums to zero. Frame XDE/YDE still specify whole-eye lateral translation. A version-2 subject JSON uses the same rig hash and spot order as version 1, with the thirteen `BiconicCornea` fields in `cornea`. This interface accepts specified biometry. The offline version-1 fit estimates a rotationally symmetric prescription.

The example depths come from a 59-subject study that measured mean rotation-axis depths of 12.5 mm for vertical and 15.3 mm for horizontal movements at ±11.9° eccentricity. These values describe the example eye. [Ohlendorf, Schaeffel and Wahl, 2022](https://doi.org/10.1111/opo.12940)

The independent CODE V check fixed XDE and YDE at zero. The five ADE/BDE pairs in degrees were (0, 0), (10, 0), (0, 10), (10, 8), and (−8, 11). Each pose provided both sensor coordinates for eight spots. The CODE V surface readbacks confirmed each radius and conic constant, including the return pass through the anterior cornea. The table gives the largest absolute **sensor-coordinate difference in nm** across the five gazes. Both reference eyes used the two example pivot depths.

| Corneal surfaces | P1 maximum (nm) | P2 maximum (nm) |
| --- | ---: | ---: |
| Circular meridians | 0.000087 | 0.000846 |
| Independent X/Y radii and conics shown above | 0.000108 | 0.000737 |

Recompute the biconic comparison from the saved CODE V data with the following command in PowerShell.

```powershell
$ref = "runs/p2_finite/asymmetric_reference"
python native/tests/compare_codev.py "$ref/aas_v2.json" "$ref/aas_two_pivot_unequal_12p5_15p3.csv" aas_two_pivot_unequal_12p5_15p3
```

Changing XDE and YDE in `predict` then translates this rigid calibrated eye within the model. The zero-translation CODE V check tests the surface and pivot geometry. The earlier 75 nm translated-frame benchmark used the axisymmetric reference eye.

## What each frame contains

For the nominal 8-zoom `±35°` XY-cross rig, each frame has eight spots in sensor millimetres: `P1Y1/F1, P1Y2/F1, P1X1/F1, P1X2/F1, P2Y1/F1, P2Y2/F1, P2X1/F1, P2X2/F1`. Custom `p2f_rig` / `RigConfig` setups supply `spot_count` (`2..16`) spots in their configured channel order. Mark missing spots with a visibility mask or NaN coordinates. The outputs are ADE and BDE in degrees, followed by XDE and YDE in millimetres. XDE and YDE describe rigid displacement of the eye relative to the rig.

The fit uses each visible centroid individually. At each trial pose the solver predicts the same spots, computes their derivatives, and adjusts the four pose values to minimize squared sensor errors. A model-specific lookup table supplies blind initial guesses. Passing the previous successful pose also gives the solver a nearby starting point. The library can reacquire after a large movement. A rank-deficient observation returns a failure, and a weak but full-rank observation can have large uncertainty. A successful result includes its sensor residual RMS so the caller can assess fit quality. The optional centroid noise is one standard deviation per sensor coordinate.

## Verify or benchmark

```powershell
python Script/p2_finite.py validate --backend native --model runs/p2_finite/calibrated_cornea.json --workers 1
python Script/p2_finite.py benchmark --frames 2048
```

On the test workstation, the ABI-v2 Release build for the 8-zoom `±35°` XY-cross rig took **0.093 ms median** and **0.172 ms at the 99th percentile** for 2,048 continuous frames (`2,047/2,048` within `1 ms`), including Python binding overhead and uncertainty estimation. Blind starts took **0.111 ms median** and **0.229 ms at the 99th percentile**, and model-specific initialization took `14.8 ms` once. In the `75 nm` per-coordinate noise test across all 40 independent off-grid CODE V poses (`480/480` frames solved), the native solver achieved **0.5916 arcmin pooled gaze RMS** (`0.6243'` on the 32 spread poses, `0.4370'` on the 8 aperture-transition poses) and **1.0311 µm pooled 2D translation RMS** (`1.0906 µm` spread, `0.7476 µm` aperture). The same binary reproduced the saved `±60°` two-field biconic CODE V check (`0.000108 nm` P1 max, `0.000737 nm` P2 max) purely through `RigConfig` without recompilation.
