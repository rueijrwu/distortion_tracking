# Current plan

## 23. P2 forward trace in C++, Python binding, and handoff

**Status: plan, 2026-12-30, version 2.** The coordinator reported these user decisions: the C++ code for P2 is approved, then the handoff, the commit and the push. After that the other rig uses the C++ code only. P1 gets its own section and does not delay this part.

**The coordinator reported on 2026-12-30:** the P2 files are in place, and gates 0 to 7 passed on this PC (tracker: 1,000 poses, same bits; 64,882 CODE V rays, at most 7.1e-7 nm).

**New in version 2** (user decision: the built library itself must come from Git, because Git ignores `runs\`): two built libraries in `native\bin\`, a DLL that needs no Visual Studio runtime, one new place in the library search, and a clean-clone test without a build. Changed parts: 23.1, 23.5, 23.6, 23.7, 23.8, 23.10.

In short:

1. One new C++ source file traces P2 through the full Canon lens and the real stop S16. It uses the rules of Section 22, which passed the CODE V gates.
2. The library contains the lens data. They are generated from the model file, not typed. So the library and its thin Python binding work alone: no CODE V, no `canon_p2.py`, no data file and no `runs\` folder.
3. The built library is in Git for Windows and for Linux. The other rig needs no compiler: pull, then run one command. This command checks the library against all 64,882 stored CODE V rays, which are also in Git.
4. The tracker, its interface and its results do not change.

**Trial.** The planner built a complete trial version outside the project and ran all gates of 23.5 on it. "Trial" marks these numbers. They are the basis of the limits. They do not replace the gates on the implemented files.

### 23.1 Files

| File | Change |
|---|---|
| `native\include\p2_canon.h` | new: C interface (23.2) |
| `native\src\canon.cpp` | new: trace, chief ray, stop rays, spot values. About 320 lines |
| `native\src\canon_lens.inc` | new, **generated**: lens data of P2 and the SHA-256 of the model |
| `native\tests\check_canon.py` | new: the only test. `--write-lens` writes `canon_lens.inc` from the model file |
| `Script\canon_native.py` | new: thin binding (NumPy and ctypes), and the command `grid` |
| `native\bin\win-amd64\p2_finite.dll`, `native\bin\linux-x86_64\libp2_finite.so` | new: the built libraries (23.6). Made once, at the end (23.8) |
| `native\CMakeLists.txt` | add `src/canon.cpp` to the library. In the wheel part, install `canon_native.py` as `p2_finite_native/canon.py`. For Visual Studio, put the C++ runtime into the DLL (23.6) |
| `Script\p2_finite_native.py` | `library_path()` also looks in `native\bin\` (23.6). Two lines |
| `pyproject.toml` | add `Script/canon_native.py` to `sdist.include` |
| `codev_finite_pupil\reference\` | new folder: the CODE V reference (23.6) |
| `.gitattributes`, `.gitignore` | the lines of 23.6 |
| `native\README.md`, `Manifest.md`, `Record.md`, `codev_finite_pupil\HANDOFF.md` | text (23.7) |

Not changed: `optics.cpp`, `tracker.cpp`, `p2_finite.h`, `p2_finite.hpp`, the ABI number 2, `Script\canon_p2.py` and the model file.

`canon_p2.py` stays as the validation record. Only the test imports it.

### 23.2 Interface

```c
typedef struct {
    uint32_t struct_size, spot;                 /* sizeof(p2f_canon_lens); 2 = P2 */
    double led_xy_mm[2];
    double thickness_mm[23], curvature_per_mm[23], conic[23];
    double index[23];                           /* medium after the surface */
    double clear_radius_mm[23];                 /* infinity: no limit. [16] is the camera stop */
    double pivot_offset_mm, translation_axis[3];
    double camera_decenter_mm[3], camera_tilt_deg[3];   /* S8, CODE V signs */
} p2f_canon_lens;

typedef struct {
    double launch[2], chief_mm[2], centroid_mm[2], flux_centroid_mm[2];
    double rms_diameter_mm, solid_angle_sr, eye_radius_mm[3];
    int32_t status, validated;
} p2f_canon_spot;

p2f_status  p2f_canon_default_lens(uint32_t spot, p2f_canon_lens *lens);
const char *p2f_canon_model_sha256(void);
p2f_status  p2f_canon_spots(const p2f_canon_lens *lens, uint32_t pose_count, const double *poses, p2f_canon_spot *spots);
p2f_status  p2f_canon_aim(const p2f_canon_lens *lens, const double pose[2], uint32_t count, const double *stop_xy_mm, double *launch, double *weight);
p2f_status  p2f_canon_trace(const p2f_canon_lens *lens, const double pose[2], uint32_t ray_count, const double *launch, double *state, int32_t *ray_class);
```

- **Pose:** A in deg and X in mm, two numbers for each pose. The code makes the S3 values of 22.3 itself. A free S3 pose is not possible, because CODE V did not check one.
- **`p2f_canon_spots`** is the fast function: one result for each pose.
- **`p2f_canon_aim`** gives the launch slopes of the rays through chosen points of S16, and the source solid angle per stop area as a weight. With `p2f_canon_trace` it gives any spot diagram.
- **`p2f_canon_trace`** gives position and direction at S4, S5, S6 and S9 to S22 (`ray_count` x 17 x 6), in the frame of each surface. The direction is the one after the surface.
- **Class:** 0 passed. +k: no crossing or total reflection at surface k. −k: outside the clear radius of surface k, and the ray goes on. The first event counts. From the surface where a ray is lost, all values are NaN.
- **Errors:** the return value is `P2F_BAD_INPUT` for a null pointer, a wrong `struct_size` or an unknown spot. A pose without a complete spot gets `status = P2F_RAY_FAILURE` and NaN. There are no partial results.
- **Threads:** the functions have no state and allocate no memory. Python threads can share the work, because ctypes releases the interpreter lock.
- **Binding:** ctypes, as in the present tracker. It needs no compiler for Python and no new package. A second method for the same library has no advantage here.

**Validity.** CODE V has checked only this case: **P2, S9 = 24.21582086309779 mm, 850 nm, the built-in lens, A from −25 to +25 deg, X from −1.5 to +1.0 mm.**

| Case | C function | Python binding |
|---|---|---|
| Built-in lens, pose in the range | `validated = 1` | returns the result |
| Pose outside the range | calculates, `validated = 0` | `ValueError`, or the result with `allow_unvalidated=True` |
| Any changed lens number, also S9 | calculates, `validated = 0` | the same |

The library compares the complete lens struct with its built-in copy, bit by bit. So a changed number cannot pass as validated.

### 23.3 What the code calculates

1. **Trace.** The rules of 22.4: the crossing on the side that the light comes from (`d·n < 0` at S4 and S5, `d·n > 0` later), and only on the vertex half, `c(1 + K)z < 1`. The conic constant is part of the second rule.
2. **Chief ray.** The start is the mirror law at the sphere of S5 alone, without refraction. It depends only on the pose. Newton steps then aim at the centre of S9 and after that at the centre of S16. No path from the zero pose is necessary.
3. **Proof of the start.** (a) The scan in 22.4 finds only one real ray through the centre of S16 at each of 45 poses. So a ray that passes all surfaces and hits this point is the right one. (b) Trial: at 13,026 poses (0.1 deg and 0.1 mm steps) this start and the path with 8 or 80 steps give the same launch slope within 2.1e-14, and the same chief position on the sensor within 4.4e-7 nm. (c) Gates 4 and 5 compare it with CODE V at 19 poses and with the step path of `canon_p2.py` at 126 poses.
4. **Stop rays.** 96 points: 6 rings (Gauss-Legendre in the area) of 16 points, as set Q of 22.5. Newton steps with central differences, step 1e-6, limit 1e-11 mm on S16, as in Python.
5. **Spot values.** As in 22.6: centroid with equal weight for equal stop area, centroid with the light weight, RMS diameter, solid angle, and the largest radius at S4, S5 and S6.

The vignetting factors are not in C++. They are CODE V sampling settings, not a result of the optics.

**Speed.** Trial: 1.0 ms for each pose in one thread, against 0.1 s in Python. The default grid takes about 3 s. This is sufficient, so this plan has no further optimization. If a later task needs more speed, exact derivatives gave a factor of 2.4 in the trial, and threads are free. Each such change must pass 23.5 again.

### 23.4 Numeric traps

1. **Sign of the camera roll.** S8 has CDE = +0.46 deg, and CODE V uses `Rz(+CDE)`. `frame_from_angles` in `optics.cpp` uses `Rz(−CDE)`. So `canon.cpp` has its own rotation. Do not use the tracker function.
2. **Crossing rule of the tracker.** `hit()` in `optics.cpp` takes the nearest positive distance. The lens path has negative distances. Do not use it here.
3. **Compiler flags.** Use the default flags. Do not use `-ffast-math`: the code finds a lost ray by NaN. Bit equality between compilers is not a requirement.
4. **Lens numbers.** `repr()` writes each double exactly, so `canon_lens.inc` has the same bits as the parsed model. The curvatures are 1/R as calculated by `parse_model`.
5. **Far hits.** A ray that is almost parallel to a plane hits it many metres away. Such a position has few correct digits. The Python comparison uses only positions within 100 mm of the axis.

### 23.5 Gates

`python native/tests/check_canon.py` runs gates 1 to 7. It needs NumPy and tracked files. It writes no file. Without an option it checks the tracked library, and it prints the path of the library. `--library PATH` checks a new build. With `--codev-only` it does not import `canon_p2.py` and leaves out gates 2 and 5.

| Gate | Test | Limit | Trial |
|---|---|---|---|
| 0 Tracker (on this PC, for each tracked library) | `p2_finite_contract` passes. A fresh build of the last commit and the tracked library give the same `linearize`, `predict` and `estimate` results at 1,000 poses with two eyes | same bits | same bits, Windows and Linux |
| 1 Files | The reference files have the hashes in `SHA256SUMS`. The library, the model file, G1 and G2 name one model hash | equal | pass |
| 2 Lens data | `canon_lens.inc` is the text made from the model file. The struct equals the parsed model. The glass indices equal the values that CODE V returned (G1) | same bits | pass |
| 3 CODE V rays | All 64,882 rays: class; position at S4, S5, S6, S9, S16, S22 and direction at S22 | class equal, 1 nm (22.13) | 0 differences, 7.1e-7 nm |
| 4 CODE V pose table | 19 poses: chief ray, both centroids, RMS diameter; solid angle | 1 nm; 1e-6 | 2.3e-7 nm; 1.9e-7 |
| 5 Python | 126 other poses. 33,498 rays of a wide grid with many lost rays. 3,721 rays with small apertures, for the order of the events | class equal, 1e-4 nm | 0 differences, 2.8e-6 nm |
| 6 Planted faults | Wrong roll sign, S9 = 25.37241481075184, one index + 1e-6, cornea conic 0: gate 3 must reject each one | rejected | rejected |
| 7 Interface | Repeat and four threads. Range flag and errors. Wrong struct size, unknown spot. Aimed rays hit their stop points | same bits; as in 23.2; 1e-10 mm | pass |
| 8a Clean clone, no build | Clone the commit into an empty folder. Run gates 1 to 7 with the tracked library only. This PC before the push, on Windows and in WSL. The other rig after the pull | PASS, and the printed path is in `native\bin\` | PASS, Windows and Ubuntu 24.04 |
| 8b Clean clone, fresh build | In the same clone: build from source, run gates 1 to 7 with `--library` | PASS | PASS: Visual Studio 2022, GCC 13.3 and Clang 18.1 |

- **Basis of 1e-4 nm in gate 5.** Both programs use the same formulas, so only rounding remains. The trial gave at most 2.8e-6 nm. The limit is 10,000 times smaller than 1 nm.
- **Faults in the code.** In the trial 13 faults were planted in the source: wrong side at S6 and at S4, vertex half without the conic, no vertex half, roll sign, last event instead of first event, lost ray hides an aperture event, wrong S7 return, light weight without cosine, radius instead of diameter, chief ray aimed at S9 only, range flag always 1, one ring missing. The test finds all 13. If somebody changes the test, repeat this check.
- **Gate 0** needs a one-time comparison script. It is a probe, so put it in `runs\`, not in `Script\` or `native\tests\`.
- **Gate 0 and the runtime.** The static runtime takes `sin`, `cos` and `hypot` from the build tools, not from the Windows of the PC. So the last bits could change once. In the trial they did not: same bits at 1,000 poses. After this change the results no longer depend on the Windows version. If the final library gives other bits, stop and report.
- **Old library in `native\bin\`.** Gates 1 to 4 find it. Trial with two planted files: the library of the last commit fails (no Canon functions). A library with another S9 but the same model hash fails gates 3 and 4. The test does not see an old tracker part, so the rule in 23.6 is necessary.
- **Note for the user.** The library in `runs\p2_finite\native_build` on this PC is from 2026-12-10. `optics.cpp` changed on 2026-12-15. So this library is older than its source. Its results differ from a fresh build by 3e-13 or less. Compare only fresh builds in gate 0. After this change the tracker uses the library in `native\bin\`, so the old one is no longer used.

### 23.6 Git

**Reference** in `codev_finite_pupil\reference\`, 10.73 MB, plain Git. LFS is not used in this repository, and GitHub accepts files up to 100 MB. The files are copies of the G2 run with other names:

| File | Bytes | Content |
|---|---|---|
| `p2_rays.csv.gz` | 10,688,176 | all 64,882 CODE V rays |
| `p2_poses.csv`, `p2_vig.csv`, `p2_compare.csv` | 27,167 | pose table, factors, comparison with the pinhole |
| `p2_G1.json`, `p2_G2.json` | 11,038 | gate results and the six glass indices |
| `SHA256SUMS` | small | one line `hash  name` for each file |

**Built libraries** in `native\bin\`, 0.33 MB, plain Git:

| File | Trial size | Needs |
|---|---|---|
| `win-amd64\p2_finite.dll` | 235,520 bytes | 64-bit Windows. Only `KERNEL32.dll`: no Visual Studio, no redistributable |
| `linux-x86_64\libp2_finite.so` | 97,712 bytes | glibc 2.35 or later (Ubuntu 22.04, Debian 12) and the usual `libstdc++.so.6` |

- **Why Linux too.** `HANDOFF.md` names the other workspace as `/home/aplab/p2` on Linux, and the real recordings are there. A Windows DLL alone does not help that PC. The Linux library costs one more build in WSL on this PC.
- **Folder name.** It is the text of `sysconfig.get_platform()` in Python. So the code needs no table, and a 32-bit Python or an ARM processor does not take a wrong file.
- **Runtime.** Visual Studio puts its runtime into the DLL with one line in `CMakeLists.txt`: `MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"`. This is safe here, because the interface is C and the library frees its own memory. Do not do the same on Linux: the trial with a static `libstdc++` needs glibc 2.38, so it runs on fewer systems.
- **Search order** in `library_path()`: the given path or `P2_FINITE_LIBRARY`; the folder of the module (wheel); `native\bin\<platform>\`; the build folder in `runs\`. So an old build cannot hide the tracked library. Effect: after the pull, the tracker also uses the tracked library.
- **Rule for changes.** If a file in `native\src`, `native\include` or `native\CMakeLists.txt` changes, make both libraries again in the same commit (23.7). Two builds of the DLL have different bytes, because Visual Studio writes the time into the file. So compare results, not hashes.
- **No private data.** The trial files contain no path and no user name. Check this again for the final files.

**`.gitattributes`.** Git on this PC changes line ends (`core.autocrlf = true`). Files that are identified by a hash must keep their bytes:

```text
# These files are identified by their bytes (SHA-256). Git must not change their line ends.
codev_finite_pupil/*.seq -text
codev_finite_pupil/reference/** -text
Script/canon_p2.py -text
native/bin/** binary
```

**`.gitignore`** excludes `*.csv`. Add this exception:

```text
# The CODE V reference of the native tests is tracked
!codev_finite_pupil/reference/*.csv
```

**In the commit:** `.gitattributes`, `.gitignore`, `CURRENT_PLAN.md`, `Record.md`, `Manifest.md`, `pyproject.toml`, `native\CMakeLists.txt`, `native\README.md`, `native\include\p2_canon.h`, `native\src\canon.cpp`, `native\src\canon_lens.inc`, `native\tests\check_canon.py`, `Script\canon_native.py`, `Script\canon_p2.py`, `Script\p2_finite_native.py`, `codev_finite_pupil\HANDOFF.md`, `codev_finite_pupil\p2_canon_model.seq`, the 2 files in `native\bin\`, and the 7 files in `codev_finite_pupil\reference\`.

**Not in the commit:**

| Files | Reason |
|---|---|
| `Lens\p2_finite.1.seq` to `.5.seq`, `Lens\p2_finite_torsion.1.seq`, `codev_finite_pupil\p2_canon.1.seq` to `.4.seq`, `codev_finite_pupil\p2_canon_model.1.seq` and `.2.seq` | numbered backups that CODE V made |
| `codev_finite_pupil\fp_staging\` | Its data files have the same bytes as in the tracked `fp_package_v1.zip`. Its macros have paths of this PC. To run the self-test of `canon_p2.py` on another PC, unpack the zip into this folder |
| `codev_finite_pupil\p2_canon.seq`, `Lens\p2_canon.seq`, `codev_finite_pupil\canon_50.seq`, `Lens\canon_50_Mp82.env` and `.len` | No code uses them. They exist only on this PC. The user decides if they go into a later commit |

Do not use `git add -A`. Add `.gitattributes` and `.gitignore` first, then the listed files by name. Then `git ls-files --eol` must show `attr/-text` for the model, the reference, `canon_p2.py` and the two libraries.

### 23.7 Use, build and handoff text

**Use on the other rig.** It needs Python 3.10 or later and NumPy 1.23 or later. No compiler is necessary. From the project root (`python3` on Linux):

```text
git pull
python native/tests/check_canon.py
```

The first lines show the path of the library: it must be in `native/bin`. The last line must be `PASS`.

**Build from source.** This is necessary only if the tracked library does not load (Linux with glibc older than 2.35, ARM, macOS), or after a change of the source. It needs CMake 3.18 or later and a C++17 compiler. The build folder is in `runs\`, so Git ignores it, and it is never the tracked file.

```text
Windows (Visual Studio 2022):
  cmake -S native -B runs/p2_finite/native_build -G "Visual Studio 17 2022" -A x64
  cmake --build runs/p2_finite/native_build --config Release
  python native/tests/check_canon.py --library runs/p2_finite/native_build/Release/p2_finite.dll
Linux:
  cmake -S native -B runs/p2_finite/native_build -DCMAKE_BUILD_TYPE=Release
  cmake --build runs/p2_finite/native_build
  python3 native/tests/check_canon.py --library runs/p2_finite/native_build/libp2_finite.so
```

To use such a build, set `P2_FINITE_LIBRARY` to its path. Without this variable, Python takes the tracked library first.

**Update of the tracked library.** Four steps for each system:

1. Build as above. For the Linux library on this PC, use WSL and the build folder `runs/p2_finite/native_build_linux`.
2. Run the test with `--library` and gate 0. Both must pass.
3. Copy the file to `native/bin/win-amd64/` or `native/bin/linux-x86_64/`.
4. Run the test again without `--library`. The printed path must be in `native/bin`, and the result must be `PASS`.

**Outline of the new `HANDOFF.md`.** The present sections 1, 1a and 1b are out of date.

1. **Goal and status.** P2 forward model with the full Canon lens: validated in CODE V at 19 poses. C++ library: passed gates 0 to 8. The leakage test is open (23.9).
2. **Use on the other rig.** Pull and run the test: no build. A Python example with `CanonModel().spots(A, X)`, and the unit: `px = mm/0.0055 + (936, 416)`. **The tracker on that rig also uses the tracked library after the pull**, not its own old build. To keep another library, set `P2_FINITE_LIBRARY`. If the tracked library does not load: build from source.
3. **Validity.** The case of 23.2. What happens outside it. A changed lens number is not a validated case.
4. **Model facts to replace.** Hash `8d652d88...` (old: `719A10E9...`). EPD is zoomed: 0.158885 mm (Z1) and 0.0701085 mm (Z2), not 0.0505278. S9 = 24.21582086309779 mm (old: 25.372414811). P2 chief ray at the zero pose: −0.123625306733, −0.725958406701 mm (old: −0.124944189, −0.733586223). `SET VIG` gives factors at every pose; they are sampling settings.
5. **Remove.** The process number 17700, "user review is pending", the instruction to attach to a live CODE V session, and the plan to run Part A and Part C as the next step.
6. **Damaged signs.** Line 3: `?` between the two workspaces (a separator dot). Line 15: twice a minus sign (−81.143489653, −80.768879473). Line 20: twice a minus sign. Line 24: twice an apostrophe. Line 36: twice the arcminute sign (0.0045′ and 0.05′).
7. **Keep.** Sections 2 to 6 of the present file (reader, bench rules, camera data) do not change.

`Record.md` gets a short entry with the gate results of the implemented files. `Manifest.md` gets one line each for `canon_native.py`, `canon_p2.py`, `check_canon.py` and the reference folder. `native\README.md` gets a short part with the use without a build, the build and update steps, the example and the validity.

### 23.8 Order of work

The coordinator reported that the files of step 1 are in place for P2 and that the gates of step 3 passed.

1. Add the files of 23.1. Copy the reference and write `SHA256SUMS`. Run `check_canon.py --write-lens` once, before the build.
2. Audit the new files against this section.
3. Build. Run gate 0 and `check_canon.py`. If a gate fails, stop and report. Do not change a limit.
4. Make the changes of version 2: `CMakeLists.txt`, `library_path()`, `.gitattributes`, and the help text of `check_canon.py` and `canon_native.py`. Audit them.
5. Finish P1 (Section 24). If P1 meets a problem, go on with P2 only.
6. Make both tracked libraries, once, with the four steps of 23.7.
7. Write the texts of 23.7.
8. Commit on the branch `codev-finite-pupil`, with the listed files only. Do not push yet.
9. Gate 8: clone this commit into a folder below `runs\`. Run gate 8a first, before any build in this clone. Then run gate 8b.
10. Push. The coordinator reported that the user asked for this push.
11. The other rig pulls and runs the test. Its last line must be `PASS`. This result decides if that rig may use its library.

The command `python Script/canon_native.py grid` writes one table for the validated range: `runs\canon_native\p2_grid_0.5deg_0.1mm.npz`, 2,626 poses, 0.3 MB. With a cubic spline between the points the trial gave an error below 1e-6 px for the positions and 0.001 µm for the RMS diameter. So smaller steps are not necessary. `--da 0.1` gives 13,026 poses and 1.5 MB. The handoff does not need this run.

**What is specific to P2.** The path (S4 refracts, S5 reflects, S6 refracts), the LED distance of zoom Z2, and the LED position of field F1. All three are numbers in the lens struct. The camera, the stop aim at S16 and the code are the same for P1. So P1 needs a second lens block and its own CODE V reference. Only this PC can make that reference. Until then `p2f_canon_default_lens(1, ...)` returns `P2F_BAD_INPUT`.

### 23.9 Deferred: leakage test with P1 and P2

The user deferred this test and will do it on the other rig. This note keeps the facts. It is not a plan.

**Question.** How much of the real X leakage comes from the finite aperture together with the real Canon lens?

**Definition of 0.504 arcmin** (staged plan, 9.1, 9.2 and 13.1). The reader with two cameras and four spots gives a gaze for each X stop. Subtract the reference and the mean over the X stops of the same recording. The value is the pooled RMS of seven recordings: `rescan +2, +1, -2`, `run24 +1`, `run25 -3`, `run32 +1` and `run33 -3`. `rescan -1` does not count, because of the scratch. The earlier result of 0.0045 arcmin or less used an ideal lens.

**Facts that were checked on this PC:**

1. The real stops (`input/poses.csv`) cover A from −2.69 to +1.96 deg. X goes from −0.40 to +0.40 mm, but `run24` and `run25` go from −1.40 to −0.60 mm.
2. P2: the aperture moves the centroid by a value that changes by −0.029 to −0.031 px from X = −1.5 to +1.0 mm at every A (equal weight; −0.030 to −0.035 px with the light weight). The ideal lens gives only 0.001 px of this. The rest comes from the real lens. It is an almost pure change of scale, 1.43e-4 of the image position (0.0256 to 0.0264 px for each mm, at all 19 poses).
3. A change of scale that is common to P1 and P2 gives almost no gaze error, because the two spots act with opposite signs. So the difference between P1 and P2 decides.
4. The value of 0.10 arcmin from P2 alone is not an upper limit. It divides by the P2 motion of 17.6 px/deg. In a reader with P1 and P2 of the XIMEA camera, one px of one spot gives 7 to 8 arcmin.
5. **Trial estimate** with the Python trace, pinhole reader with the two XIMEA spots, no colour camera: the aperture gives an X pattern of 0.0044 arcmin RMS in the worst of the seven recordings (centroid with the light weight). With S9 = 25.37241481075184 for both spots it is 0.0046. If only one spot moved, it would be 0.027 or less. P1 was not checked in CODE V for this estimate, so it is not a result.
6. The mismatch between S9 and the pinhole is a different effect: about 2.1 px (P1) and 2.3 px (P2) over the same X range. Never count it as leakage from the aperture. The estimate above compares centroid and chief ray of the same lens, so this mismatch is not in it.

**Verdict rule, written before the estimate was calculated.** `raw` is the X pattern of the difference between the gaze from (pinhole + b) and the gaze from the pinhole, with `b` = (centroid − chief)/pixel. `left` is the same after the local fit of the rig numbers (staged plan, 3.5). Take the worst of the seven recordings.

- **Not a cause:** `raw` and `left` are both below 0.05 arcmin (10 % of 0.504), for both S9 values.
- If `raw` is 0.05 or more, the exact `left` with all four spots decides. Below 0.05 means "not a cause".
- **At most a part:** `left` is 0.05 or more in the worst recording, and the pooled value is below 0.148. Then the mean-square error can fall by less than half. "A part" also needs the comparison with the real errors of each stop: the pooled mean square must fall by at least 2 standard errors, and 6 of 7 recordings must improve.
- **Possible main cause:** the pooled value is 0.148 or more. "Main cause" also needs that comparison: the pooled mean square must fall by at least 50 %, and 6 of 7 recordings must improve.
- If the two S9 values give different answers, report both. The decision waits for S9.

The exact reader, its colour rig and the Gaussian-fit code are not on this PC.

### 23.10 Defaults that the user can change, and open risks

| No. | Default | Alternative |
|---|---|---|
| D1 | Reference in `codev_finite_pupil\reference\`, plain Git, 10.73 MB | Git LFS. It needs a setup on each PC |
| D2 | Outside the validated range: C sets a flag, Python refuses unless told otherwise | refuse in C too |
| D3 | Grid step 0.5 deg and 0.1 mm | other steps with `--da` and `--dx` |
| D4 | `p2_canon.seq`, `canon_50.seq` and the `canon_50_Mp82` files stay out of the commit | add them as a record |
| D5 | Built libraries for Windows and Linux in Git, 0.33 MB for each version | Windows only, if the other rig is a Windows PC |

**Open risks:**

1. The library is right for this prescription. CODE V does not show that the prescription matches the real camera (22.15).
2. The operating system of the other rig is not confirmed. The documents name Linux. If it is Linux, its glibc must be 2.35 or later (`ldd --version`). If not, that rig must build from source.
3. The trial tested x86-64 only. On an ARM processor the last digits can differ. The test on that PC decides.
4. The commit makes the CODE V reference and the rig numbers visible to everybody who can read the repository. Check its visibility before the push.
5. The rows of `Record.md` in px use the origin (936, 416) and 0.0055 mm. The library gives mm.

## 22. Check of the P2 forward model with CODE V, full Canon lens (XIMEA)

**Status: plan, revision 6, 2026-12-29. G0 and G1 passed. The first run of G2 failed, so the forward model is not validated yet.** Only one check failed: the vignetting factors, at 18 of 19 poses. The cause is a wrong formula for the predicted factors in revisions 1 to 5 of this plan (22.8). It is not a ray error. All 64,882 rays had the predicted class, and the rays that CODE V completed agree with the Python trace within 6.9e-7 nm (22.13). Revision 6 corrects the formula, so the script changes. Then G0, G1 and G2 must run again. This section governs this CODE V check only. The earlier status text and the sections below it keep their own scope.

Changes in revision 6:

1. **Vignetting factors.** The predicted factors now use the distance from the LED to the entrance pupil of the same pose. Revisions 1 to 5 used the zero-pose distance at every pose (22.8). The predicted factors of 18 poses change. No launch, class, edge, limit or pose changes.
2. **First run of G2.** 22.13 gives its result. The stored CODE V files of this run pass all checks with the corrected formula. This is a test of the correction. It does not replace a new run.
3. **Chief-ray search.** At six poses CODE V did not find the chief ray by itself: 25, 1, 37, 202, 205 and 206. 22.8 tells which results depend on this.
4. **Side of the light at S4 and S6.** CODE V took the right crossing at every pose (22.4). Control ray 8005 does not prove the side of S6. Control ray 8008 tests it (22.7, 22.13).
5. **Verdict.** The sentence now says "tested in CODE V at 19 poses". The report must also give two facts (22.13). The evidence table now has the offline check with poses 49 and 50, and it separates the edges from the factors.
6. **Small script changes from the review of revision 5.** The text now describes them: S3 columns in `p2_poses.csv`, one more check of the clipped rays, one more refused macro, and the removal of an old `G2.json` (22.12, 22.13).
7. The reference for the later C++ code now includes `G2.json` (22.16).

In short:

1. Python computes the start direction of every ray from a target point on the real stop (S16). CODE V traces the same rays at 19 poses. The results do not depend on the EPD.
2. Every CODE V ray must have the predicted class and must agree with the Python trace within 1 nm. At seven poses the staged tables check the pose mapping with data that does not come from this script.
3. At each pose CODE V also runs `SET VIG` in memory. This gives the vignetting factors of the pose. It also tests if CODE V finds the same chief ray and the same edges by itself. Nothing is saved to a lens file.
4. If G0, G1 and G2 pass, the forward model is validated for P2 in the tested range. Then stop and show the user the result.

Terms:

- **Forward model**: the Python ray trace of 22.4 with the lens data of 22.2, the pose mapping of 22.3 and the ray sets of 22.5. From an eye pose (A, X) it computes the P2 rays, the chief ray, the centroid, the RMS diameter and the light through the stop.
- **Predicted**: computed offline with the forward model. CODE V has not confirmed the value yet, unless the text says so.
- **r** = 1.28879093963221 mm, the radius of the stop S16. **C** = the fitted camera pivot, which is the origin of S8 and S9.
- 1 px = 0.0055 mm. 1 nm = 1e-6 mm.

### 22.1 Scope and fixed decisions

1. **Purpose.** The user decided on 2026-12-29: test a limited number of poses within ±25° with CODE V, to validate the forward model. After that, the forward model computes more eye positions. So CODE V is the referee here. It is not the source of the dense results.
2. **Approval.** The coordinator reported on 2026-12-29 that the user approved this validation run, on the condition that the review accepts the script. The approval covers the 15 grid poses, the 4 staged poses, the negative control and the repeats of the zero pose. It does not cover the C++ stage (22.16), P1, or a change of the model file. The script of revision 6 is a changed script, so it needs a new review. The poses, the rays and the macros of the new run are the same as in the first run. The coordinator must confirm that the approval also covers this repeat.
3. **P2 only**: zoom Z2, field F1, upper LED. P1 (Z1/F2, lower LED) is a later stage and needs the user's permission. The two zooms have different source depths, so do not swap these pairs.
4. The only model input is `codev_finite_pupil\p2_canon_model.seq`, as saved on 2026-12-29 15:24:11. Nobody edits, replaces or re-saves it. The script holds the approved hash in one constant:

   `MODEL_SHA256 = "8d652d880ca88fcbe7555df9b4cdfdca88733d8cad2e1db4bea530295f66e1d1"`

   If the user saves the file again, stop. The coordinator updates this constant and the work restarts at gate G0. If only the EPD or the factors changed, only the factor columns of 22.8 change. If S9 or other geometry changed, all predicted values must be computed again.
5. S9 = 24.21582086309779 mm and S21 = −81.14348965346134 mm, as saved. A run with S9 = 25.37241481075184 mm (the calculated entrance-pupil offset) is a separate comparison and needs the user's permission. The S21 variant (−80.768879473 mm) is a separately recorded extra. It needs no new trace (22.12).
6. The LED and the camera stay fixed. A and X move the eye only.
7. The real aperture is S16 with the Canon front group. EPD and the vignetting factors are sampling settings only. EPD is zoomed: 0.158885 mm in Z1 and 0.0701085 mm in Z2. The script reads EPD, the factors and S9 from the file. It does not change EPD.
8. No fit, no `AUT`, no `SET` command except `SET VIG`, and no change to any other lens parameter. S9 still has the code `THC 0` (variable), so an `AUT` run would move it.
9. No eye rotation above 25° in CODE V. The script stops before it runs a macro with |BDE S3| > 25°.
10. Do not use these files as numbers for this run: `p2_canon.seq` and `p2_canon.3.seq` (an older design with a 7.77 mm cornea), `p2_canon_model.1.seq` (the handoff version, EPD 0.0505278, S9 25.37241481075184) and `p2_canon_model.2.seq` (the 15:08 version, EPD 0.07084345).
11. If a gate fails, stop and report. After G2, stop and show the user the result.

### 22.2 The model for P2 (zoom Z2)

| S | Label | Radius, conic | THI after (mm) | Action and data |
|---|---|---|---|---|
| 0 | LED | none | 38.38040736412599 | F1: XOB 0.6738393354968411, YOB 11.56094409395431 |
| 1 | SRC_RC | plane | −14.19053904328213 | launch plane |
| 2 | Corena_ENT | plane | +14.19053904328213 | origin = cornea apex at zero pose |
| 3 | RC | plane | −14.19053904328213 | **pose surface**, XOD 0.6836299138790195 |
| 4 | CorneaF | 7.880402425807968, K −0.2623181731074862 | +0.55 | refract into EYE1 (index 1.484978), CIR 7.0 |
| 5 | CorneaB | 1/0.2415458937198068 (= 4.14), K 0 | −0.55 | reflect inside EYE1, CIR 7.0 |
| 6 | CorneaF_R | same as S4 (`PIK PRO S6 S4`) | 0 | refract out to air, **no aperture** |
| 7 | Cornea_ENT_D | plane | −63.51843190963585 | `RET S2` |
| 8 | CAM_RC | plane | 0 | XDE −88.69910933556768, YDE 0.094534699166976, ADE −0.1499687410190469, BDE −53.60442833998614, CDE +0.4598432158696951 |
| 9 | none | plane | +24.21582086309779 | origin = C |
| 22 | SI | plane | | sensor |

| S | Radius | THI after | Glass after | Index at 850 nm, from CODE V |
|---|---|---|---|---|
| 10 | −34.3 | −4.5 | 1.6228:57. | 1.6136816011848667 |
| 11 | −247.65 | −2.4 | air | |
| 12 | −21.51 | −4.35 | 1.70154:41.2 | 1.6880830387886832 |
| 13 | −40.31 | −0.92 | air | |
| 14 | −78.44 | −1.4 | 1.6727:32.1 | 1.6566693361403213 |
| 15 | −15.32 | −6.75 | air | |
| 16 | plane, stop, CIR 1.28879093963221 | −4.95 | air | |
| 17 | 15.83 | −1.1 | 1.69895:30.1 | 1.6813328684671258 |
| 18 | −135.97 | −5.7 | 1.79952:42.2 | 1.7844976433564883 |
| 19 | 21.24 | −0.15 | air | |
| 20 | −162.15 | −3.0 | 1.72:50.2 | 1.7083235587739705 |
| 21 | 49.97 | −81.14348965346134 | air | |

- `CA APE` is set, so only the apertures in the file block rays: the CIR on S4, S5 and S16. Ray set E confirmed in G1 that S16 clips at its CIR, and that no other stop aperture acts.
- The 7 mm aperture on S5 can never clip P2. The rear sphere has a radius of 4.14 mm, so a ray that is too far out **misses** S5 and counts as a trace failure.
- S6 has no aperture. The largest predicted S6 radius in the range is 4.25 mm, so this has no effect on P2.
- S10–S15 and S17–S21 have no apertures. The model has no lens-barrel vignetting.

### 22.3 Poses and pose mapping

**Poses, 19 in total**

| Pose | A (deg) | X (mm) | From | Purpose |
|---|---|---|---|---|
| 28 | 0 | 0 | staged | zero pose, control rays, set F |
| 25, 30 | 0 | −1.5, +1.0 | staged | grid row A = 0 |
| 201, 202, 203 | −25 | −1.5, 0, +1.0 | new | grid row, largest negative rotation |
| 204, 205, 206 | −12.5 | −1.5, 0, +1.0 | new | grid row |
| 207, 208, 209 | +12.5 | −1.5, 0, +1.0 | new | grid row |
| 210, 211, 212 | +25 | −1.5, 0, +1.0 | new | grid row, largest positive rotation; set F at pose 212 |
| 1, 6 | −4 | −1.5, +1.0 | staged | check of the pose mapping, A and X both nonzero |
| 37, 42 | +2 | −1.5, +1.0 | staged | check of the pose mapping, A and X both nonzero |

- **Order of the run:** 28, 201, 203, 210, 212, 25, 30, 1, 6, 37, 42, 202, 204, 205, 206, 207, 208, 209, 211. The four corner poses come directly after the zero pose. They have the largest angles, and a wrong ray side (22.4) shows there first.
- The staged poses are the rows of `codev_finite_pupil\fp_staging\input\poses.csv` (columns `A_deg`, `X_mm`). This file and the other staged files do not change. The script defines poses 201 to 212 itself.
- No other pose is necessary. The largest radii, incidence angles and spots of the whole range are at or next to these poses (scan in 22.13). The poses also include every case of 22.4 with two allowed crossings.

**Mapping.** For A in degrees and X in mm, set all four values at every pose:

```
XDE S3 = X * 0.9992797235760056
YDE S3 = X * 0.0011054350657949403
ZDE S3 = X * (-0.037931676250558925)
BDE S3 = +A
```

ADE and CDE of S3 stay 0. XOD, THI S2, THI S3 and all other lens data stay as saved.

**Derivation**

1. The staged plan, section 2.3, defines the pose as `q = c + Ry(A)·(v − T − c)`, with `c = (0.6836299138790195, 0, 14.190539043282126)` and `T = t0 + X·uX`. `uX` is in `rig.json`. The recorded pivot and translation axis are therefore `c` and `uX`.
2. CODE V Lens System Setup manual, chapter 10: ADE is left-handed about +X, BDE is left-handed about +Y, CDE is right-handed about +Z. The order on one surface is decenter, move to the offset point (XOD, YOD, ZOD), tilt ADE, BDE, CDE, surface, then THI. The local-to-parent rotation is `M = Rx(−ADE)·Ry(−BDE)·Rz(+CDE)` in standard right-handed matrices.
3. The S2 frame is the bench frame minus `t0`, with parallel axes. With `BDE = +A`, CODE V puts cornea point `q` at `X·uX + c + Ry(−A)·(q − c)` in the S2 frame. This is the exact inverse of step 1. The decenter acts first. Then the eye turns about the offset point, which is on the pivot because THI S2 = +14.19053904328213 and THI S3 = −14.19053904328213.
4. The camera stays fixed. S7 has `RET S2`. The manual says that RET returns to the local system of the earlier surface and cancels the tilts, decenters and thicknesses in between. The LED and S1–S2 come before S3, so they do not move either.

**Evidence**

- **Offline, all 50 staged poses.** The trace with these rules reproduces `expected\C3_rays_P2.csv` and `expected\C5_spots_P2.csv` (10,592 rays): S4, S5 and S6 within 1e-12 mm, the S9 plane within 5e-11 mm. This test stays in G0. Its poses 49 and 50 have A = −40° and +40°, with X = 0. They are the only data from another source with an angle beyond −4° to +2°. So they stay in this offline test, although they do not run in CODE V.
- **CODE V, zero pose.** In G1 the 61 staged rays agree within 3.9e-5 nm. The zero pose cannot find a mapping error.
- **CODE V, first run of G2.** At poses 28, 25, 30, 1, 6, 37 and 42 the 61 staged rays agree with the staged table within 3.9e-5 nm. At poses 1, 6, 37 and 42 both A and X are not zero. So CODE V applies XOD with a nonzero BDE as the manual says (Q1).
- **Poses 201 to 212.** CODE V gets the same four S3 values as the trace. The agreement there shows that both apply the same rules at large angles. It does not test the four formulas above.

Predicted size of a mapping error, smallest value over poses 1, 6, 37 and 42:

| Wrong mapping | Error at S6, same launch (mm) | Error of the P2 chief at S22 (px) | Error at zero pose |
|---|---|---|---|
| BDE = −A | 1.3 | 69 | 0 |
| X sign reversed | 0.69 | 172 | 0 |
| Both signs reversed | 0.25 | 32 | 0 |
| ADE used for A | 0.84 | 62 | 0 |
| XOD = 0 | 0.013 | 2.9 | 0 |
| XOD sign reversed | 0.025 | 5.8 | 0 |
| Pivot depth 13.8 mm | 0.020 | 1.1 | 0 |
| Pivot depth wrong by 0.01 mm | 0.0005 | 0.027 | 0 |
| YDE and ZDE omitted | 0.019 | 4.6 | 0 |
| ZDE sign reversed | 0.040 | 9.2 | 0 |
| YDE omitted | 0.0013 | 0.15 | 0 |
| Translation applied after rotation | 0.019 | 4.2 | 0 |
| Camera moves with the eye (RET fails) | **0** | 1.8 | 0 |

The check limit is 1 nm, which is at least 500 times smaller than every S6 error above except the last. S6 cannot find a RET failure. So the check must include the S9 position and slope, which are in camera axes.

### 22.4 The Python trace

The script contains its own ray trace of the P2 path. It computes the launch of every ray, and it is the forward model that CODE V checks. It does not use any CODE V result except the six indices of 22.2.

**Frames.** World axes = S1 axes, origin = S1 vertex. `Ok` is the origin and `Mk` the rotation (columns = local axes) of surface k.

```
O1 = 0; M1 = M2 = I; O2 = O1 + (0,0,THI1)
P  = O2 + (0,0,THI2) + (XDE3,YDE3,ZDE3) + (XOD,0,0)
M3 = Rx(-ADE3)·Ry(-BDE3)·Rz(CDE3);  O3 = P - M3·(XOD,0,0)
O4 = O6 = O3 + M3·(0,0,THI3);  O5 = O4 + M3·(0,0,0.55);  M4 = M5 = M6 = M3
O7 = O2; M7 = I
O8 = O9 = O7 + (0,0,THI7) + (XDE8,YDE8,ZDE8);  M8 = M9 = Rx(-ADE8)·Ry(-BDE8)·Rz(CDE8)
O10 = O9 + M8·(0,0,THI9);  O(k+1) = Ok + M8·(0,0,THIk) for k = 10..21;  M10..M22 = M8
local point = transpose(M)·(p - O);  local direction = transpose(M)·d
```

**Launch.** The ray starts at the LED `(XOB, YOB, −THI0)` with direction `(tx, ty, 1)`, normalized. The S1 point is `x1 = XOB + THI0·tx`, `y1 = YOB + THI0·ty`. All rays of one LED use this form.

**Surface.** Move the ray to the local plane z = 0 first. Then, with `c = 1/R`, origin `(x, y, 0)` and unit direction `(dx, dy, dz)`:

```
a = c(dx² + dy² + (1+K)dz²);  b = c(x·dx + y·dy) - dz;  e = c(x² + y²);  no hit if b² < a·e
s = e / (-b + sqrt(b² - a·e)) at S4 and S5;  s = e / (-b - sqrt(b² - a·e)) at every later curved surface
hit = (x, y, 0) + s·(dx, dy, dz);  no hit if c(1+K)·z >= 1 at this point
normal ∝ (c·x, c·y, c(1+K)z - 1) at the hit point
reflect: d - 2(d·n)n
refract: turn n so that q = d·n > 0; m = n1/n2; d' = m·d + (sqrt(1 - m²(1 - q²)) - m·q)·n;  TIR if the root is not real
```

**Which crossing.** A line can cross a curved surface twice. The trace uses two rules, for curved surfaces only:

1. **Side of the light.** The light reaches S4 and S5 from the −z side and every later surface from the +z side, because S5 is the mirror. The two formulas for `s` give d·n < 0 at S4 and S5 and d·n > 0 later. So they select this side.
2. **Vertex half.** The hit must lie on the half of the surface that contains the vertex: z below 10.6827 mm on S4 and S6 and below 4.14 mm on S5. This is a documented CODE V rule (Lens System Setup manual, "Designating the Ray Intersection Side").

A ray without a hit at surface k gets the class +k, and all its later coordinates are NaN. The planes S9, S16 and S22 have no such rule. The path from S9 to S10 is negative by design, because S9 is only a reference plane. The step to z = 0 only keeps the digits. It does not select the crossing.

These rules were written when the codes of control rays 8004 and 8005 were known. Rays 8006, 8007 and 8008 were then predicted, and CODE V returned the predicted codes in G1 (22.7).

**Two allowed crossings near ±25°.** At large angles a line can cross S4 or S6 twice on the vertex half:

| Surface | Angles with two allowed crossings | Poses of the run | Right side | The unused crossing |
|---|---|---|---|---|
| S4 | A < −22.6° (X −1.5); for X 0 and +1.0 only outside the range (A < −25.04° and < −26.7°) | 201: all rays | NEG (d·n < 0) | 14.2 mm further along the ray, 9.16 mm from the axis |
| S6 | A > +12.1° (X −1.5), A > +11.7° (X 0), A > +11.5° (X +1.0) | 207, 208, 209: 501, 1216 and 1713 of 2,863 rays; 210, 211, 212: all rays | POS (d·n > 0) | 13.4 to 14.9 mm behind the S5 hit, against the light |

- S5 and the lens surfaces have only one allowed crossing at all angles in the range.
- The two crossings of a convex surface have opposite signs of d·n. So rule 1 always leaves one of them. **The forward model has no ambiguity here.**
- In CODE V a side setting (`SID`) decides. So this is a risk of the CODE V run only.

What the manual says about `SID`: `NEG` means d·n < 0 and `POS` means d·n > 0. Without an entry, the side follows from the ray along the object Z axis ("gut ray") or from the chief ray of the first field. If only one crossing is allowed, CODE V takes it, even if it violates the setting. A surface with `PIK PRO` gets the side information of its source surface. For a dummy surface (the same material on both sides) CODE V ignores the default side. It then typically takes the crossing that is closest to the vertex. The name of this case is `DEF`.

What this means here:

- The model has no `SID` entry. S6 has `PIK PRO S6 S4`, but S4 needs `NEG` and S6 needs `POS`. So the pickup could give S6 the wrong side.
- **Result: CODE V took the right crossing at S4 and S6 at every pose (Q15).** The classes of the rays show it:
  - S6, zero pose: ray 8008 returned +10 in G1. With the wrong side it returns +6.
  - S6, large angles: at poses 207 to 212 all 17,044 rays with two allowed crossings had the predicted class. With the wrong side each of them gets another class.
  - S4: all 2,863 rays of pose 201 had the predicted class. With the wrong side each of them gives −4.
- Ray 8005 does not prove the side of S6. One reading of the CODE V rules gives +6 with either side (22.13).
- A wrong side gives another class to every ray of the bundle that it changes. So it cannot give a wrong pass (22.13).
- **The list of `SLI S4..6 ALL`.** After each block of explicit rays the script sends this read-only command. The reply was always the same: S4 `NEG`, S5 `POS`, S6 `DEF`, all as defaults. The list does not describe Z2, because in Z2 the light reaches S5 from the −z side. So the side of S5 is `NEG` there (d·n from −0.96 to −0.91 for all rays). `POS` fits Z1, where S4 is the mirror. That the list shows Z1 is an inference: the list names no zoom, and S5 is a dummy in Z1 too, but the list does not call it `DEF`.
- So `DEF` gives no information about S6 in Z2, where S6 is not a dummy. Also with the rule for `DEF` the crossing would be right: at the 17,044 rays the right crossing is at most 4.5 mm from the vertex, and the other one is at least 12 mm from it. No check uses the list.

**Indices.** The trace uses the six indices of 22.2. CODE V returned the same values for `(IND Sk Z2 W1 ABS)` in all four G1 attempts. No number was fitted to them, and these tests support them:

- They reproduce the magnification 0.8268 of `canon_50.seq` (object distance 85.78841664195264 mm), the entrance pupil 25.37241481075184 mm behind S10, and the paraxial scale S = −92.07417459634213 mm, all within 3e-14.
- They put 16 saved edge rays of P1 and P2 on the edge of S16 within 2.0e-10·r, and they give the handoff chief rays within 3.1e-4 nm.
- With the dispersion rule of the CODE V manual for `nd:Vd` glasses, they give the catalog indices at 850 nm of Schott PSK3, BaLF50, SF5, SF57 and SF59 within 1.4e-6. The manual gives no formula, so the form of the curve is inferred: the partial dispersion is a polynomial of degree 5 in Vd.
- The recorded values alone allow errors up to 1.5e-6 at S10, S12 and S14 and up to 2e-5 at S17, S18 and S20. With the catalog test the bound is 4e-7.

The six OHARA glasses with the same nd and Vd differ from these indices by 1.9e-5 to 1.3e-4. This is the difference between a fictitious and a real glass. It is not an error.

**Aiming, in Python only**

1. Start at the zero-pose launch in the table below.
2. Go to the wanted pose in equal steps of A and X: 8 steps for |A| ≤ 10°, 80 steps for larger angles. At each step solve for the launch that crosses the **S9 plane at (0, 0)**. No lens surface is involved.
3. At the final pose solve for the launch that crosses **S16 at (0, 0)**. This is the chief ray.
4. For every other S16 target start from the chief ray plus the linear step, then iterate.
5. Use Newton steps with central differences (1e-6 in tangent). Stop at a residual below 1e-11 mm. Do not accept NaN and do not try random seeds.

Do not aim directly at S16 from the previous pose. At pose 1 the seed ray leaves the lens and the solution fails.

**There is one chief ray at each pose.** A scan of 45 poses in the range (15 angles, 3 values of X; S4 radius up to 9.1 mm in steps of 0.01 mm, every 1°) finds exactly one real ray through the centre of S16, and it is the chief ray of this plan. This is the result of a scan, not a proof. The "second P2 ray" of revisions 1 to 3 is a virtual ray, and CODE V rejects it (control ray 8005).

**Test values.** Zero pose, P2 chief ray, local mm. CODE V confirmed these values in G1 within 4.8e-7 nm:

| Item | Value |
|---|---|
| Launch tx, ty | −0.086409071211822, −0.433784452295350 |
| S1 x, y | −2.642576017568659, −5.087879893365484 |
| S4 x, y, z | −1.433102682940918, 0.983829021792316, 0.193474641758183 |
| S5 x, y, z | −1.426748479665788, 0.760582875083059, 0.328766280336281 |
| S6 x, y, z | −1.922553637504681, 0.787014935565038, 0.277421034346534 |
| S9 x, y | 0.001554125801795, 0.009126211458280 |
| S9 slopes L/N, M/N | 0.001342685753714, 0.007884583150698 |
| **S22 x, y (P2 baseline)** | **−0.123625306733, −0.725958406701** |

Nine of the 19 poses. The centroid uses equal stop area (22.6). G0 checks these rows. The CODE V rays of the first G2 run give the same values at all nine poses, within 1e-12 mm and 1e-6 µm.

| Pose | A (deg) | X (mm) | Launch tx | Launch ty | Chief S22 x (mm) | Chief S22 y (mm) | Centroid x (mm) | Centroid y (mm) | RMS diameter (µm) |
|---|---|---|---|---|---|---|---|---|---|
| 28 | 0 | 0 | −0.086409071211822 | −0.433784452295350 | −0.123625306733 | −0.725958406701 | −0.123726784914 | −0.726079786233 | 7.827630 |
| 1 | −4 | −1.5 | −0.169103493628641 | −0.432166098496449 | 1.006289319694 | −0.740228094642 | 1.006347699082 | −0.740351292951 | 31.621634 |
| 6 | −4 | 1.0 | −0.075755127453398 | −0.432736261129456 | −0.198039371197 | −0.719583117389 | −0.198146990157 | −0.719703557931 | 9.157051 |
| 37 | 2 | −1.5 | −0.129029503328340 | −0.433761952101754 | 0.403510502905 | −0.737182891430 | 0.403479793065 | −0.737305789564 | 18.801637 |
| 42 | 2 | 1.0 | −0.035401700454318 | −0.434436506563844 | −0.782134278849 | −0.715679977272 | −0.782329537318 | −0.715799969839 | 20.979455 |
| 201 | −25 | −1.5 | −0.292271156583890 | −0.414702313422757 | 3.603193664413 | −0.744300621095 | 3.603627931092 | −0.744424101562 | 67.160147 |
| 203 | −25 | 1.0 | −0.202204393287323 | −0.414959731782526 | 2.325008876590 | −0.726179621606 | 2.325272232603 | −0.726300814962 | 30.729929 |
| 210 | 25 | −1.5 | 0.024865281863060 | −0.424908803265535 | −1.242422882300 | −0.720387347156 | −1.242705881435 | −0.720508839772 | 46.563979 |
| 212 | 25 | 1.0 | 0.116754775869854 | −0.425966782255215 | −2.372190532938 | −0.696447714363 | −2.372633458020 | −0.696565838758 | 80.557669 |

**Checks of this trace against CODE V numbers that already exist**

1. The current file holds the factors that CODE V fitted at the zero pose with the current S9. The trace predicts all four P2 factors within 1.5e-10, with the bundle edge exactly at r. This tests the eye, S8, S9 and the front lens group up to the stop.
2. With S9 set to 25.37241481075184 the trace gives the P2 chief −0.124944188991, −0.733586222801 mm. The handoff value for `p2_canon_model.1.seq` is −0.124944189, −0.733586223 mm. This value belongs to that old version only. It is **not** a baseline for this run.
3. **G1, attempt 3, zero pose.** All 2,931 rays have the predicted class. The 2,924 rays of the sets C, B, Q, T, D, E, V and G agree with the trace within 3.4e-7 nm at S4, S5, S6, S9, S16 and S22. This includes the 314 rays that S16 clips. **Measured P2 baseline:** chief ray −0.123625306733047, −0.725958406701476 mm (pixel 913.5227, 284.0076); centroid −0.123726784914, −0.726079786233 mm; RMS diameter 7.82763 µm. `RMSSPOT` gives 7.82594 µm. G1 attempt 4 and both zero poses of G2 returned the same rays, bit for bit.
4. **G2, first run, 19 poses.** Every ray has the predicted class. The largest deviation from the trace is 6.9e-7 nm, at pose 201 (22.13).

### 22.5 Launch method and ray sets

**Python computes the launch of every ray from the target point on S16. CODE V traces that launch.** `RAYSIN` gives the coordinates. `RAYTRA` with aperture check gives the signed status. This does not use EPD, the factors or CODE V's chief-ray search. S16 is therefore sampled evenly at every pose.

| Set | Ray id | Rays | Points | Poses | Use |
|---|---|---|---|---|---|
| C | 0 | 1 | S16 centre | all | chief ray |
| Q | 1001–1096 | 96 | 6 rings × 16 angles on S16 | all | centroid and RMS diameter |
| T | 2001–2036 | 36 | 3 rings × 12 angles on S16 | all | convergence of Q |
| D | 3001–4257 | 1257 | square grid on S16, step r/20 | all | sensor intercepts, clipping, transmission |
| E | 5001–5072, 5101–5172 | 144 | 72 angles at 0.999 r and at 1.001 r on S16 | all | proves that S16 clips at its CIR, all round |
| V | 6001–6072 | 72 | outline of the four-edge ellipse | all | shows how well the `SET VIG` ellipse matches S16 |
| G | 20001–21257 | 1257 | grid 10 % larger than the four-edge ellipse | all | finds the real limiting surface (22.8) |
| B | 7001–7061 | 61 | staged rays | 28, 25, 30, 1, 6, 37, 42 | pose mapping check (22.13) |
| F | 10001–15025 | 5025 | square grid on S16, step r/40 | 28 and 212 | convergence of D |
| K | 8001–8008 | 8 | control rays (22.7) | 28 | proves that the classes work |

One pose has 2,863 rays without the sets B, F and K. The 19 poses have 64,882 rays. The ray list of a pose depends only on the pose, not on the gate.

- **Q and T:** ring radius `r·sqrt((x_i + 1)/2)`, with `x_i` the Gauss–Legendre points for 6 (or 3) rings. Angles `(j + 0.5)·360°/16` (or 12). Weight = Gauss weight/2, divided by the number of angles. The weights add up to 1.
- **D:** the rows of `input\pupil_dense.csv` divided by 1.7857142857142858, times `r·(1 − 1e-6)`. Twelve grid points lie exactly on the edge. Without the small reduction, rounding would clip some of them.
- **F:** the points `(i, j)·r/40` with whole numbers i and j and `i² + j² ≤ 1600`, times `(1 − 1e-6)`.
- **Predicted edges** (needed for V and G): starting at the chief launch, go along +ty, −ty, +tx and −tx until the S16 radius is r. The four distances are `hy+, hy−, hx+, hx−`.
- **Ellipse scale** `q = 1 − 1e-6` for V, G and the fill numbers of 22.8. Without it, the four rays of set V on the axes would lie exactly on the edge of S16, and rounding would decide their class.
- **V:** `t = t_chief + q·(hx·cosθ, hy·sinθ)`, θ every 5° from 0°. Use `hx+` or `hx−`, `hy+` or `hy−` by the sign of cosθ and sinθ.
- **G:** `t = t_chief + 1.10·q·(hx·u, hy·v)`, with `(u, v)` = the rows of `pupil_dense.csv` divided by 1.7857142857142858. Points with `1.10·sqrt(u² + v²) ≤ 1` are inside the ellipse.
- **B:** `t = (bench_x − 0.22584088595733937, bench_y − 11.544304482357505)/24.1165046392973`, from the 61 rows of the pose in `C3_rays_P2.csv` with `Df = 109.41887212250494`.

Do not take the main results from `SPO`. It needs CODE V's own chief-ray search, gives only summary values and does not separate clipped rays from failed rays. `RMSSPOT` uses the same method and serves as a cross-check.

### 22.6 Definitions of the results

- **Chief ray**: the ray from the LED through the centre of S16 at that pose. It is not the ray through C, and not the ray that was the chief ray at the zero pose. CODE V's own `R1` has the same definition (manual: "iterated such that it hits the center of the stop surface").
- **Centroid (AREA, main result)**: `Σ w·xy / Σ w` over set Q. Equal weight for equal stop area. The handoff names this as the geometric baseline.
- **Centroid (FLUX, second result)**: the same with `w × |det ∂(tx,ty)/∂(x16,y16)| × (1 + tx² + ty²)^(−3/2)`. This is equal light per solid angle at the LED. Take the derivative from the Python trace. Predicted change against AREA in the run: at most 0.008 px and 0.01 % of the diameter.
- **RMS spot diameter**: `2·sqrt(Σ w·|xy − centroid|² / Σ w)`.
- **Transmission** `T_stop`: number of passing D rays divided by 1257. The denominator is always the full stop. A stop point with no ray counts as not passed. Predicted: 1.0000 at all 19 poses.
- **Collected solid angle** `omega_sr`: `(π·r²/1257)·Σ |det ∂(tx,ty)/∂(x16,y16)|·(1 + tx² + ty²)^(−3/2)` over the passing D rays. **Use this to compare the light between poses.** It contains no EPD and no factor. It is 3.07568e-6 sr at the zero pose. Predicted: 0.912 to 1.004 of that in the range.
- **If any Q or D ray does not pass at a pose**, set Q is not valid there. The script then uses the passing D rays, adds set F and traces the pose again. The trace predicts that this does not occur.

These definitions use the real stop only. Clipping by S16 or a gap at its edge in the `SET VIG` bundle cannot bias the centroid or the transmission.

### 22.7 Clipping and failures

Give each ray one class from the `RAYTRA` return value `rt`. It reports the first event along the path.

| Class | Condition | Meaning |
|---|---|---|
| PASS | rt = 0 | reached S22 |
| STOP | rt = −16 | clipped by the stop |
| CORNEA | rt = −4 or −5 | clipped by a 7 mm cornea aperture (−5 cannot occur for P2) |
| FAIL n | rt = +n | trace failure at surface n: missed surface (this includes a crossing beyond the vertex half) or total reflection |
| NOLAUNCH | none | Python found no ray to this stop point |
| OTHER | any other value | stop and investigate |

- Report the counts per class and per set. Do not add them together.
- `RAYSIN` must agree: rt = 0 needs RER = 0 and BLS = 0. rt = −n needs BLS = n; RER can then also show a failure at a later surface, as for control ray 8001. rt = +n needs RER = n and BLS = 0.
- `RAYSIN` goes on after an aperture. So a ray that S16 clips still has coordinates to S22, with RS = RER = 0 and BLS = 16. The 1 nm check uses them.
- Set D lies inside S16, so its STOP count is 0 by construction. The information on stop clipping comes from sets E, V and G.
- Also count, as flags and not as clipping: S6 radius above 7.0 mm, and any of the S4, S5, S6 radii above 4.10 mm and above 4.50 mm. Predicted for set D: 0, except that all rays of poses 211 and 212 exceed 4.10 mm at S6 (22.15).

Control rays at the zero pose, to prove that the classes work:

| Id | Launch tx, ty | Expected rt | CODE V, attempt 4 | Shows |
|---|---|---|---|---|
| 8001 | −0.024093438682, −0.163042920819 | −4 | −4 | S4 radius 7.001 mm is clipped |
| 8002 | −0.024095806275, −0.163130460534 | +5 | +5 | S4 radius 6.999 mm is not clipped; the ray then misses the rear sphere |
| 8003 | 2.913590928788, −0.433784452295 | +4 | +4 | misses the front cornea |
| 8004 | −0.025599901015, −0.230261964078 | +5 | +5 | crosses S5 only beyond the vertex half (22.4) |
| 8005 | 0.134866344994798, −0.349096982805211 | +6 | +6 | virtual ray: after S5 it moves away from S6. It does not prove the side of S6 (22.13) |
| 8006 | −0.0279, −0.4779 | +10 | +10 | real ray through the cornea vertex. It leaves the eye, but it passes the centre of the S10 sphere at 102 mm (radius 34.3 mm) |
| 8007 | −0.0399, −0.5511 | +6 | +6 | real ray with total reflection at S6: incidence 49.95°, critical angle 42.33° |
| 8008 | −0.114, −0.422 | +10 | +10 | **test of the side of S6:** real ray with two allowed crossings at S6. It misses the S10 sphere (64.4 mm from its centre). With the wrong side the code is +6 |

- 8006, 8007 and 8008 were true predictions. CODE V returned the predicted codes. The codes of 8001 to 8007 were the same in attempts 3 and 4.
- The code of 8005 was an observed value in revision 4. The manual does not explain it completely: it also says that a single allowed crossing is taken even if it violates the side setting. Read literally, this would give 0 (Q14). Two other readings explain +6 (22.13). No result depends on it.

Every check that compares classes with the trace:

| Gate | Rays | Predicted classes |
|---|---|---|
| G1, G2 | 8 control rays | table above |
| G1 | sets C, B, Q, T, D, E, V and G of pose 28: 2,924 rays | only PASS (2,610) and STOP (314) |
| G2 | all sets of the 19 poses without the control rays: 64,874 rays | only PASS (58,853) and STOP (6,021) |
| G2 | negative control: 62 rays | all +6 |

The last zero pose compares CODE V with CODE V.

### 22.8 Vignetting at each pose with `SET VIG`

`SET VIG` is the vignetting record of each pose. It runs in memory at every pose, after the explicit rays (macro B, 22.11). It fits the bundle to the apertures again, so the zero-pose factors are not carried to other poses. The result is never saved to a lens file.

**How it works (CODE V manuals)**

- It moves the four reference rays R2 to R5 (+Y, −Y, +X, −X) until each one lies "just inside the most limiting of the surface apertures". It finds only these four edges. It has no term for a rotated bundle.
- It uses the apertures that `CA` selects. Here these are the CIR on S4, S5 and S16.
- A factor is `1 − h·L/(EPD/2)`. `h` is the half-width of the bundle on that side in launch tangent. `L = THI S0 + ENP` is the distance from the LED to the paraxial entrance pupil **of that pose** (see below). Each factor refers to the EPD of its own zoom.
- It does not recognize decentered **apertures**. This model has none. For tilted and decentered **surfaces** the manual gives no limit, but it warns that the reference rays "may no longer represent the system well" and asks for a check of the used bundle. Set G is this check.
- The manual gives no tolerance for the command. In the first run of G2, R2 to R5 landed within 1.4e-10·r of the edge of S16 at all 19 poses. The factors saved in older files put some of these rays slightly outside the edge, so `BLS` can be 16 for R2 to R5. Do not use their `BLS` in a check.
- **The ellipse is an assumption, not a result of `SET VIG`.** `AUT` takes the bundle as an ellipse from the factors. `SPO` and the other image options do not. They clip a grid at the real apertures.

**The distance L of a pose.** Trace two paraxial rays from S1 to S16, with a negative index after the reflection at S5: `y16 = a·y1 + b·u1`, `L = THI S0 + b/a`. The axial distance from one surface to the next is the z coordinate of the next vertex in the frame of the first surface. Only two of these distances differ from THI (`s = sin A`, `c = cos A`):

```
S2 to S3:  THI2 + ZDE3 - XOD·s
S6 to S7:  THI2·(1 - c) + (XDE3 + XOD)·s - ZDE3·c        (S7 has RET S2)
```

At the zero pose both distances are equal to THI, and L = 26.29259754245297 mm. Over the 19 poses L goes from 25.9642 mm (pose 212) to 26.6372 mm (pose 201).

- **Error in revisions 1 to 5.** They ignored all tilts and decenters. So they used the zero-pose L at every pose. The predicted factors were wrong by up to 0.0131, and the first run of G2 failed.
- **Basis of the new rule.** The manual says that first-order data ignore tilts and decenters, except at a `RET` surface. There CODE V transforms the sum of the axial thicknesses, to shift the reference along the Z axis. The manual also says that ZDE acts as an additional thickness. It does not give the terms with XOD and XDE3. These terms are inferred.
- **Evidence for the new rule.** It has no fitted number. It gives the CODE V value of `ENP` at all 19 poses within 2e-14 mm. The largest error of every other rule that was tried is at least 1.4e-3 mm. But the rule was found with the `ENP` values of the first run. So a new run at the same poses is not a blind test of it.
- **What the factor check shows.** The script computes L itself. It does not take `ENP` from CODE V. So the check compares the CODE V factors with the predicted edges and the predicted L. An error of 3e-5 mm in L is enough to fail it. If the script took `ENP` from CODE V, the check would show only the definition of a factor.
- **The factor check does not test the rays.** The edges have their own check (half-widths). It does not use L, and it passed at all 19 poses in the first run.

**What a factor means**

- A factor is relative to the chosen circular EPD. It is **not** the fraction of light lost. The same edge ray gives VUX = 0.280 with EPD 0.0701085, 0.001 with EPD 0.0505278 and 0.495 with EPD 0.1.
- From the LED the stop looks like an ellipse. At the zero pose its width in X is 0.718 of its width in Y. The EPD fits the Y width, so VUX and VLX near 0.28 show only this shape.
- The manual defines vignetting as clipping on surfaces **other than the stop**. In this sense the predicted vignetting of P2 is zero in the whole range. S16 is always the limit.
- **A small negative factor is not an error.** It means that the bundle is wider than the EPD circle on that side, here at most 2.1 %. Only VUY and VLY become negative: both at poses 25, 1, 37, 201, 204, 205 and 207, and only VUY at pose 28 (−5.8e-6). The largest one is −0.0213 at pose 204. Do not change the EPD for this.

**Solid angle from the four edges.** With the launch tangents of the CODE V reference rays: `hx+ = tx(R4) − tx(R1)`, `hx− = tx(R1) − tx(R5)`, `hy+ = ty(R2) − ty(R1)`, `hy− = ty(R1) − ty(R3)`,

`omega_vig = (π/4)·(hx+ + hx−)·(hy+ + hy−)·(1 + tx(R1)² + ty(R1)²)^(−3/2)`

This does not depend on the EPD. It is the solid angle of the four-edge ellipse. Report it next to `omega_sr`, which is the solid angle of the real stop.

**Fill of the stop.** `ell_clip` is the part of the four-edge ellipse that S16 clips. `ell_unfilled` is the part of the stop bundle that lies outside the ellipse. Compute both in Python, with the four half-widths that CODE V returned: points `t_chief + q·(hx·u, hy·v)` with q from 22.5, u and v from −1.10 to 1.10 in steps of 0.005, `u² + v² ≤ 1.10²`, equal weights. `ell_clip` = clipped points inside the ellipse divided by all points inside. `ell_unfilled` = passing points outside the ellipse divided by all passing points. In CODE V, set V confirms the outline and set G confirms the counts at every pose.

**Predicted results.** "Outline" is the S16 radius along the four-edge ellipse. Its smallest value is at 315° and its largest at 225°. The last count columns are for set G. Only the factors have changed since revision 5. The CODE V files of the first G2 run give the same values at all nine poses: the factors within 1e-7, the counts exactly, and the other columns as printed.

| Pose | VUY | VLY | VUX | VLX | Outline min, max (r) | ell_clip, ell_unfilled (%) | Inside: pass, STOP | Outside: pass, STOP | omega_vig (sr) | omega_sr (sr) |
|---|---|---|---|---|---|---|---|---|---|---|
| 28 | −0.0000058 | 0.0011315 | 0.2796985 | 0.2843453 | 0.95671, 1.04155 | 2.48, 2.83 | 1017, 24 | 32, 184 | 3.06502e-6 | 3.07568e-6 |
| 1 | −0.0206258 | −0.0195024 | 0.2719806 | 0.2768871 | 0.96633, 1.03260 | 1.94, 2.18 | 1017, 24 | 23, 193 | 3.06029e-6 | 3.06669e-6 |
| 6 | 0.0109601 | 0.0120851 | 0.2786400 | 0.2831284 | 0.95339, 1.04461 | 2.65, 3.07 | 1016, 25 | 34, 182 | 3.04401e-6 | 3.05631e-6 |
| 37 | −0.0171522 | −0.0160106 | 0.2785738 | 0.2834744 | 0.96355, 1.03519 | 2.10, 2.37 | 1017, 24 | 26, 190 | 3.07863e-6 | 3.08618e-6 |
| 42 | 0.0129750 | 0.0141112 | 0.2831347 | 0.2876095 | 0.95056, 1.04717 | 2.80, 3.25 | 1013, 28 | 36, 180 | 3.04687e-6 | 3.06072e-6 |
| 201 | −0.0126580 | −0.0116618 | 0.2805220 | 0.2853929 | 0.97525, 1.02424 | 1.43, 1.59 | 1021, 20 | 20, 196 | 2.80051e-6 | 2.80365e-6 |
| 203 | 0.0220705 | 0.0230903 | 0.2913901 | 0.2958468 | 0.96303, 1.03578 | 2.13, 2.42 | 1017, 24 | 26, 190 | 2.83149e-6 | 2.83869e-6 |
| 210 | 0.0107247 | 0.0118831 | 0.3298540 | 0.3345308 | 0.95213, 1.04566 | 2.72, 3.14 | 1014, 27 | 34, 182 | 2.92370e-6 | 2.93616e-6 |
| 212 | 0.0335597 | 0.0346746 | 0.3255477 | 0.3297632 | 0.93992, 1.05668 | 3.36, 4.04 | 1006, 35 | 46, 170 | 2.84643e-6 | 2.86556e-6 |

- Predicted range over the 19 poses: VUY −0.0213 to 0.0336, VLY −0.0202 to 0.0347, VUX 0.2692 to 0.3299, VLX 0.2741 to 0.3345.
- **The four edges match the stop. The ellipse between them does not match it exactly.** The stop image is a rotated ellipse. S16 clips 1.4 to 3.4 % of the four-edge ellipse, and 1.6 to 4.0 % of the stop lies outside it. No EPD and no factors can remove this. Expect this result; it is not a failure.
- `omega_vig` is 0.1 to 0.7 % smaller than `omega_sr`. Relative to the zero pose the two differ by at most 0.0030.
- The saved factors of P1 (Z1/F2, not used here) are VUY 0.0258892, VLY 0.0249613, VUX 0.2490646 and VLX 0.2516246. At the zero pose S16 clips 2.8 % of the P1 ellipse, and 3.2 % of the stop lies outside it.

**Checks at each pose** (limits in 22.13)

1. R1 of CODE V must be the predicted chief ray at S4, S5, S6, S9 and S22. If it is another ray, the factors belong to the wrong bundle. **CODE V searches for this ray by itself.** So this check shows that the aim of the forward model finds the right ray. This is true only if the pose has `seeded = 0` (see below).
2. R2 to R5 must land on the edge of S16, within 1e-6·r on either side, and below 7 mm on S4 and S5. Then S16 is the limit in these four directions. Set E shows the same in 72 directions.
3. The half-widths must agree with the predicted edges. The factors must agree with the predicted edges and the predicted L.
4. The four counts of set G must be the predicted ones, and every blocked ray must have rt = −16.
5. `RMSSPOT(2,1,1,0.002)` must agree with the RMS diameter of set Q. G1 showed that this value is a diameter: 7.8259 µm against 7.8276 µm.

**If R1 fails or is the wrong ray**: give CODE V the predicted S1 point as a start value with `CRA W1 Z2 F1 0 0 <x1> <y1>`, run `SET VIG N Y` again, read the results, then `DEL CRA W1 Z2 F1`. The manual names this use of `CRA`, and a repo script already uses this form (`Script\finite_studies\p2_finite_explicit_chief.py`). Record `seeded = 1`. The pose can then pass, but its R1 is not independent evidence, because the start value came from the forward model. If the check still fails, set `vig_status = FAILED` and leave the factors empty. Do not write the zero-pose factors in their place.

**First run of G2: six poses needed the start value: 25, 1, 37, 202, 205 and 206.** For each of them `run.log` has the messages `Unable to find chief ray: F1,W1,Z2` and `Ray missed surface 5`, and the first `SET VIG` did not set the factors of Z2. With the start value the second `SET VIG` gave no error message, and all its checks except the factors passed. Pose 25 has A = 0, so this does not occur only at large angles. The cause is not known. The manual says that CODE V sometimes does not find a chief ray that it can trace.

| Result at these six poses | Does it use the chief-ray search of CODE V? |
|---|---|
| Explicit rays: classes, 1 nm check, staged rays, sets E and G, centroid, RMS diameter, solid angle | No. This evidence is as strong as at the other poses |
| R1 | Its start value came from the forward model. So R1 shows only that CODE V accepts the predicted chief ray |
| R2 to R5, factors, half-widths, `RMSSPOT` | CODE V computes them by itself, but it starts from this chief ray |

At the other 13 poses CODE V found the predicted chief ray by itself. The four corner poses 201, 203, 210 and 212 are among them. The new run has the same input, so expect the same six poses.

### 22.9 References, units and the effect of S9

**Units and signs.** The S22 local x and y are in mm. They have the same axes and signs as `si_x` and `si_y` in the staged tables. `px_x = x/0.0055 + 936` and `px_y = y/0.0055 + 416`. Evidence: with the entrance pupil at C (the handoff version), the predicted Canon chief and the staged pinhole agree within 0.013 px at the staged poses between −4° and +2°, with the same signs.

**What S9 = 24.21582086309779 mm does.** The calculated entrance pupil is 25.37241481075184 mm behind S10. The saved S9 moves the whole lens and sensor back, so the entrance pupil is **1.156593947654 mm behind C**. All values are predicted.

| Quantity for P2 | S9 = 25.37241481 | S9 = 24.21582086 (this run) |
|---|---|---|
| Zero-pose chief (mm) | −0.124944189, −0.733586223 | −0.123625307, −0.725958407 |
| Shift between the two at the zero pose | | +0.240, +1.387 px |
| Shift over the 19 poses | | 1.41 to 7.28 px |
| Image scale at the P2 depth | 1 | 0.99 to 1.11 % smaller |
| Focused plane, distance from C | 110.90 mm | 109.75 mm |
| P2 RMS diameter, zero pose | 23.9 µm | 7.8 µm |
| P2 RMS diameter, 19 poses | 8.4 to 91.4 µm | 7.8 to 80.6 µm |
| Chief minus fitted pinhole at C, 19 poses | 0.003 to 0.34 px | **1.41 to 7.62 px** |

- The saved S9 is close to best focus for P2 at the zero pose (predicted optimum 24.23 mm). Its focused plane lies in the range that the real spot widths support (`Df` 109.0–110.5 mm, staged plan). The calculated S9 does not.
- The cost is a scale error of about 1 % against the fitted camera. The model scale equals the fitted scale only when the entrance pupil is at C.
- One S9 does not suit both spots. For P1 at the zero pose the predicted RMS diameter is 20.4 µm at the saved S9 and 10.7 µm at the calculated S9, with the optimum near 25.14 mm. The user must decide the P1 setting before the P1 stage (Q11).

**References.** Compute both families in Python from the eye part of the trace. For a ray that crosses S9 at `p = (x9, y9)` with slopes `s = (L/N, M/N)`, and `S = −92.07417459634213`:

| Family | Pupil point | Sensor point | Pinhole | Finite pupil |
|---|---|---|---|---|
| **R, as recorded** (pupil at C) | `p` | `S·(s + p/Df)`, Df = 109.41887212250494 | ray with p = 0 | p over a disk of radius 1.7857142857142858 |
| **M, matched to this model** (pupil 1.156593947654052 mm behind C) | `p' = p − 1.156593947654052·s` | `S·(s + p'/Df')`, Df' = 110.90223262731891 | ray with p' = 0 | p' over a disk of radius 1.8493001425391178 |

Use the 1257 points of `pupil_dense.csv` as a unit disk, with equal weights, for both finite pupils. `1.156593947654052` is the calculated pupil offset minus the S9 in the file.

| Pose | R pinhole x, y (mm) | R finite centroid x, y; RMS diameter (µm) | M pinhole x, y (mm) | M finite centroid x, y; RMS diameter (µm) |
|---|---|---|---|---|
| 28 | −0.124946646, −0.733600558 | −0.125027238, −0.733617413; 9.857 | −0.123627677, −0.725972239 | −0.123711426, −0.725989749; 7.788 |
| 1 | 1.017127468, −0.748142493 | 1.017045966, −0.748159855; 25.735 | 1.006344953, −0.740268894 | 1.006260285, −0.740286922; 32.283 |
| 37 | 0.407810111, −0.744998149 | 0.407725183, −0.745015304; 13.583 | 0.403520564, −0.737201234 | 0.403432327, −0.737219051; 19.244 |
| 42 | −0.790374241, −0.723172183 | −0.790453936, −0.723188732; 26.103 | −0.782165154, −0.715708155 | −0.782247988, −0.715725353; 20.427 |

**Which references exist.** In the staged package on this PC: the P2 pinhole and 61 ring rays at poses 1–50 (`C3_rays_P2.csv`; the pinhole rows have p_x = p_y = 0), and 1257 rays at poses 43–48 (`C5_spots_P2.csv`). For poses 201 to 212 there is no staged table. The script computes both families for them with the formulas above. The measured XIMEA spot positions and widths are not part of this plan.

**Staged columns and CODE V values:** `front1_x, front1_y` = X, Y on S4; `rear_x, rear_y` = X, Y on S5; `front2_x, front2_y` = X, Y on S6; `p_x, p_y` = X, Y on S9; `si_x, si_y` = the family R sensor point computed from the CODE V position and slope at S9. All are local coordinates in mm with the same signs. `si_x, si_y` are **not** the S22 coordinates of this model.

**How to read the comparison**

- The headline result is **centroid minus chief from the same CODE V trace**. It is the aperture effect of this lens. Predicted 0.022 to 0.083 px over the 19 poses (0.029 px at the zero pose).
- Family R is dominated by S9 (1.4 to 7.6 px). Do not report it as a finite-pupil effect.
- Family M removes the S9 shift. Predicted chief minus M pinhole: 0.003 to 0.32 px (lens distortion, largest at pose 201). Predicted centroid minus M finite centroid: up to 0.23 px (0.017 to 0.020 px at the staged poses with A not 0). Predicted RMS diameter difference: −3.2 to +1.5 µm.

### 22.10 CODE V session rules

1. Before starting, list all `cvgui.exe` and `codevm.exe` processes (PID, start time, command line) and save the list.
2. Copy the model byte for byte to the output folder and check the hash of the source and of the copy. CODE V opens only the copy.
3. Call `pythoncom.CoInitialize()`, then `win32com.client.DispatchEx("CodeV.Application")`. On this PC that class starts `C:\CODEV202403_SR1\cvgui.exe`.
4. **Prove ownership before the first command.** There must be exactly one new `cvgui.exe`, started after step 1, with `-Embedding` in its command line. If there is none or more than one, release the object, send no command, do not call `StopCodeV`, and stop. If there is none, a leftover `-Embedding` process may have answered the request. Tell the user. Only the user may close that process.
5. Set `StartingDirectory` to `runs\canon_p2\cv`, `MaxTextBufferSize` to 1000000 and `CommandTimeout` to 600000 ms, or to 5 times the expected time of one macro if this is longer. Call `StartCodeV()`. There must be exactly one new `codevm.exe` whose parent is our `cvgui.exe`.
6. Accept a command only if the reply contains `Command End:` and no line starts with `error:`, `fatal:`, `*** error` or `*** fatal`. Macros A and B are the exception: their output files decide (22.11). A command that takes 95 % of `CommandTimeout` or more counts as an error, because its reply can be incomplete. This also applies to macros A and B. The script then ends the session (rule 8). Wait for readiness with `VER`, at most 180 s.
7. Load the lens once with `RUN "<copy>";GO`. Run each macro with `RUN "<macro>";GO`.
8. In a `finally` block call `StopCodeV()`, release the object and call `CoUninitialize()`. Wait up to 60 s for our two PIDs to end. If one remains, check its PID, name and start time again and end only that process.
9. After the run, every process from step 1 that still exists must have the same start time, and the script must not have ended any of them. Hash the original model file again.
10. If CODE V reports a license error or does not start, stop and report. Do not close other sessions.

Never use `CVLocator`, `GETCVAPI`, `GetActiveObject` or plain `Dispatch`. They can attach to a window that the user has open. Do not use `(PID)` or `(PID UI)` to prove ownership: the manual says that they return the first process found. PID 35792 was a leftover `-Embedding` process from 2026-12-07. It did not disturb the runs. The user asked the coordinator to end it, and it is gone.

### 22.11 Macros

Python writes two macros per pose and attempt. Macro A traces the explicit rays. Macro B runs `SET VIG`. Launch file for A: one line per ray, `id tx ty`, with 17 significant digits. `F25` stands for 25 fields of `'3e.22e'`, separated by spaces, and `F17` for 17 such fields.

**Macro A**

```
LCL NUM ^i ^id ^tx ^ty ^ox ^oy ^d ^xt ^yt ^rt ^rs ^rer ^bls
LCL NUM ^x4 ^y4 ^x5 ^y5 ^x6 ^y6 ^x9 ^y9 ^sx ^sy
LCL NUM ^xs ^ys ^xi ^yi ^li ^mi ^xr ^yr
LCL NUM ^in(4) ^res(8)
OUT N
XDE S3 <xde>
YDE S3 <yde>
ZDE S3 <zde>
BDE S3 <A>
VUY F1 Z2 <value in the file>     (the same for VLY, VUX, VLX and for F2: 8 lines)
^ox == (XOB F1 Z2)
^oy == (YOB F1 Z2)
^d == (THI S0 Z2)
OPE OLD U^2 "<launch file>"
OPE NEW U^1 "<output file A>"
WRI U^1 Q"F25" -1 (XDE S3) (YDE S3) (ZDE S3) (ADE S3) (BDE S3) (CDE S3) (XOD S3) (THI S2) (THI S3) (THI S9) ^ox ^oy ^d (CIR S4) (CIR S5) (CIR S16) (EPD Z2) (VUX F1 Z2) (VLX F1 Z2) (VUY F1 Z2) (VLY F1 Z2) (ENP Z2) 0 0
FOR ^i 1 <n> 1
  REA U^2 ^id ^tx ^ty
  ^xt == ^ox + ^d*^tx
  ^yt == ^oy + ^d*^ty
  ^in(1) == ^xt
  ^in(2) == ^yt
  ^in(3) == ^tx
  ^in(4) == ^ty
  ^rt == RAYTRA(2,1,1,^in,^res)
  ^xr == 999
  ^yr == 999
  IF ^rt <= 0        (the manual says that the output is not valid for rt > 0)
    ^xr == ^res(1)
    ^yr == ^res(2)
  END IF
  ^rs == RAYSIN(2,1,^xt,^yt,^tx,^ty)
  ^rer == (RER)
  ^bls == (BLS)
  (set ^x4 ... ^mi to 999)
  IF ^rs = 0
    ^x4 == (X S4)     (same for ^y4, S5, S6)
    ^x9 == (X S9)
    ^y9 == (Y S9)
    ^sx == (L S9)/(N S9)
    ^sy == (M S9)/(N S9)
    ^xs == (X S16)
    ^ys == (Y S16)
    ^xi == (X S22)
    ^yi == (Y S22)
    ^li == (L S22)
    ^mi == (M S22)
  END IF
  WRI U^1 Q"F25" ^id ^rt ^rs ^rer ^bls ^tx ^ty ^x4 ^y4 ^x5 ^y5 ^x6 ^y6 ^x9 ^y9 ^sx ^sy ^xs ^ys ^xi ^yi ^li ^mi ^xr ^yr
END FOR
WRI U^1 Q"F25" -2 <n> 0 ... 0
CLO U^2
CLO U^1
OUT Y
RTN
```

**Macro B** (runs directly after A, at the same pose)

```
LCL NUM ^tx ^ty ^rms
SET VIG N Y
OPE NEW U^1 "<output file B>"
WRI U^1 Q"F17" 0 (VUY F1 Z2) (VLY F1 Z2) (VUX F1 Z2) (VLX F1 Z2) (EPD Z2) (THI S0 Z2) (ENP Z2) (XDE S3) (YDE S3) (ZDE S3) (BDE S3) (THI S9) (VUY F2 Z1) 0 0 0
(five blocks, k = 1 to 5)
RSI R<k> F1 Z2
IF (RER) = 0
  ^tx == (L S0)/(N S0)
  ^ty == (M S0)/(N S0)
  WRI U^1 Q"F17" <k> (RER) (BLS) ^tx ^ty (X S4) (Y S4) (X S5) (Y S5) (X S6) (Y S6) (X S9) (Y S9) (X S16) (Y S16) (X S22) (Y S22)
ELSE
  WRI U^1 Q"F17" <k> (RER) (BLS) 999 ... 999
END IF
(end of the five blocks)
^rms == RMSSPOT(2,1,1,0.002)
WRI U^1 Q"F17" 6 ^rms 0 ... 0
WRI U^1 Q"F17" -2 0 ... 0
CLO U^1
RTN
```

- All commands of both macros worked in G1 and in the first run of G2, also `CRA` and `DEL CRA`.
- `SET VIG N Y` means zoom 1 no, zoom 2 yes. It also fits the unpaired field F2 in Z2. The offline trace finds one chief ray and four edges for that field at 45 poses in the range, so it should not cause an error.
- **The output file decides if a macro worked.** The first row, all ray rows and the last row must be there. Write all messages to `run.log`. CODE V traces its own reference rays again after each lens change. So a message about a failed reference ray can appear although all explicit rays are good.
- Macro B does not use `OUT N`, because the log must show the message "not all aperture specifications have been met". A message about another zoom or field does not fail the pose. If output file B is incomplete or R1 of F1/Z2 has RER ≠ 0, the `SET VIG` check fails. RER < 0 means that the chief ray failed.
- Split a long launch list into parts of at most 5,000 rays, with one macro A and one output file for each part. Only poses 28 and 212 need two parts. A pose is complete only if all its parts are complete.
- `OPE NEW` renames an existing file. So give each attempt a new file name and check that the name does not exist.
- `RAYTRA` returns the coordinates at the blocking surface when a ray is clipped. `RAYSIN` goes on after an aperture (22.7).
- The direction items (L, M, N) are for the ray after the surface. N is negative in the lens, so the third direction cosine at S22 is `−sqrt(1 − L² − M²)`.
- Before each `RUN` the script checks the macro text. Allowed lens commands: `XDE`, `YDE`, `ZDE`, `BDE` on S3 with |BDE| ≤ 25°, the factor lines of Z2 (the values in the file, or 0 in G1), `SET VIG`, and `CRA`/`DEL CRA` for the case in 22.8. `AUT`, any other `SET`, `SAV`, `WRL`, `RES`, `DEZ`, `EPD` followed by a value and `THI` followed by a value are errors.
- After each block of explicit rays the script sends `SLI S4..6 ALL` as a direct command (22.4). It only lists data. An error reply does not stop the run.
- In G1 a short read-only macro writes the loaded lens data of 22.2, the wavelength `(WL W1)` and `(IND Sk Z2 W1 ABS)` of S10, S12, S14, S17, S18 and S20 to a file. It has the same first-row and last-row rule.
- Do not import `run_macro` from `Script\p2_finite_raytrace.py`. It loads another lens.

### 22.12 Files and columns

**Script:** `Script\canon_p2.py`. It needs numpy, pywin32 and psutil, which are installed. Run it with `C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe`. Subcommands: `selftest` (G0, no CODE V), `zero` (G1) and `validate` (G2). Each one refuses to start if the previous gate has not passed with the same model hash and the same script hash. So a change of the script needs G0 and G1 again. `validate` also needs `--user-approved`. The coordinator adds it only after the review has accepted the script (22.1, item 2).

**Output folder:** `runs\canon_p2\` only.

| File | Content |
|---|---|
| `model.seq` | checked copy of the model |
| `rays\p###_a#_k#.txt`, `macro\p###_a#_k#.seq`, `macro\v###_a#.seq` | launch list, macro A and macro B, by pose, attempt and part |
| `raw\p###_a#_k#.txt.gz`, `raw\v###_a#.txt` | CODE V output of A (compressed after the pose passes) and B |
| the same names with the prefix `g1_`, `neg_` or `end_` | G1 run, negative control, last zero pose |
| `macro\v###_a#s.seq`, `raw\v###_a#s.txt` | second `SET VIG` attempt with a `CRA` start value (22.8), only if it was necessary |
| `done\p###.json`, `raw\p###_a#_failed.json` | record of a complete pose, record of a failed pose |
| `G0.json`, `G1.json`, `G2.json` | each check with measured value, limit and PASS or FAIL |
| `p2_poses.csv` | one row per pose: positions, spot, transmission |
| `p2_vig.csv` | one row per pose: `SET VIG` record |
| `p2_rays.csv.gz` | **one row per ray of every set: the CODE V reference** |
| `p2_compare.csv` | differences to the references |
| `p2_s21_variant.csv` | chief and centroid for S21 = −80.768879473 mm, kept separate |
| `manifest.json`, `run.log` | hashes, versions, process lists, times |

**`p2_rays.csv.gz`**: `pose, set_id, u, v` (target S16 point divided by r; for V and G the point relative to the four-edge ellipse; `nan` for B and K)`, w_area`, then the 25 columns of macro A without any change: `id, rt, rs, rer, bls, tx, ty` (launch)`, x4, y4, x5, y5, x6, y6, x9, y9, sx, sy` (slopes at S9)`, x16, y16, x22, y22, l22, m22, xr, yr` (output of `RAYTRA`)`, class`. 999 = no value. Every number has the full precision of the raw file.

This file is the reference for the later C++ code. Together with `p2_poses.csv` (A, X and the four S3 values), `model.seq` and the six indices in `G1.json` it holds everything that a new trace needs: launch, class, all positions and the lens data. In a test with the stored CODE V files of the first G2 run all 64,882 rows were equal to the raw rows, bit for bit. The file had 10.7 MB.

**`p2_poses.csv`** (mm, deg, unless the name gives another unit): `pose, set, recording, A_deg, X_mm, xde, yde, zde, bde` (the values of S3)`, chief_x, chief_y, cen_x, cen_y, cenflux_x, cenflux_y, rms_d_um, rmsflux_d_um, rms_codev_um, chief_px_x, chief_px_y, cen_px_x, cen_px_y, method` (`ring` or `dense`)`, n_total, n_pass, n_stop, n_cornea, n_fail, n_nolaunch, T_stop, omega_sr, omega_rel` (to the zero pose)`, edge_in_pass, edge_out_stop, r4_max, r5_max, r6_max, n_r6_gt7, n_gt410, n_gt450, conv_px, conv_width, max_dev_nm, seconds, status`. `recording` is empty for poses 201 to 212.

**`p2_vig.csv`**: `pose, A_deg, X_mm, EPD_mm, ENP_mm, vuy, vly, vux, vlx, pred_vuy, pred_vly, pred_vux, pred_vlx, hy_p, hy_m, hx_p, hx_m` (mrad)`, r16_R2, r16_R3, r16_R4, r16_R5` (divided by r)`, omega_vig_sr, omega_vig_rel, outline_min, outline_max` (divided by r)`, ell_clip, ell_unfilled, g_in_pass, g_in_stop, g_out_pass, g_out_stop, r1_rer, r1_dev_nm, seeded, vig_status`.

**`p2_compare.csv`** (px, widths in µm): `pose, set, A_deg, X_mm, ap_dx, ap_dy` (centroid − chief)`, flux_dx, flux_dy` (FLUX − AREA)`, R_pin_dx, R_pin_dy` (chief − R pinhole)`, R_fin_dx, R_fin_dy` (centroid − R finite centroid)`, R_fin_width, M_pin_dx, M_pin_dy, M_fin_dx, M_fin_dy, M_fin_width, width`.

**S21 variant.** No new trace: `x' = x22 + 0.37461018046134·l22/n22`, the same for y with m22, and `n22 = −sqrt(1 − l22² − m22²)`.

**Rules for the run**

1. `validate` does all its work in one CODE V session: negative control, the 19 poses in the order of 22.3, last zero pose.
2. There is no restart in the middle. At its start, directly after the check of G1, `validate` deletes an old `G2.json`. So a stopped run cannot leave an old PASS. When the negative control has passed, `validate` deletes all old completion records (`done\*.json`). Then it traces every pose as a new attempt. The raw files of earlier attempts stay. It never appends to a file, and it never uses a partial file.
3. A failed pose does not stop the run. The other poses still run, because the pattern of the failed poses shows the cause (22.13). An incomplete output file of macro A, a failed negative control or a session error ends the session. The gate then fails.
4. A pose is complete only if all its checks passed, the model hash and the hash of the launch list match its record, the stored files have the recorded hashes, and the raw files have their first and last rows and the right number of ray rows.
5. Write JSON and CSV files to a temporary name in the same folder, then use `os.replace`. Try again for a few seconds if OneDrive holds the file.
6. `validate` builds the CSV files at its end, also after a failure. A pose without a complete record appears with `status = MISSING` or `FAILED` and no numbers. **The tables count only if `G2.json` says PASS.** After a failed negative control they can still hold the poses of an earlier run.
7. G1 stores the six CODE V indices in `G1.json`. They agree with 22.2 within 1e-12. G2 uses the stored values.
8. `manifest.json` holds the hashes of the five tables, `model.seq`, `G1.json` and all files in `raw\`.
9. If the output folder belongs to another model hash, the script refuses to run. Keep the old folder and ask the coordinator.

### 22.13 Gates and verdict

Limits used in the gates. "Measured" is the largest value of the first run of G2, all poses:

| Limit | Value | Basis |
|---|---|---|
| Ray position against the Python trace or the staged table | 1 nm on each coordinate | staged plan: 1 nm = 1/5500 px. The trace agrees with the staged table within 5e-5 nm. In the first run of G2 CODE V agreed with the trace within 6.9e-7 nm. The trace and CODE V use the same six indices, so an index error adds nothing |
| Slope at S9, times S | 1 nm | the same; this is the angle error seen at the sensor |
| Ray position on S16 against its target | 1e-7 mm | must be much smaller than the 1.3e-6 mm margin of the D grid. Measured: 9.7e-12 mm |
| Convergence of the centroid and the RMS diameter | 0.001 px and 0.2 % | staged plan. Measured: Q against T below 1e-12 px; Q against D 3.6e-5 px and 0.024 %; D against F 6.0e-5 px and 0.037 % |
| CODE V index against 22.2 | 1e-12 | the same lens, wavelength and CODE V version must return the same number; this allows only rounding. The check finds a **change**. That the values are right follows from 22.4 |
| Repeat of the same pose; `RAYTRA` against `RAYSIN` at S22 | 1e-9 mm | same program, same input; allows only rounding. Measured: 0 for the repeat, 3.9e-14 mm for `RAYTRA` against `RAYSIN` |
| `SET VIG`: S16 radius of R2 to R5 | r, within 1e-6·r on either side | measured: 1.4e-10 |
| `SET VIG`: difference of the factors, and relative difference of the half-widths, from the predicted ones | 1e-6 | measured: half-widths 8.9e-8; factors 6.0e-8 with the corrected L (same CODE V files). The supplied CODE V macro `SETVIG.SEQ` works to 1e-7 |
| `RMSSPOT` against set Q | 1 % | SPO manual: about 1 % accuracy by default; 0.2 % requested here. Measured: 0.20 % or less |

**G0. Offline self-test (no CODE V)**

1. The model hash equals the constant. `sha256sum -c MANIFEST.local.sha256` passes in `fp_staging` (29 files).
2. The numbers parsed from the model file equal 22.2 exactly.
3. The Python trace reproduces the staged P2 rays of poses 1–50 within 1e-9 mm at S4, S5, S6 and S9, and `si_x, si_y` with the family R formula.
4. The predicted edges at the zero pose reproduce the four P2 factors in the model file within 1e-8.
5. With S9 = 25.37241481075184 the P2 chief equals −0.124944189, −0.733586223 within 1e-9 mm. This uses the number only, not the old file and not CODE V.
6. The trace reproduces the two tables of test values in 22.4 within 1e-9 mm (diameters within 1e-5 µm), the factors, outlines and counts of the 22.8 table as printed, its solid angles within 1e-5 relative, and the 22.9 reference table within 1e-9 mm.
7. The pose check fails, as it must, for these wrong mappings at pose 6: BDE = −A, XOD = 0, YDE omitted, RET not applied.
8. The trace gives no S16 point for the virtual ray 8005, and the eight control rays have the expected codes of 22.7. One more ray (launch −0.075, −0.083) must give −4. Without the conic constant in rule 2 of 22.4 it would give +4.
9. **Scan of the range:** 306 poses (A every 1° from −25° to +25°, X every 0.5 mm from −1.5 to +1.0 mm). All rays of the sets C, Q, T and D must pass. All rays of the sets E, V and G must be PASS or STOP.
10. The macro check rejects a macro that contains, for example, `AUT`, `SAV`, `SET EPD`, `BDE S3 25.1` or `BDE S3 -25.1`.
11. A cut-off or changed raw file is not accepted.

**G1. CODE V, zero pose only**

1. All rules of 22.10 hold.
2. The values that CODE V loaded equal 22.2, and the EPD and factors equal the file, within 1e-12 relative. Stop surface 16, 2 zooms, last surface 22. The wavelength `(WL W1)` is 850 nm.
3. The six indices agree with 22.2 within 1e-12. Only then trace rays. The Python trace uses the values that CODE V returned in this run.
4. First block: sets C and B and the control rays, 70 rays. The launch values come back unchanged within 1e-15. Only if this block passes, trace sets Q, T, D, E, V and G. G1 does not trace set F.
5. The 61 staged rays agree within 1 nm at S4, S5, S6 and S9.
6. **P2 baseline:** the chief ray hits S16 within 1e-7 mm of its centre and S4, S5, S6, S9 and S22 within 1 nm of 22.4.
7. Every ray has the predicted class. Every ray that S16 clips has coordinates (RS = 0). Every ray that `RAYSIN` completes agrees with the Python trace within 1 nm at S4, S5, S6, S9, S16 and S22. Each control ray has the expected code of 22.7.
8. Set E: 72 of 72 rays pass at 0.999 r and 72 of 72 have rt = −16 at 1.001 r.
9. `SET VIG`: in this gate macro B first sets VUY, VLY, VUX and VLX of F1 in Z2 to 0, in memory. After `SET VIG N Y` the saved values must come back within 1e-6, and checks 1 to 5 of 22.8 must pass. Without the zeros this test shows nothing, because the saved factors are already fitted.
10. Report the expected time of G2.

**G2. Validation run, 19 poses**

1. **Negative control first.** Trace the chief ray and the 61 staged rays of pose 6 with BDE = +4 instead of −4. The staged-ray check must fail. Predicted: all 62 rays are totally reflected at S6 (incidence 47.2° to 47.8°, critical angle 42.3°), so CODE V returns rt = 6 for each one, and the check fails through the 61 lost rays. If this wrong pose passes the staged-ray check, the check is useless: stop.
2. **Then each of the 19 poses** must pass these checks:
   - The loaded pose and lens values, the ray numbers and the launch values are the ones that Python sent.
   - Every ray has the predicted class, and `RAYSIN` agrees with `RAYTRA`. Every ray that S16 clips has coordinates (RS = 0).
   - Every ray that `RAYSIN` completes agrees with the Python trace within 1 nm at S4, S5, S6, S9 (position and slope), S16 and S22.
   - At poses 28, 25, 30, 1, 6, 37 and 42 the 61 staged rays agree with the staged table within 1 nm at S4, S5, S6, S9 and the family R sensor point. **This is the check for a wrong sign, a wrong pivot or a RET failure.**
   - Set E: 72 of 72 rays pass inside and 72 of 72 are clipped by S16 outside.
   - `SET VIG`: checks 1 to 5 of 22.8.
   - Convergence: Q against T and Q against D at every pose, D against F at poses 28 and 212.
3. At pose 6 `(VUY F2 Z1)` still has the saved value 0.02588923756793826 (Q10).
4. The zero pose, traced again at the end, agrees with the stored pose 28 within 1e-9 mm and has the same classes.
5. 19 of 19 poses are complete. There is no OTHER and no NOLAUNCH ray. The model hash is unchanged, and rule 9 of 22.10 holds.

The first run of G2 took 66 s, from the start to the end of the CODE V session. It traced 72,901 rays and ran 25 `SET VIG` macros. The new run does the same work.

**Result of the first run of G2 (2026-12-29): FAIL**

G0 and G1 (attempt 4) passed with the same script. Then G2 failed at 18 poses, at each one only in the check of the factors. The errors were 3.7e-4 (pose 6) to 0.0131 (pose 201), and the limit is 1e-6. The cause is the wrong L of revisions 1 to 5 (22.8). Pose 28 passed, because its L was right.

All other checks passed at all 19 poses:

| Check | Largest value | Limit |
|---|---|---|
| Rays with another class than predicted | 0 of 64,882 | 0 |
| CODE V against the Python trace | 6.9e-7 nm (pose 201) | 1 nm |
| S16 position against the target | 9.7e-12 mm (pose 207) | 1e-7 mm |
| `RAYTRA` against `RAYSIN` at S22 | 3.9e-14 mm (pose 201) | 1e-9 mm |
| Staged rays, 7 poses | 3.9e-5 nm (pose 28) | 1 nm |
| Set E | 72 rays pass inside and 72 are clipped outside, at every pose | the same |
| R1 against the predicted chief ray | 0.154 nm (pose 212) | 1 nm |
| R2 to R5, S16 radius | 1.4e-10·r from the edge (pose 37) | 1e-6·r |
| Half-widths | 8.9e-8 (pose 212) | 1e-6 |
| Set G | the predicted counts; only S16 clips | the same |
| `RMSSPOT` against set Q | 0.20 % (pose 209) | 1 % |
| Convergence | 6.0e-5 px and 0.037 % (pose 212) | 0.001 px and 0.2 % |
| Negative control | all 62 rays +6, so the check rejects the wrong sign | must reject it |
| Zero pose at the end | 0 mm, same classes | 1e-9 mm |

What this result means:

1. No ray, launch or class uses the factor formula. So this failure does not weaken the ray evidence in the table.
2. The gate is still a FAIL. This run does not validate the forward model. Only pose 28 has a completion record, so the tables of this run hold only pose 28.
3. **Test of the correction, without CODE V.** The corrected script read the stored CODE V files of G1 (attempt 4) and of this run. It wrote the same launch lists and the same macros as in the real run. All 19 poses passed, and the largest error of a factor was 6.0e-8 (pose 212). With the old formula the same 18 poses failed.
4. **A new run is necessary.** All three gates need the same script, and the script has no function that judges old files. The new run is short. CODE V returned the same zero-pose rays bit for bit in four traces. So expect the same ray values in the new run.

**Verdict**

If G0, G1 and G2 pass with one script hash and one model hash, and the review accepts the results, then this statement is allowed:

> The Python forward model is validated against CODE V for P2 (tested in CODE V at 19 poses), for A from −25° to +25° and X from −1.5 to +1.0 mm, for the lens data of 22.2.

The report must give these two facts together with the verdict:

1. **The poses with `seeded = 1`** (column in `p2_vig.csv`). In the first run these were 25, 1, 37, 202, 205 and 206. There R1 is not independent evidence (22.8).
2. **The first run failed on the formula of the predicted factors.** The new formula was found with the `ENP` values of that run. So the agreement of the factors in the new run is not a blind test. The launches, the ray checks and all limits did not change.

The verdict rests on these comparisons:

| Quantity | Where | Limit | What it shows |
|---|---|---|---|
| Class of every ray | all 64,882 rays | equal | the same surface stops the ray in both programs |
| Position at S4, S5, S6, S9, S16 and S22, slope at S9 | all rays that `RAYSIN` completes | 1 nm | frames, crossings, refraction, reflection and lens are the same |
| Staged rays, in CODE V | 7 poses, −4° to +2° | 1 nm | the pose mapping is right, against data from another source |
| Staged rays of poses 49 and 50, in G0 only (no CODE V) | A = −40° and +40°, X = 0 | 1e-9 mm | the trace and the rotation agree with data from another source also at large angles |
| R1 of `SET VIG` | all poses with `seeded = 0` (13 in the first run) | 1 nm | the aim finds the ray that CODE V finds as the chief ray by itself |
| R2 to R5, half-widths | 19 poses | 1e-6 | S16 is the limit, and the edges are right |
| Factors | 19 poses | 1e-6 | the record of the factors is right (22.8). This does not test the rays |
| Sets E and G | 19 poses | predicted counts | no other surface clips the bundle |
| `RMSSPOT` | 19 poses | 1 % | the RMS diameter agrees with CODE V's own sampling |
| Convergence | 19 poses | 0.001 px, 0.2 % | the number of rays is sufficient |

The centroid and the RMS diameter need no limit of their own. If every ray agrees within 1 nm in x and y, then the centroid agrees within 1 nm in x and y, and the RMS diameter agrees within 2.9 nm.

If one check fails, the forward model is not validated. Do not state it for a part of the range without a new revision of this section.

**Between the tested poses**

1. The trace uses the same equations at every pose. A and X enter only through the four S3 values of 22.3. So an error that occurs only between the tested poses needs a change of the ray path: another limiting surface, a missed surface, total reflection, another crossing, or an aim that fails.
2. The scan in G0 looks for these changes at 306 poses. The planner also scanned 2,121 poses (0.5° and 0.125 mm steps, 6,072,423 rays). No ray had an unexpected class, and every aim worked.
3. All quantities change smoothly with A, and none comes near its limit (table below).
4. The only change of the geometry inside the range is the second allowed crossing at S4 and S6 (22.4). It does not change the ray of the forward model. It is a risk of the CODE V run, and poses 201 and 207 to 212 test it. In the first run CODE V took the right crossing at all of them.
5. A scan is not a proof. But a change of the path between two scan poses is very improbable, because the quantities are smooth and the margins are large.

| Quantity in the fine scan | Extreme value | Limit |
|---|---|---|
| c(1+K)z at the crossing that is used | 0.32 | 1 |
| Radius at S4 | 3.67 mm | 7.0 mm (aperture) |
| Radius at S5 | 3.03 mm | 4.14 mm (rear sphere) |
| Incidence at S6 | 31.7° | 42.33° (total reflection) |
| Shortest path in the eye | 0.61 mm | 0 |
| Shortest path in the lens (air gap after S19) | 0.15 mm | 0 |

The verdict does not cover other angles, other X values, P1, another S9 or S21, or another model file. A new model file needs G0 to G2 again. 22.15 tells what the verdict does not say about the real system.

**If a check fails**

| Failure | Action |
|---|---|
| Hash, session or loaded value | Stop at once. Nothing from that run counts. Report. |
| Index or wavelength | Stop. The lens, the wavelength, a CODE V setting or the CODE V version has changed. Report the six values, `(WL W1)` and the version. Do not widen the limit, do not copy the new values into 22.2 and do not continue with a mixed set. |
| S4–S6 are wrong at the zero pose | This is not the mapping: every mapping error in 22.3 is 0 there. If S22 is right, suspect `GLO S22`. Read each value in its own surface frame, for example `(X S4 G4)`, and repeat G1. |
| Staged rays fail at S4–S6 at other poses | Mapping. Compare the size with the table in 22.3. Read the position and axes of S4 and S9 with `(XSC S4 Z2 G2)` and the items YSC, ZSC, LSC, MSC and NSC to see which frame is wrong. Return to the planner. Do not change signs until it fits. |
| Staged rays pass at S6 but fail at S9 | RET or the camera frame. Return to the planner. |
| Staged rays pass, other rays fail at S16 or S22 | Lens part. Check the indices, S9 and S10–S21 first. |
| The classes show a wrong side at S4 or S6 (next table) | CODE V probably took the other crossing. Stop and report. The `SLI` list does not show the sides of Z2 (22.4). The next probe reads `(SID S4 Z2)` and `(SID S6 Z2)` at that pose: S4 needs `NEG` and S6 needs `POS`. **Do not change the model file.** A `SID` entry in memory needs a new revision of this section and the user's permission. |
| Control ray 8008 gets +6 | S6 has the wrong side at the zero pose. Stop and report. |
| Control ray 8005 gets another code than +6 | CODE V did not repeat its own value. This does not prove a wrong side. Stop and report. |
| Any other ray has another class than the trace | Stop. Report the complete rows and return to the planner. Do not copy the observed class into the plan or the script. |
| `SET VIG` has the wrong R1, or R1 fails | The script uses the `CRA` start value once (22.8) and records `seeded = 1`. If this fails, the pose fails. Report. The explicit rays stay valid. |
| `SET VIG` edges agree but the factors do not | This occurred in the first run of G2. Compare `ENP` in the first row of the file of macro B with the predicted L − THI S0 (22.8), and report. This is not a ray error, but the gate fails. |
| Set E or G has a blocked ray with rt other than −16 | Another surface limits the bundle. Report which one before you continue. |
| Set E fails at 0.999 r | A second stop aperture acts. Report it and ask. Do not edit the file and do not change `CA`. |
| `RMSSPOT` returns −1 or −2, or differs by more than 1 % | −1 means that a reference ray failed, −2 that the apertures do not clip the whole grid. Record it and report. It does not replace set Q. |
| Convergence | Report the pose and the values. A finer grid needs a new revision. |
| CODE V hangs or stops | End our session (22.10, rule 8). Start `validate` once more; it begins again with the negative control. After a second failure, stop and report. |

**Predicted codes if CODE V takes the wrong side.** The manual says that CODE V also takes a single allowed crossing on the wrong side. Read literally, this would give 0 for control ray 8005, with either side of S6. CODE V returned +6. So this reading is not right. Two readings remain. With the right sides, both agree with every CODE V result of G1 and G2:

- **Strict reading:** CODE V never takes a crossing on the wrong side.
- **Path reading:** CODE V takes a single allowed crossing on the wrong side, but it rejects a path against the light in the eye. Then 8005 gives +6 with either side of S6. This is why 8005 does not prove the side.

| Wrong side | Strict reading | Path reading |
|---|---|---|
| S6 | poses 210, 211 and 212: all rays +10. Poses 207, 208 and 209: 501, 1216 and 1713 of 2,863 rays +10, the other rays +6. All other poses: all rays +6. Control rays: 8005 +10, 8006 and 8008 +6 | poses 210, 211 and 212: all rays +6. Poses 207, 208 and 209: 501, 1216 and 1713 of 2,863 rays +6, the other rays stay right. All other poses stay right. Control rays: only 8008 changes, to +6 |
| S4 | pose 201: all rays −4. All rays at the other poses +4 | pose 201: all rays −4. All other poses stay right |

A wrong side never gives a pass at a pose where it changes a ray. Rehearsals with a simulated CODE V confirmed this for all four cases. S6 strict: all 19 poses fail. S6 path: poses 28 and 207 to 212 fail. S4 strict: the negative control fails. S4 path: pose 201 fails.

In these rehearsals the wrong side started after G1. So they show that G2 finds a wrong side without the help of G1. In a real run G1 would already stop in three of the four cases, because the codes of the zero pose change. The exception is S4 with the path reading: there only pose 201 shows the wrong side.

Do not relax a limit to pass a gate. A new limit needs a new revision of this section.

### 22.14 Open questions

| No. | Question | Smallest probe | Gate |
|---|---|---|---|
| Q14 | Why does CODE V reject ray 8005 at S6: missed surface, a path against the light, or total reflection? No result depends on it | At the zero pose: `SIN Z2 W1 5.85006459610794 -1.83754031569697 0.134866344994798 -0.349096982805211`. The error message gives the reason | optional, in no gate |

Answered in the first run of G2. The wrong formula for the factors does not change these answers. The new run must show the same:

- **Q1.** CODE V applies XOD with a nonzero BDE as the manual says: yes. The staged rays at poses 1, 6, 37 and 42 agree within 3.9e-5 nm.
- **Q4.** `SET VIG` gives the right edges when S3 is tilted and decentered: yes, at all 19 poses (half-widths within 8.9e-8). The factors refer to the entrance pupil of the pose (22.8).
- **Q6.** CODE V finds the right chief ray by itself at 13 poses, also at the four corners 201, 203, 210 and 212. Its search fails at poses 25, 1, 37, 202, 205 and 206 (22.8). The explicit rays trace correctly at all 19 poses.
- **Q10.** `SET VIG N Y` changes Z2 only: yes. `(VUY F2 Z1)` kept its saved value at pose 6.
- **Q15.** CODE V uses the right side at S4 and S6 in the whole run (22.4). How it selects the side is not known, and no result depends on it.
- **Q16.** A separate `SID S6` entry is not necessary, because Q15 shows no wrong side.

Answered in G1:

- **Q2.** `RAYSIN` gives S16 and S22 coordinates for a clipped ray: yes. The 314 clipped rays have RS = RER = 0 and BLS = 16, and all coordinates are there.
- **Q3.** `(X Sk)` after `RAYSIN(2,…)` is local and from Z2, although the file has `GLO S22`: yes.
- **Q5.** `REA` keeps 17 digits: yes, within 1.2e-16.
- **Q7.** One ray takes 0.5 to 0.7 ms in zoom 2, and one `SET VIG` macro takes 0.7 to 1.0 s.
- **Q8.** `StopCodeV` ends both processes: yes. The script did not have to end any process.
- **Q9.** The CODE V indices are not the ones that revision 2 predicted. The CODE V values are right (22.4).
- **`RMSSPOT` is a diameter**, not a radius (22.8, check 5).

For the user, not for CODE V:

- **Q11.** Which S9 should the P1 stage use? The saved value is near best focus for P2 and doubles the P1 spot.
- **Q12.** Should there be a second P2 run with S9 = 25.37241481075184, for positions that compare directly with the fitted pinhole? It needs its own gates and its own output folder. Its zero-pose baseline is the handoff value.
- **Q13.** "Optimize P2" is read here as: make the validated forward model faster and compute more eye positions (22.16). If it also means a fit of lens or eye parameters, this plan does not cover it.

### 22.15 What the results can and cannot show

If all gates pass, the results support these statements:

- The verdict of 22.13. It does not test the glass model, because both programs use the same six indices. At poses 201 to 212 it does not test the formulas for the S3 values, because both programs get the same values (22.3).
- For this model: P2 chief position, centroid, geometric RMS diameter, clipping and `SET VIG` factors at each pose, which surface limits the bundle, and how the collected solid angle changes with the pose.
- The size of the aperture effect (centroid minus chief) for this lens model.

They do not support these statements:

- **That the real artificial eye and rig behave like this model at large angles.** The recorded data have angles from about −4° to +2.3°. The frozen reader S-A is valid for A −5° to +4° and X ±0.4 mm (handoff, section 4). Beyond that, the results are results of the model only. No recorded data check them. The staged tables go beyond 4° only at poses 49 and 50, with X = 0. For |A| > 4° with X not 0 no data from another source exist.
- **That the real eye passes the light near +25°.** At S6 the widest stop ray reaches a radius of 4.10 mm at A = 25.5° (X −1.5), 24.1° (X 0) and 23.2° (X +1.0). So all D rays of poses 211 and 212 are beyond 4.10 mm. They stay below 4.50 mm (largest value 4.25 mm); this radius is reached only outside the range, at 30.2°, 28.8° and 27.9°. The staged plan uses 4.10 mm as the clear radius and 4.50 mm as the second case, because the real clear radius is an open question. At the other 17 poses all radii are below 4.10 mm.
- **A light loss equal to a vignetting factor.** The factor depends on the EPD and on the shape of the stop image. Use `omega_sr`.
- **Absolute P2 position in the real camera.** The saved S9 changes the scale by about 1 % against the fitted camera. That is 1.4 to 7.6 px, much more than the aperture effect.
- **Real image width.** The trace is geometric. Diffraction gives a first dark ring at a radius of about 26 µm (4.7 px), which is larger than the 7.8 µm RMS diameter at the zero pose. LED size, pixels, blur, coatings, surface errors and the scratch are also not included.
- **Differences below about 0.02 px.** The glass model matters at that level. With the OHARA glasses of 22.4 in place of the fictitious ones, the zero-pose chief moves by a predicted 0.015 px.
- **That S9 = 24.2158 is the true spacing.** It is a best-focus setting for P2 in this model.
- **Lens-barrel vignetting.** The model has no barrel apertures.
- **P1**, until its own stage has run. **Gaze error**, because this plan has no gaze calculation.

### 22.16 Order of work and next stage

**This stage**

1. **The script change for revision 6 is not applied yet.** The planner tested it on a copy only (22.13). It applies to the script with the sha256 `80f51252f384949faf2a45c4d6c712594e7ea6ddf6ca69c4aae02eeb1cc8a4f3`. This is the full list of changes:
   - The function for L gets the S3 values of the pose and uses the two distances of 22.8.
   - The function for the factors passes these values on.
   - In the self-test the expected factors are the ones of the 22.8 table.

   Nothing else changes: no launch, no macro, no check and no limit. The changed script has the sha256 `9b1966372159ad56f0ca44b0d6bcda30426601c28acdff36980b11afb4ddbe06`. If the review changes the script, this value changes.
2. Review this change against this section, before the script runs. Then apply it.
3. Copy `G1.json` (attempt 4) and the failed `G2.json` to other names in the output folder. The next runs replace or delete these two files.
4. Run G0. Check the result.
5. Run G1 (attempt 5). Check the result. If it fails, stop and report.
6. Run G2 with `--user-approved`. Do this only after the coordinator has confirmed that the approval covers this repeat (22.1, item 2). Audit the results.
7. Show the user the verdict with its two facts (22.13), the largest deviation of each comparison, the tables, and the limits of 22.15. Stop.
8. After the user accepts the results, the coordinator writes the summary to `Record.md`.

**Next stage, outline only: the P2 trace in C++.** The approval of 22.1 does not cover it, so it needs the user's permission. The detailed plan will be a later revision of this section.

1. **Purpose.** The same P2 trace in C++, with the full Canon lens and the finite stop. Python calls it through a binding. The user suggested to check the C++ code directly in this way.
2. **What exists.** `native\include\p2_finite.h` (C interface, ABI version 2), `native\src\optics.cpp`, `native\src\tracker.cpp`, `native\tests\contract.cpp`, `native\tests\compare_codev.py`, and the wrapper `Script\p2_finite_native.py` (ctypes and NumPy). CMake and scikit-build-core build it. This code uses an ideal pinhole camera and one ray for each spot. It has no lens surfaces and no finite stop. It solves from the stop point back to the LED.
3. **Recommendation: a separate function beside the present interface.** Put it in a new source file of the same library, with its own declaration. Do not extend `p2f_camera`, `p2f_rig` or `p2f_predict`. The calibrated pinhole tracker uses them, and the new function has other inputs (lens table, launch or stop points) and other outputs (class and positions at each surface). The present structs, functions, results and the ABI number stay the same. The present contract test must still pass.
4. **Check 1, against CODE V.** Trace all 64,882 stored rays of `p2_rays.csv.gz`, all sets and the control rays. The class must be the same, and each stored position must agree within 1 nm. CODE V does not run again.
5. **Check 2, against the Python trace.** Compare many other poses in the validated range, with the same limits. This is a second, independent check, and it also covers the aim, the centroid and the RMS diameter.
6. **Then the speed-up and the dense eye-rotation grid** with the C++ code. The verdict of 22.13 gives the allowed range.
7. **Notes for the detailed plan.** Use both crossing rules of 22.4, with the conic constant in rule 2. S8 has CDE = +0.46°, and G1 confirmed the rotation `Rz(+CDE)`. The present function `frame_from_angles` uses `Rz(−CDE)`, so do not use it for S8 as it is. The present default rig and the stored calibration have CDE = 0, so this does not change their results. The aim can use fewer steps: 6 steps were sufficient at 84 tested poses in the range.
8. **Before that stage:** `runs\` is not under version control. Store a tracked copy of the reference (`p2_rays.csv.gz`, `p2_poses.csv`, `model.seq`, `G1.json`, `G2.json`, `manifest.json`). The user decides the place, because `p2_rays.csv.gz` has about 11 MB.

**P1** is a later stage. It needs the user's permission, an answer to Q11 and a new revision of this section. Known differences for P1: S4 reflects, S5 and S6 are dummies on the same surface, so the light reaches only S4 from the −z side and rule 1 of 22.4 changes, and `SET VIG` becomes `SET VIG Y N`.

## Status of earlier work (text below is unchanged)

**Current operational contract: Section 18 (Project cleanup); current scientific/documentation contract: Section 17.** Section 18 cleanup MOVE and DELETE are complete, and the cleanup goal is closed. The harmless Windows-permission leftovers `.codex\AGENTS.md` (move denied) and empty `.tmp` (delete denied) are intentionally retained for optional user manual removal. Section 17 accepts FL as the default, consolidates the two P4 documents, and closes the scientific goal for handoff. The opening extraction record and Section 16 below are historical.

Historical document-only extraction of the frozen S2 / algorithm F record (2026-11-16):

1. Preserve archived `P4_MODEL.md` lines 7-52 verbatim in a new root `P4_MODEL.md`, beneath the iterative gaze/accommodation title and three short status lines: S2 / algorithm F frozen, noise-free development results, and the separate future linear-in-A-only test.
2. Remove archived source lines 5-53 only: S2 pointer (5), S2 text (7-52), and adjacent blank separators (6 and 53); preserve every other source byte.
3. Append `## Future: linear-A-only test` and `Results will be added after the test run.` after the copied S2 section. Do not run scripts, tests, builds, or experiments.
4. Submit the document changes for independent audit and report line counts, removed source ranges, resulting archive opening, and preservation limits.

Implementation complete; independent content audit passed with historical preservation limitations.
Historical restoration of the archived opening cannot be certified without a pre-S2 baseline.

## 21. Native finite-eye solver and Python interface

Keep the calibrated cornea fixed in a reusable native tracker. Expose the physical P1/P2 forward calculation and a bounded four-variable inverse through a shared C++ library with a C ABI and a Python binding. Use labeled raw spots, the established camera geometry and physical apertures, and optional previous-frame initialization. Check against the saved independent CODE V cases, the Python inverse, missing spots, and the same 75 nm noise trials. Measure single-frame latency through the Python interface in a release build and report initialization, blind solves, tracking and reacquisition separately. The latency target is one millisecond per frame.

The shared C++ tracker, CMake package and Python wheel are implemented. The 75 nm off-grid spread replay reproduced 0.6062 arcmin gaze RMS and 1.1743 µm translation RMS. The final 2,048-frame continuous run measured 0.086 ms median and 0.157 ms at p99, with one 1.615 ms call. The [library guide](native/README.md) describes the interface, independent X/Y meridians, separate axis depths and benchmark procedure.

## 20. Final finite-source P1/P2 workflow

Completed the finite-source cleanup around the calibrated anterior and posterior corneal models. The supported workflow fits biometry from raw spot positions at known zero-translation gazes, then estimates ADE, BDE, XDE, and YDE together from each frame. [One entry point](Script/p2_finite.py) covers calibration, prediction, tracking, CODE V acquisition, and validation. The [final guide](MODEL_P1_P2.md) records the measurement contract and results. The 33 previous finite experiments are available in the [study directory](Script/finite_studies/). See Sections 17 and 18 for the separate P4 handoff.

Verified measured-input calibration and JSON reload, forward prediction, blind tracking, insufficient-spot handling, and a fresh 40-pose CODE V trace. All 320 reacquired rays matched the retained continuous-branch fixture. At 75 nm independent noise per raw sensor coordinate, the spread set produced 0.6062 arcmin gaze RMS and 1.1743 µm translation RMS over all 384 frames. The full-grid collector's interface, ordering, and serialization were checked against its retained 23,409-pose reference. Real-time implementation and a one-millisecond per-frame latency target are a subsequent design phase.

## 19. Optical explanation from the requested Fable 5.2 audit

**Document-only update completed, 2026-11-16; independent Astra explanatory-document audit passed.** This plan implements the supplied optical-explanation report from the user-requested Fable 5.2 audit. Fable 5.2 is used only because the user explicitly requested it; it does not replace the project roles for implementation or independent acceptance. gpt-6.1-sol/xhigh implemented this plan, and gpt-6-astra/high audited the resulting documents before acceptance. Section 17 remains the scientific/documentation handoff; Section 18 remains the closed cleanup record. This update opens no new scientific goal.

1. Limit changes to `P4_MODEL.md`, `P4_IMPLEMENTATION.md`, this section, and any affected current model-section links in `AGENTS.md` or `Record.md`. Leave the latter two unchanged if no affected link exists. Create no separate plan, backup or output artifact. Run no scripts, tests or Git commands; perform no moves, deletions, code changes or new numerical runs.
2. Insert the report's C1 explanation after model Section 7 as new Section 8, "Why a linear-in-A model matches", with subsections 8.1–8.6. Retain explicit Derived, Hypothesis and Empirical labels and dollar-delimited LaTeX. Keep symbolic derivations in the model and fitted numerical examples in the implementation document. Qualify model-specific mechanism assumptions as hypotheses; the traced eye's accommodation mechanism has not been identified.
3. Apply only report corrections C2-1 through C2-8 to the pre-existing model prose. Record exactly four states at A09 and four at A10, all at field corners, for the eight FL gaze errors above 1 arcmin. The per-accommodation split is transcribed from report Part A2; the pre-existing implementation Section 7 independently records the total eight and its four-anchor/four-non-anchor split. Preserve all accepted FL numbers and the original strict result `L0=True`, `L1=True`, `L2=False`, `CLOSE: F`.
4. Renumber the former model Section 8 to 9 and HANDOFF Section 9 to 10. Check all five named documents for affected current model links, anchors and cross-references, changing only affected references and preserving historical references. Do not renumber implementation sections.
5. Insert report C3 as a short "Error structure" paragraph immediately after the FL maxima-location paragraph in implementation Section 7. Clearly distinguish hand estimates from recorded empirical results: these estimates use recorded constants, have no new-run verification, and require Astra's transcription, sign, derivation and rounding review. In particular, the rounded calculation $-0.122514+4(-0.001562)=-0.128762$ is only approximately the stored FL slope $-0.128763$, and $1.43\times10^{-6}/0.019044\approx7.51\times10^{-5}$ D only approximately explains the recorded $7.49\times10^{-5}$ D maximum because the inputs are rounded.
6. Preserve code, constants, numerical gates, strict verdicts and run outputs. Review only the document changes, capture exact before/after changed lines and resulting line ranges, and send the revised excerpts for independent Astra audit. The quantitative hand estimates remain unverified by a new run; an explanatory-document audit is not numerical validation or a physical-eye identification.

## 18. Project cleanup

**Current operational closure record, 2026-11-16; MOVE complete, DELETE complete, cleanup goal closed.** Preserve the accepted FL default and F/quadratic fallback, the complete scientific handoff in Section 17, and the historical strict experiment contract in Section 16. The present edit is documentation only, limited to line 3, this section and the root `AGENTS.md` cleanup pointer; it performs no script execution, imports, tests, Git operations, moves or deletions. gpt-6.1-sol/xhigh edits the authorized documents; gpt-6-astra/high audits this documentation before it is accepted. Native background role agents substitute for the unavailable `/codex:rescue --background` command. All cleanup inventories and new cleanup archive destinations are consolidated here only. Scientific documents must remain self-contained and require no saved output to be read; this section's operational inventory is the exception to the no-output-path documentation rule. The pre-existing historical source references explicitly retained in `Record.md` are separate from this cleanup archive.

### 18.1 Retained runtime closure, inputs and comparison evidence

Keep exactly these eleven Python files in `Script\`, byte-for-byte unchanged:

| Entry points and retained helpers |
|---|
| `Script\p4_linA.py` |
| `Script\p4_final.py` |
| `Script\p4_accom_test.py` |
| `Script\p4_a0_data.py` |
| `Script\p4_a0_gazepoly.py` |
| `Script\p4_a0_ninept5.py` |
| `Script\p4_termwise_test.py` |
| `Script\p4_a0_ninept.py` |
| `Script\p4_a0_joint_fit.py` |
| `Script\p4_a0_gain.py` |
| `Script\p4_a0_tilt_fit.py` |

The local source closure is `p4_linA` -> `p4_final` -> `p4_accom_test`, plus the eight helper modules listed above. It uses static local imports, with no dynamic imports and no dependency on a script scheduled to move. The primary entry point compares the linear-in-A FL default with quadratic F. FL's gaze tensor is $2\times10\times2$ and F's is $3\times10\times2$; at each accommodation both have ten monomials times two outputs, or twenty coefficient positions. FL's fourteen exact-zero positions leave six linear laws, not a smaller polynomial definition.

Current runtime inputs are the 21 full 5x5 shards `data\p4_raytrace\p4_raytrace_5x5_101x101_12p5_A00.pkl` through `data\p4_raytrace\p4_raytrace_5x5_101x101_12p5_A20.pkl`, plus `data\p4_raytrace\p4_raytrace_5x5_manifest.json`. Retain all 25 existing files in `data\p4_raytrace` unchanged; the other three retained files are not additional FL/F runtime prerequisites. No input regeneration, schema/manifest change or data move is planned for that directory.

The eleven retained scripts form an import closure, not an assurance that every helper runs independently with its legacy defaults. The legacy default input name `p4_raytrace_251x251_12p5_A4.pkl` is stale for `p4_a0_gain.py`, `p4_a0_tilt_fit.py`, `p4_a0_joint_fit.py` and `p4_a0_ninept.py`; production FL/F routes (`p4_linA.py` and `p4_final.py`) do not use that default and instead use the documented 21 full 5x5 shards plus manifest under `data\p4_raytrace`.

The user-verified final output tree contains only `runs\p4_linA` (linear-in-A FL) and `runs\p4_final` (quadratic F), both based on the full twenty-coefficient polynomial. Each contains exactly `constants.json`, `progress.log` and `summary.txt`: six retained files in total. The folder totals 868,322 bytes for `runs\p4_linA` and 96,269 bytes for `runs\p4_final` are historical recorded totals, not newly verified byte counts. The former preserves the F/FL comparison and original strict result. The latter preserves quadratic F evidence together with separate historical LF comparisons and an L3 terminal selection. Its `polynomial.coefficient` tensor has shape `[3,10,2]` and belongs to quadratic F. F-labelled A00 and pooled A00/A01-A19/A20/all21 rows are F evidence. LF-L2/LF-L3 are a separate historical branch: terminal `selected_form=L3` / `CLOSE: FULL` belongs to that earlier LF comparison after the ring goal narrowed to ring size. It neither accepts FL nor reinterprets the F coefficients/rows. Preserve all these original records without rewriting them.

### 18.2 Complete filesystem dispositions

Retain the six root files `.gitignore`, `AGENTS.md`, `CURRENT_PLAN.md`, `P4_IMPLEMENTATION.md`, `P4_MODEL.md` and `Record.md`. The present documentation exception is limited to `CURRENT_PLAN.md` line 3 and Section 18 and the root `AGENTS.md` cleanup pointer; no other finishing pointer repairs are authorized here, and concurrent document changes must remain protected. Do not edit `.gitignore`. Leave `.git` entirely untouched, including `.git\index`; perform no Git commands.

The following sixteen script moves are complete; they were ordinary same-volume filesystem moves:

| Source | Destination |
|---|---|
| `Script\p1_camera_fit.py` | `archive\202611_16_cleanup\Script\p1_camera_fit.py` |
| `Script\p1_camera_refit.py` | `archive\202611_16_cleanup\Script\p1_camera_refit.py` |
| `Script\p1_retrace_no_dm_full_detail.py` | `archive\202611_16_cleanup\Script\p1_retrace_no_dm_full_detail.py` |
| `Script\p1_uv_gaze_study.py` | `archive\202611_16_cleanup\Script\p1_uv_gaze_study.py` |
| `Script\p4_a0_camera_ladder.py` | `archive\202611_16_cleanup\Script\p4_a0_camera_ladder.py` |
| `Script\p4_a0_e1_fit.py` | `archive\202611_16_cleanup\Script\p4_a0_e1_fit.py` |
| `Script\p4_a0_joint_fast.py` | `archive\202611_16_cleanup\Script\p4_a0_joint_fast.py` |
| `Script\p4_a0_radial0.py` | `archive\202611_16_cleanup\Script\p4_a0_radial0.py` |
| `Script\p4_a0_unwarp.py` | `archive\202611_16_cleanup\Script\p4_a0_unwarp.py` |
| `Script\p4_camera_linear_accom.py` | `archive\202611_16_cleanup\Script\p4_camera_linear_accom.py` |
| `Script\p4_camera_per_accom.py` | `archive\202611_16_cleanup\Script\p4_camera_per_accom.py` |
| `Script\p4_fit.py` | `archive\202611_16_cleanup\Script\p4_fit.py` |
| `Script\p4_lensmean_test.py` | `archive\202611_16_cleanup\Script\p4_lensmean_test.py` |
| `Script\p4_polyA.py` | `archive\202611_16_cleanup\Script\p4_polyA.py` |
| `Script\p4_retrace_full_detail.py` | `archive\202611_16_cleanup\Script\p4_retrace_full_detail.py` |
| `Script\p4_unwarp_accom.py` | `archive\202611_16_cleanup\Script\p4_unwarp_accom.py` |

The whole `data\p1_raytrace` directory has been moved to `archive\202611_16_cleanup\data\p1_raytrace`, with SHA256 `914E240CC5580821F4E79A580840339513F2C5CD4F892FBED499C8C3BDFEC296` verified before and after the move. The move of `.codex\AGENTS.md` to `archive\202611_16_cleanup\.codex\AGENTS.md` failed with access denied; the 2,011-byte obsolete workflow file remains in place. Astra audit accepts this exception. Existing archive content must remain protected; never merge into or overwrite a destination collision. Retain `.vscode\settings.json`, `.claude\CLAUDE.md` and `.claude\scheduled_tasks.lock` unchanged. Retain the three PDF files in `docs\` and the seventeen optical files in `Lens\` unchanged. The empty `.tmp` directory also remains because Windows permissions denied its deletion. Both harmless permission-denied leftovers are intentionally retained for optional user manual removal; neither blocks closure.

The following eighteen obsolete output directories and their contents were deleted after Astra ACCEPT, per the user-verified cleanup record:

| Explicit directory allowlist |
|---|
| `runs\docs_text` |
| `runs\p4_a0_joint` |
| `runs\p4_a0_tilt` |
| `runs\p4_accom` |
| `runs\p4_data` |
| `runs\p4_gain` |
| `runs\p4_gazepoly` |
| `runs\p4_history` |
| `runs\p4_lensmean` |
| `runs\p4_ninept` |
| `runs\p4_ninept5` |
| `runs\p4_radial0` |
| `runs\p4_retrace_5x5_audit` |
| `runs\p4_retrace_full_detail_full5` |
| `runs\p4_retrace_full_detail_pilot5_smoke` |
| `runs\p4_termwise` |
| `runs\p4_unwarp` |
| `runs\p4_unwarp_accom` |

The following seventeen loose log files were also deleted after Astra ACCEPT, per the user-verified cleanup record; their names were read from the output directory during the earlier documentation stage:

| Explicit loose-file allowlist |
|---|
| `runs\full5b_stderr.txt` |
| `runs\full5b_stdout.txt` |
| `runs\full5_stderr.txt` |
| `runs\full5_stdout.txt` |
| `runs\n5full_stderr.txt` |
| `runs\n5full_stdout.txt` |
| `runs\p5pilot_stderr.txt` |
| `runs\p5pilot_stdout.txt` |
| `runs\p5subset_stderr.txt` |
| `runs\p5subset_stdout.txt` |
| `runs\r0full2_stderr.txt` |
| `runs\r0full2_stdout.txt` |
| `runs\r0full_stderr.txt` |
| `runs\r0full_stdout.txt` |
| `runs\r0s5_stderr.txt` |
| `runs\r0s5_stdout.txt` |
| `runs\subagent_status.log` |

The obsolete-output deletion's approximately 16.8 GB (15.66 GiB) was a pre-deletion inventory estimate, not permission to broaden the allowlist. The completed operation's guardrails were: never recursively delete the `runs` root; resolve and verify every absolute target remains inside the intended project/output directory before any recursive move or deletion; stop the affected stage for review on inventory drift, an unexpected writer, a destination collision or any ambiguous target; do not infer a replacement target or add files to these lists. These historical guardrails authorize no new filesystem operation.

### 18.3 Evidence preconditions, execution order and acceptance checklist

Historical pre-deletion evidence/pointer requirements (not new edits): Before deletion, `Record.md` must preserve the dated termwise and lens-map experiment facts, metrics, failed cases, uncertainty, provenance limits and audit attribution inline, without output-folder citations. Replace the obsolete input requirement with the current contract in `P4_IMPLEMENTATION.md` Section 2; correct the historical compact/effective source locations and historical plan references; remove both obsolete lens-map script pointers while preserving their dated line/byte snapshots, fingerprint and audit attribution. Keep the valid termwise source pointer. The Padé Taylor values, selection rule, five nonzero radii, gauges, scale and fixed-control discrepancy must be inline rather than referred to the current FL theory. Historical staging, untracked-file and commit observations remain dated facts, not instructions to act today. Do not recreate the obsolete root `CURRENT_MODEL.md`, `Theory.md` or `P4_SPEC.md`.

Completed cleanup chronology and present documentation-only audit; filesystem completion is the user-verified record:

1. Per the user-verified cleanup record, Astra/high returned ACCEPT before DELETE proceeded. This historical acceptance is separate from the audit of the present documentation update.
2. The original pre-mutation plan called for Luna/low to recheck the exact inventories, active writers and destination absence, and record pre-mutation hashes for all eleven retained scripts, all six retained output files, `.git\index`, every move-source file, all retained inputs and protected files, plus current-document baselines. This was the planned baseline requirement, not a claim that it was fully obtained; see the provenance limits below. Inventory, active-writer, collision and concurrent-document checks were historical pre-deletion guardrails, not new verification claimed by this update.
3. MOVE is complete for the sixteen scripts and the P1 data directory; the P1 SHA256 was verified before and after the move. The attempted `.codex\AGENTS.md` move remains the accepted access-denied exception described above.
4. DELETE initially hit a Codex sandbox execution-policy block, then completed through the Haiku sandbox fallback under the project rules after Astra ACCEPT, per the user-verified cleanup record.
5. The user verified removal of the exact eighteen directory targets and seventeen loose logs listed above. The empty `.tmp` directory could not be deleted because of Windows permissions and is intentionally retained for optional user manual removal; it does not block closure.
6. The user-verified final inventory is eleven kept scripts in `Script\`, all 25 files in `data\p4_raytrace`, and only `runs\p4_linA` and `runs\p4_final`, each with `constants.json`, `progress.log` and `summary.txt`. `archive\202611_16_cleanup` contains the sixteen moved scripts and `data\p1_raytrace`.
7. The present closure-status update is documentation only, implemented by sol/xhigh and independently audited by Astra/high before this documentation is accepted. The cleanup goal is closed; no new filesystem verification or final documentation-audit acceptance is claimed here.

Recorded MOVE evidence and provenance limits: `Script\` contains exactly eleven kept scripts. The sixteen script moves were same-volume filesystem moves, but no pre-move per-file baseline hashes were retained, so a byte-preservation comparison for those scripts cannot be certified. A claim that nothing else was altered in pre-existing archive folders also cannot be certified.

Retained acceptance constraints and provenance limits:

- Exact eleven-file static import closure, exact dispositions and allowlists subject to the accepted `.codex\AGENTS.md` move-denied and empty `.tmp` delete-denied exceptions, and no moved dependency. P1 data has a verified pre/post-move SHA256; certifications of script byte preservation and unchanged pre-existing archive content remain bounded by the provenance limits above.
- All 25 P4 input-directory files intact; current 21-shard-plus-manifest loading preserved; both FL/F twenty-position configurations documented correctly.
- Six retained comparison-output files unchanged, including quadratic F evidence, separate historical LF/L3 records and the original `L0=True`, `L1=True`, `L2=False`, `CLOSE: F` result.
- User acceptance of approximately 1 arcmin selects FL default/F fallback and remains distinct from the failed strict $<1.0$ gate; no scientific goal is reopened or numerical gate relaxed.
- Self-contained theory, procedures and historical evidence; no scientific dependency on deleted outputs; no new cleanup archive pointers outside this section except the explicitly retained pre-existing historical source references.
- No `.git`/index or `.gitignore` changes, no script execution/imports/tests, no concurrent document edits overwritten, and no scope expansion after inventory drift.

All verification for this cleanup is static. Do not run either `p4_linA.py` or `p4_final.py`, including either entry point's selftest: both selftests overwrite saved output artifacts. No new scientific execution is needed for filesystem cleanup.

Implementation status: MOVE and DELETE are complete, and the cleanup goal is closed. The harmless `.codex\AGENTS.md` move-denied and empty `.tmp` delete-denied leftovers are intentionally retained for optional user manual removal; the provenance limits above remain. This status edit is documentation only; no script, test, import, Git operation, move or deletion is performed by it.

## 17. Accept FL as default, consolidate P4 documentation, close the goal

**Current implementation contract, 2026-11-16.** Documentation only: do not change code, constants, numerical gates or recorded outputs, and do not execute scripts or tests. gpt-6.1-sol/xhigh implements this plan; gpt-6-astra/high audits every implementation. User decision: "accept this linear A model as default. quadratic will be fallback or future use. rewrite/consolidate @P4_MODEL.md and @P4_IMPLEMENTATION.md. need close the current goal for next new goal (as handoff)." The user accepts approximately 1 arcmin FL gaze error. This decision selects FL without changing the original strict test or its recorded verdict.

1. Consolidate `P4_MODEL.md` as a theory-first document: accepted FL default and F/quadratic fallback/future scope; eight labelled measurements, their mean, fixed A00 origin, displacement, axis normalization, gaze signs/units and tangent coordinates; all ten cubic monomials and the full 20-coefficient two-axis polynomial, the six allowed terms ($w_x$: $x,x^3,xy^2$; $w_y$: $y,x^2y,y^3$), $c(A)=c_0+c_1A$, fourteen exact zeros, and the distinction between spatial cubic order and linear accommodation trends. Explain camera distortion, centering/shift, magnification, radial/barrel effects, empirical angular response including $\mathbf z=H_A\mathbf d(1+q_A\lVert\mathbf d\rVert^2)$, pointwise camera inversion before mean removal, reference normalization, two-radius projection, $\mu/\beta$, and the existing keystone/barrel interpretation without inventing an identifiable physical keystone law. Define $E(\boldsymbol\tau)$, $\gamma(A)=\gamma_0+\gamma_1A$, $\mu_{\rm cal}(A)=u_0+u_1A$, and $M(A,\boldsymbol\tau)=(u_0+u_1A)[1+E(\boldsymbol\tau)\mathbin{\cdot}(\gamma_0+\gamma_1A)]$; its induced $A^2$ product is not a fitted quadratic law. Explain conditional gaze, fixed-gaze A inversion varying both factors of $M$, iteration and final gaze recomputation; anchors $A=0,1,2,3,4$ D and gated $[1,A]$ fits; F quadratic trends and piecewise-linear sizes only as fallback. End with recorded performance/limits and a closed-goal handoff. Remove future-linear-A-only framing.
2. Consolidate `P4_IMPLEMENTATION.md`: runtime/source map centered on `Script\p4_linA.py` and unchanged helpers; data/coordinates/normalization; exact FL calibration and immutable gates; camera inversion by bracketed Newton and radial size projection; table inversion and iteration; stored constants/counts; results/acceptance; reproduction/source references. Calibration order is full anchor cubic fits, record forbidden magnitudes, zero forbidden positions, $[1,A]$ gaze trends; fit the mu line to measured anchor ordinates and use line-derived runtime ordinates; refit anchor gamma using true-gaze tangents and $\mu_{\rm raw}/\mu_{\rm FL}-1$ targets, then $[1,A]$ gamma trends. The zero quadratic gamma row is compatibility padding only. Explain finite checks, column scaling, full rank, SVD rcond $10^{-12}$, scaled condition $10^8$, and scaled nonlinear gradient $10^{-10}$; neither gate was relaxed. Runtime starts at $A_0=0$, uses 401 nodes from 0 to 4 D by 0.01 D, strict monotonicity, interpolation and nearest-endpoint clipping (ties choose zero), $10^{-6}$ D tolerance, at most 20 passes and final gaze recomputation.
3. Give independent stored-value counts for FL/F: gaze 12/60, gamma 10/15, mu 2/5, law total 24/80; add scales (2), origin (2), $H_0,q_0$ to obtain 30/86; add camera $F,K_1,K_2$, centre (2) to obtain 35/91. Explicitly answer that each A still has the same order-3, 20-coefficient two-dimensional polynomial (ten monomials times two axes), with fourteen forced zeros and six coefficients fitted linearly in A giving twelve stored values. The 24/30/35 counts describe stored law/calibration values, not polynomial size. Structural zeros, padding and derived ordinates are not independently stored law parameters. Do not include long arrays.
4. Copy evidence accurately from the completed noise-free development comparison: $21\times10{,}201=214{,}221$ states, 100% coverage, F reproduced within $10^{-6}$ arcmin. FL gaze RMS/max 0.1544/1.0176 arcmin versus F 0.0195/0.1904; A RMS/max 0.019/0.168 D versus 0.0019/0.033; passes median/max 6/11 versus 6/12; clipped 11,209 versus 6,180; states above 0.1 arcmin 93,258 versus 120. FL A01-A19 gaze RMS/max 0.1537/1.0176; A00 0.0652/0.0956 with A approximately zero; A20 0.2188/0.8403 with A RMS/max 0.026/0.105 D; eight states above 1 arcmin, all interior; clips A00 10,164 and A20 1,045. Preserve the original strict result `L0=True`, `L1=True`, `L2=False`, `CLOSE: F`; distinguish later user acceptance of approximately 1 arcmin and FL default selection. Never claim that 1.0176 passed strict $<1.0$.
5. Close this goal and hand off FL default/F fallback. Document, but do not execute, reproduction from the repository root: `& 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe' .\Script\p4_linA.py`. The command retains the original strict-gate verdict. Limits: noise-free design traces; held-out accommodation values previously inspected, not blind; no real-eye/noise validation, contraction proof or A-error acceptance threshold; AE7 simultaneous fit not performed. Candidate next goals are blind/noisy/real-eye validation, accommodation criteria, iteration robustness/convergence and AE7 simultaneous fitting.
6. Repair stale documentation pointers to obsolete `CURRENT_MODEL.md`, `Theory.md` and `P4_SPEC.md`, future-FL framing and Section 16-current claims. Do not recreate those obsolete documents. Preserve history and clarify superseded status. Append a dated closure after the current `Record.md` tail. Documents must have no run-artifact path dependencies/references. Keep all plans in this file only and all math in dollar-delimited LaTeX.
7. Independent Astra audit: documentation follows Section 17; theory and procedures match source; counts and metrics agree; original strict failure and user acceptance remain distinct; gates/code/constants/outputs are unchanged; no unsupported physical interpretation or convergence guarantee; no run paths or long arrays. Return any defects for correction and re-audit before accepting the implementation.

Implementation status: the two P4 documents are consolidated, stale root pointers clarified, and a dated FL closure appended to `Record.md`. The scientific model-selection goal is closed by user acceptance. Astra/high independent documentation and source-read audit passed with no blocking findings. This audit covers documentation consistency with the inspected sources and recorded evidence; it does not certify code or a new execution. No scripts, tests, rerun or new experiment were executed.

## 16. Closing test: linear-in-A fitted laws (model FL), revision 4, 2026-11-16

**Historical contract, superseded by Section 17 for current documentation and default selection.** This section preserves the original experiment contract and strict verdict rules. The experiment has since been completed; statements below about a future run or absent FL results describe its pre-run state. The later user acceptance does not rewrite those historical gates.

**Historical pre-run implementation contract: Section 16, revision 4; then EDIT ONLY, including no selftest execution.** The completed document-extraction plan above is preserved. The former numbered plan is archived; its old Section 15 diagnostic and ring/mean criteria were withdrawn. This section governed the new script, including its six allowed gaze coefficients and fourteen exact-zero positions; the model document's then-broader twenty-coefficient proposal was not this experiment's contract. Frozen S2 / algorithm F and its historical results remained unchanged. FL results now exist and are consolidated in `P4_IMPLEMENTATION.md`; Section 17 governs current documentation/default selection.

**User-directed scope change, resolved rather than "To confirm with user".** The user's 2026-11-16 messages, "S2 passes the metric; why keep extending; linear A only; show me the performance", withdraw ring-coordinate, ring-shape and forward-mean criteria from this closing test. They authorize the gaze-focused F-versus-FL comparison below, not a relaxation of numerical gates or a claim that the former ring/mean goals passed. Accommodation errors are report-only: no A-error threshold has been set. No extra degree, alternative form, new traces, noise study or lens-model ladder is authorized. The current request permits plan/pointer edits and script implementation plus static audit only; the future command below is documentation, not permission to execute now.

### 16.1 Model, fitted laws and parameter counts

FL retains F's eight-point sensor mean, fixed A00 mean origin and normalization, camera inverse, two-radius measured size, tangent convention, five-term E4 size basis, and S2 runtime iteration. At each pass estimate gaze from the current A; hold that gaze fixed while building a size table at 0, 0.01, ..., 4 D; invert the finite strictly monotone table with F's endpoint clipping. Start at 0 D, stop when the absolute A update is <= 1e-6 D, allow at most 20 passes, fail a state that does not stop, and reevaluate final gaze and size residual at the returned A. Use the unchanged helpers for these steps.

For normalized sensor coordinates `(x,y)=m/scale`, retain six gaze positions: output x uses `x,x^3,xy^2`; output y uses `y,y^3,x^2y`. Their indices come from `tw.ALLOWED` and `tw.TERMS3`. Each allowed coefficient has the fitted law `c(A)=c0+c1*A`; the other fourteen positions have exactly zero intercept and slope. Do not impose x/y swap equality.

The other fitted laws are `gamma(A)=gamma0+gamma1*A` (five components) and `mu_cal(A)=u0+u1*A`. With `E(tau)=(tau_x^2,tau_y^2,tau_x^4,tau_x^2*tau_y^2,tau_y^4)`, the full size surface remains

`M(A,tau) = (u0+u1*A) * [1 + E(tau) dot (gamma0+gamma1*A)]`.

**Only the separately fitted laws are linear in A.** Their product generally contains the induced term `u1 * (E(tau) dot gamma1) * A^2`. That term is required by the model; it is neither a separately fitted quadratic law nor an independent stored coefficient. Do not flatten this product into a straight line. F remains the quadratic-trend baseline with piecewise-linear anchor sizes; `CLOSE: F` retains that baseline and does not certify linear-only success.

| Independent runtime values | FL | F |
|---|---:|---:|
| Gaze laws | 6 x 2 = 12 | 20 x 3 = 60 |
| Gamma laws | 5 x 2 = 10 | 5 x 3 = 15 |
| Size calibration | 2 | 5 |
| Law values | **24** | **80** |
| Including scale (2), mean origin (2), H0 and q0 | **30** | **86** |
| Including camera F, K1, K2 and centre (2) | **35** | **91** |

These count independent stored law/reference values, not every serialized scalar or the algebraic degree of M. Exact structural zeros, compatibility padding, metadata, fixed anchor abscissae, grid/procedure constants and redundant derived camera kappas are not independent values. The `(2,10,2)` FL gaze array may serialize structural zeros without changing the count.

### 16.2 Data preparation and calibration

Use unmodified `p4_accom_test` (`ac`), `p4_final` (`fin`) and `p4_termwise_test` (`tw`). Call the same data path as F: `ac.arguments(['--stages','S2'])`, `ac.new_report`, `ac.prepare_all` with `ac.five.load_shard`, `ac.shared_preparation(..., stage_s1=True)`, and `ac.size_calibration`. Use this script's progress callback. Validate all 21 published shards before scoring: A00 through A20, A = 0.2 times shard index, 10,201 states each and 214,221 total. Preserve every manifest, hash, schema, geometry, state-order, split, camera-inverse and numerical gate. No substitute data or prior output reads.

For every state, prepare `state['groups']['field_lt12'] = np.logical_or.reduce([state['groups'][name] for name in ac.gp.BIN_NAMES[:3]])`, exactly as `p4_final.py` does, before any surface diagnostic can access it. Compute `mu_raw` by `ac.two_radius_projection(state['Zshape'], cal['H0'], cal['q0'])`; preserve projection checks and the unchanged fixed H0/q0.

Only A00, A05, A10, A15, A20 (A = 0,1,2,3,4 D), training-gaze fits and anchor zero-gaze references calibrate F/FL. Shared preparation does incidental own-A fits and projection/data checks on non-anchor shards: these are allowed, but **no non-anchor fitted quantity calibrates either runtime model**. Do not inaccurately promise that no non-anchor fit is performed.

F reproduction uses `ac.coefficient_model(states,args)` and `ac.s1_fit_surface(states,cal,args,'E4')` unchanged. Its quadratic fits are confined to the F branch.

FL calibration, in this order:

1. **Gaze line.** Copy five training-only `state['fit']['coef']` arrays (5 x 10 x 2), record each anchor's largest absolute dropped normalized coefficient in deg, then set the fourteen forbidden positions to exact zero. Fit the resulting 5 x 20 target matrix with `ac.linear_fit` on the 5 x 2 design `[1,A]`. Reshape to `(2,10,2)`, assert forbidden intercepts and slopes are exactly zero, and supply scale, bounds `(0.,4.)` and a truthful degree-1 record. `ac.evaluate_gaze` handles this shape unmodified.
2. **Size line.** Fit the five measured anchor `cal['mu'][cal['anchors']]` values on that same `[1,A]` design using `ac.linear_fit`, obtaining `u0,u1`. Build a separate `cal_FL`: replace its entire 21-value `mu` array with `u0+u1*cal['A']` and rebuild the consumed/reported runtime size metadata to describe this fitted line. The unmodified table/residual helpers interpolate its five anchor samples; interpolation of samples of one line evaluates that line. Retain the measured anchor values separately as calibration observations, not runtime ordinates. Do not copy contradictory piecewise-measured or quadratic metadata into FL's saved record.
3. **Gamma anchor fits, then line.** Do **not** call `ac.s1_fit_surface` for FL: it unconditionally fits `[1,A,A^2]`. Instead reproduce only its existing anchor fit: for each of the five anchors, compute true-gaze tangents, target `state['mu_raw']/cal_FL['mu'][index]-1`, and call the unchanged `ac.linear_fit(ac.s1_size_design(tau[train],'E4'), target[train], context)`. These five 5-component vectors form a 5 x 5 target matrix. Fit them directly on the 5 x 2 `[1,A]` design using `ac.linear_fit`, with rank 2 and a linear-only trend record. Retain each anchor's fit record and coefficients. Any diagnostic using `ac.s1_diagnostic` has `field_lt12` available from preparation.
4. Build the FL surface with E4 basis, `gamma_A00` from the first anchor fit, grid `np.arange(401)*.01`, and truthful anchor/trend records. Store the actual gamma law as `(2,5)`. Append a third **exact zero** row only in the runtime compatibility view, since unmodified `ac.s1_surface_table` and `fin.size_value` index three rows. No quadratic fit is performed for FL and no padding row is counted as an independent value. Metadata must identify the genuine rank-2, two-column fit, not a copied quadratic fit.

All fits use unchanged full-rank and column-scaled condition <= 1e8 gates, with the existing rcond; report ordinary cubic and scaled-design checks separately. Fit failure stops with exit 3: no lower rank, refit on fewer anchors or fallback constants. Changing mu_cal affects both table generation **and** final size-residual evaluation, so FL coverage, clipping and stopping statistics must be measured anew; none can be copied from F.

### 16.3 Scoring, reproduction and verdict

For F and FL use `fin.run_loop(state,cal_row,model_row,surface_row)` with its `law` argument left None, then `fin.score` with F's same view and `Rc=1000*sqrt(2)*H0*(1+2*q0)`. Never call the unrelated LF calibration or runtime. Score every state. Gaze error is the two-axis norm in degrees times 60 (arcmin); A error is absolute estimated-minus-true A in D. Any failed/nonfinite state remains in the denominator and makes its group RMS and maximum infinite. Pool state arrays or exact sums of squares/counts, never rounded shard RMS or maxima.

Produce 42 shard rows (F/FL x 21), explicitly marking `anchor`/`nonanchor`, and 12 pool rows (F/FL x A00, A01-A19, A20, anchors, nonanchors, all21). Pool sizes are 10,201; 193,819; 10,201; 51,005; 163,216; 214,221. Every row reports total/valid/failed/coverage, failures by reason, clipped count, gaze RMS/max with location, A RMS/max with location, passes median/max, and counts of valid states with gaze error >1 and >0.1 arcmin. Failed states are separately counted, never silently treated as meeting a threshold. Report FL-minus-F comparisons for the pooled readouts. For an infinite metric report the first failure context, not a finite-only maximum disguised as the full maximum.

| Check | Requirement |
|---|---|
| L0 | In-process selftest, all data/preparation/calibration gates and F reproduction pass; 100% F coverage over 214,221 states |
| F gaze reproduction | A00/interior/A20 maxima 0.05193063 / 0.12489784 / 0.19039821 arcmin (`fin.AUDITED`); overall max 0.1903982096; interior RMS 0.01926065 arcmin; absolute tolerance 1e-6 **arcmin** for these gaze metrics |
| F additional cross-checks | Interior A RMS/max 0.00197210 / 0.03299789 D, compare to their quoted 8-decimal precision (absolute tolerance 1e-8 **D**); all21 passes median/max exactly 6 / 12; report these checks separately from gaze tolerance |
| L1 | FL valid 214,221 / 214,221 (100%); preserve failure denominators and report clips |
| L2 | FL all21 maximum gaze error strictly <1 arcmin (exactly 1 fails) |
| Readouts only | FL A RMS/max, gaze RMS and >0.1 counts, passes, clips and size-equation residuals; no A accuracy threshold or ring/mean criterion |

The A cross-check above verifies **F reproduction**, not scientific acceptance of FL accommodation accuracy. Supplied F precision is a reference for the future run, not newly measured evidence. If reproduction fails, investigate; do not weaken its tolerance or infer FL failure from an invalid baseline.

Emit exactly one final verdict line: `CLOSE: FL` if L0/L1/L2 pass; `CLOSE: F` if L0 passes and L1 or L2 fails; `NOT CLOSED: INVALID RUN` if L0 fails. `CLOSE: F` keeps the quadratic 80-law-value baseline and explicitly means FL did not satisfy this contract. No additional form is tried. Completed scientific FL coverage/gaze failure can still close on valid F; a calibration/numerical failure that prevents a valid comparison is an invalid run.

Every output labels the experiment **noise-free design traces; ground-truth gaze used for calibration targets and scoring only; development data, non-anchor A previously inspected, not fresh validation**. Coverage applies to A=0..4 D, field +/-12.5 deg and the specified endpoint clip rule. No noise, real-eye, off-grid, contraction or unique-fixed-point claim follows.

### 16.4 Implementation and output contract

Add only `Script/p4_linA.py`, **fewer than 200 physical lines including blanks/comments**; use small readable functions and unmodified helpers. Set `sys.dont_write_bytecode=True` before project imports. Edit no existing helper/script; do not monkeypatch imported globals, use another script's main/real_run/writer/log/guard, or generate companion code. Report a specific conflict rather than silently expand scope if the line budget or helper reuse is impossible.

Only writes are `summary.txt`, `constants.json`, `progress.log` in the dedicated script output folder, protected by a local guard equivalent to `fin.guard` for redirected/reparse/symlink/hardlink targets. No prior-result reads, per-state arrays, maps, plots, NPZ or extra output files. Documents are self-contained and never require run artifacts as inputs. The folder path is omitted in this documentation consolidation; the original script/output policy is unchanged.

`summary.txt` contains labels, hash, settings/units, all 24 independent FL law values, six reference constants, fit rank/condition checks, dropped-coefficient readouts, the shard/pool tables and comparisons, reproduction checks, L0/L1/L2, independent stored counts (FL 24/30/35; F 80/86/91), status and the single final verdict. Record per-shard maxima/locations and both threshold counts. `constants.json` saves full-precision `(2,10,2)` gaze law with structural zeros, `(2,5)` gamma law, two mu constants, terms/axes, fixed scale/origin/H0/q0/camera, anchors/grid/loop settings, fit records, script hash and run status. Any runtime padding is identified as structural, not an estimated quadratic law. Serialize with `fin.plain` and `allow_nan=False`. Progress records selftest, loading/preparation, calibration, each model/shard and terminal status.

Implement `--selftest` with synthetic arrays only, and invoke the same selftest in process before any production trace I/O. Do not execute it in this edit-only task. It must exercise production helpers and establish:

1. Linear fits recover six synthetic intercepts/slopes and off-anchor gaze to 1e-12; nonzero forbidden anchor entries are masked and their fitted trends remain exactly zero. Fit design is rank 2 `[1,A]`, not `[1,A,A^2]`, with no fitted quadratic result. Include a non-collinear anchor perturbation leaving a residual rather than fitting it with an added degree.
2. Both `ac.s1_surface_table` and `fin.size_value` match the full product `(u0+u1*A)*(1+E dot (gamma0+gamma1*A))` to 1e-12 off anchor, using a case with a nonzero induced A^2 product. Verify compatibility padding is zero and saved/fit records remain two-row linear laws.
3. Synthetic exact-FL states, including non-anchor A, recover at 100% coverage with A within 1e-5 D under `fin.run_loop`; an out-of-range size clips and is counted; a nonfinite state fails and makes full-denominator RMS/max infinite. Include pooled bookkeeping and threshold counts.
4. Stored independent counts are 12+10+2=24, then 30/35; all three verdict branches behave correctly, including max exactly 1 arcmin failing L2. Unchanged rank-deficient-fit rejection remains effective.

Exit codes: 0 completed comparison (either closing verdict), 2 missing/invalid data, 3 numerical/preparation/calibration/reproduction failure, 4 selftest failure (as in the original Section 16/final-script convention). Preserve the distinction between a state failure measured by L1 and a global run-invalid failure. A stopped run never reports completion.

Future production command, documented only, after independent static audit and subsequent execution authorization:

```powershell
& 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe' Script\p4_linA.py
```

The future runner captures `$LASTEXITCODE` in the same shell. No script, selftest, experiment, build or import-based check is executed in the present task.

### 16.5 Audit and later documentation

Sequence now: gpt-6-astra/high plan/pointer audit; gpt-6.1-sol/xhigh edit-only implementation against revision 4; gpt-6-astra/high independent static audit. Return defects for implementation and re-audit. Static audit checks the FL/F boundary, field_lt12 preparation, anchor-only calibration despite incidental non-anchor checks, linear-only FL fit records, exact forbidden zeros, induced product, mu line in both helper paths, gates, denominator/threshold/pooling correctness, three guarded outputs, <200 lines and no imported-helper edits. No execution is part of this request.

After later execution authorization: gpt-6-luna/low one run, then gpt-6-astra/high results audit. The prescribed Haiku 5.5 build/run-only sandbox fallback is unavailable here; report an actual block instead of silently substituting a model. Native background agents preserve the prescribed role/model/effort because the documented slash-command dispatcher is unavailable in this session.

Only after a valid results audit, append a self-contained closing record to `Record.md` with copied constants, equations, F/FL pooled/per-shard metrics, coverage/failures/clips/passes, maxima locations, thresholds, counts, caveats, script hash and audit/verdict. Do not fabricate FL results or overwrite concurrently rewritten model documentation. `CLOSE: F` must explicitly retain F's quadratic baseline. A physical forward lens model, ring and mean goals remain outside this closure.

Historical pointer handling for this experiment: `Record.md` then pointed to Section 16 revision 4. The absent root `P4_SPEC.md` was not recreated; its archived copy remained historical. The conditional old `P4_MODEL.md` status-line edit did not apply to the concurrently rewritten document. Current pointers now use Section 17, accepted FL theory in `P4_MODEL.md`, and procedures/constants/evidence in `P4_IMPLEMENTATION.md`. The obsolete root `CURRENT_MODEL.md`, `Theory.md` and `P4_SPEC.md` remain absent and are not prerequisites.
