# Estimating eye rotation and translation from P1 and P2

The estimator fits four eye-pose parameters jointly. XDE and YDE are translations in mm. ADE and BDE are rotations in degrees. Its inputs are the individual image-plane X and Y positions of P1 and P2 in each available view and field. Each sensor needs a stable, calibrated coordinate frame.

The [physical calibration and tracking model](#calibrating-both-surfaces-and-tracking-the-eye-from-individual-spots) predicts those spots directly from the fitted anterior and posterior corneal surfaces. That section gives the current Python estimator, its visibility limits, and the gaze precision measured in simulation. The table below describes the earlier CODE V grid interpolation study.

## Which models are used?

| Model | Input → output | How it works |
|---|---|---|
| CODE V optical model | Eye pose → chief-ray image positions | The macro moves the eye at surface `RC`. P11 and P12 are front-corneal reflections in two opposite views. P21 and P22 are the corresponding back-corneal reflections. F1 and F2 are horizontal object fields at +2 and −2 mm. The lens wavelength is 850 nm. |
| Continuous forward model | Any pose inside the calibration bounds → predicted image coordinates | A tensor-product interpolant uses a quadratic in each translation and a cubic spline with not-a-knot end conditions in each rotation. Each zoom, field, and image coordinate has its own predicted value. |
| Inverse pose estimator | Measured image coordinates → XDE, YDE, ADE, BDE | Start at the calibration pose closest to the observation in image-coordinate space. Use bounded nonlinear least squares to find the continuous pose that minimizes the sum of squared image-position residuals. The validation fits used equal weights. |

The forward table contains all 23,409 combinations of XDE and YDE at −1, 0, +1 mm and ADE and BDE from −25° to +25° in 1° steps. Arrays such as `p11_f1_x_mm` have axis order `(xde_mm, yde_mm, ade_deg, bde_deg)`. The collector saves the optical forward table. The continuous inverse described here was exercised in numerical validation runs. [Lens prescription](../../Lens/p2_finite.seq) · [Ray-tracing script](../p2_finite_joint_raytrace.py) · [Calibration pickle](../../data/p2_raytrace/p2_finite_four_zoom_xyde_ade_bde_3x3x51x51.pkl)

## How the measurements separate rotation and translation

Both motions move both spots. What distinguishes them is **how far P2 moves for a given movement of P1**. The table gives centered finite-difference slopes about the zero pose, using ±1 mm or ±1°. For this illustration only, each spot position is averaged over both views and fields.

| Applied eye motion | Image component | P1 slope | P2 slope | P2/P1 movement ratio |
|---|---|---:|---:|---:|
| XDE translation | X | −258.38 µm/mm | −290.96 µm/mm | 1.126 |
| BDE rotation | X | −27.13 µm/° | −38.12 µm/° | 1.405 |
| YDE translation | Y | −199.42 µm/mm | −211.52 µm/mm | 1.061 |
| ADE rotation | Y | +20.95 µm/° | +27.84 µm/° | 1.329 |

For example, let `x1` and `x2` be centered changes in P1 and P2 image X, in µm. Then `(x2 − 1.12608 x1) / (−7.564)` estimates BDE in degrees, because the translation terms cancel. Conversely, `(x2 − 1.40487 x1) / 72.036` estimates XDE in mm, because the rotation terms cancel. The Y slopes separate YDE and ADE in the same way. These are local relations. Across the full angular range the inverse fits the individual coordinates jointly so that the sensitivities can vary with eye pose.

## Can F1 alone replace F1 and F2?

F1 alone supplies **8 coordinates** per pose (four zooms × image X and Y). F1+F2 supplies **16**. For both configurations the image-coordinate sensitivity matrix has rank four at all 23,409 sampled poses. Both can locally distinguish the four pose variables in the model.

**Matched accuracy and step test.** The two fits used the same interpolant, pose bounds, and 24 direct CODE V observations. The F1-only fit selected just the F1 coordinates before initializing and solving. At each of four base poses we traced the base, four individual perturbations (0.5 µm XDE or YDE, 0.5 arcmin ADE or BDE), and one combined perturbation. Two bases had off-grid translations and simultaneous rotations. All 192 zoom/field rays succeeded. The saved fixture contains `poses` in calibration axis order and `obs_um` in zoom, field, then X/Y order. [Paired validation samples](../../data/p2_raytrace/p2_finite_joint_precision_24poses.npz)

| Largest noiseless error | XDE (µm) | YDE (µm) | ADE (arcmin) | BDE (arcmin) |
|---|---:|---:|---:|---:|
| Absolute pose, F1 + F2 | 0.539 | 0.695 | 0.053 | 0.168 |
| Absolute pose, F1 only | 0.632 | 0.822 | 0.156 | 0.230 |
| Recovered step from base, F1 + F2 | 0.00148 | 0.00089 | 0.00014 | 0.00055 |
| Recovered step from base, F1 only | 0.00148 | 0.00070 | 0.00026 | 0.00055 |

Both configurations resolved the small steps and met the 1 µm and 1 arcmin absolute-error targets on these four neighborhoods. F1 alone showed larger maximum absolute errors on all four axes. A separate check withheld 324 combined-angle poses from a 2° angular calibration at the nine sampled translations. Both fits gave maximum angular errors below 0.0023 arcmin there. That check isolates angular interpolation at calibrated translation settings.

**Precision with image noise.** The table gives the largest predicted single-frame standard deviation for each parameter across the grid. It assumes independent 50 nm RMS localization noise on every retained image coordinate and an accurately calibrated sensor frame. The calculation uses finite differences of the optical table and the local least-squares covariance `σ²(JᵀJ)⁻¹`, where `J` contains the four pose sensitivities.

| Fields retained | XDE (µm) | YDE (µm) | ADE (arcmin) | BDE (arcmin) |
|---|---:|---:|---:|---:|
| F1 + F2 | 0.65 | 0.87 | 0.51 | 0.36 |
| F1 only | 0.94 | 1.28 | 0.76 | 0.55 |

**Decision.** At equal per-coordinate noise, F1 alone meets the modeled **1 arcmin gaze** target at one standard deviation throughout the sampled grid. YDE sets the tighter limit for meeting **both 1 µm translation and 1 arcmin gaze** on each axis. The image-plane localization noise must be below approximately **39 nm RMS for F1 alone** or **57 nm RMS for F1+F2**, before allowing for systematic error. The median same-pose uncertainty increases by about 42% when F2 is removed. Measuring the actual localization noise and its correlation between fields will show how much F2 improves precision on the instrument.

For a hardware decision, compare the two readouts at the intended exposure and frame rate. Measure repeated-frame precision on a stationary eye model, then check absolute bias against independently measured translations and rotations at intermediate poses. These tests address different parts of the accuracy budget.

## Can an artificial eye supply the P1 translation-to-rotation gain ratio?

Define the horizontal multiplier as the local slope of P1 image X versus XDE divided by its slope versus BDE. Define the vertical multiplier using P1 image Y versus YDE and ADE. Both multipliers have units of degrees/mm. Multiplying a measured human rotation gain (µm/°) by the appropriate multiplier predicts a translation gain (µm/mm) **if the multiplier transfers**.

The following CODE V tests average the signed P1 slopes over Z1/Z2 and F1/F2 before division. At straight-ahead gaze, `RDY S4` sets the anterior radius, `K S4` sets its conic, and paired commands `THI S2 d`, `THI S3 −d` set the pivot-to-vertex distance while preserving the neutral corneal vertex. The baseline conic is −0.15.

| Radius (mm) | Pivot distance (mm) | XDE/BDE gain ratio (°/mm) | YDE/ADE gain ratio (°/mm) |
|---:|---:|---:|---:|
| 7.50 | 13.8 | +9.104 | −9.098 |
| 7.77 | 13.8 | +9.512 | −9.505 |
| 8.00 | 13.8 | +9.890 | −9.882 |
| 8.30 | 13.8 | +10.430 | −10.422 |
| 8.00 | 12.8 | +11.953 | −11.942 |
| 8.00 | 14.8 | +8.434 | −8.429 |

At the same 8 mm radius, moving the pivot from 13.8 to 14.8 mm left the neutral horizontal translation gain at −254.52 µm/mm and changed the rotation gain from −25.74 to −30.18 µm/°. Using the 13.8 mm multiplier with the 14.8 mm rotation gain overestimates the magnitude of the translation gain by 17.3%. A sphere provides a geometric check. With conic zero and pivot distance 13.8 mm, the simulated effective lever arm was 5.800 mm, equal to the pivot distance minus the 8 mm sphere radius. At fixed radius and pivot, the horizontal multiplier ranged from 9.879 to 9.901 °/mm for conics 0 through −0.30. For conic −0.15 it reached 10.539 °/mm at BDE +15°.

The radius helps predict the gain ratio. Transfer also requires accounting for the rotation center and the gaze at which the gain is measured. All 680 recorded rays passed the status and stop checks. Halving the central-difference steps from 0.01 to 0.005 (mm or degrees) changed the multipliers by at most 0.000008 °/mm. [Test script](p2_finite_p1_radius_gains.py) · [Per-ray data and geometry readbacks](../../data/p2_raytrace/p2_finite_p1_radius_gains.pkl)

## How does the forward model change with anterior corneal radius?

The reference geometry used a 7.77 mm anterior radius, −0.15 anterior conic constant, 13.8 mm rotation-center distance, and 6.4 mm posterior radius for P2. The sweep changed S4 in every zoom. At each radius, CODE V traced F1 image X and Y for P11, P12, P21, and P22 over both rotations and both lateral translations. The training radii were 7.50, 7.77, and 8.30 mm. The two held-out radii were 7.64 and 8.00 mm.

At a fixed physical pose, let the eight-coordinate image vector be **F** and let ΔR = R − 7.77 mm. A first-order rule **F** ≈ **F**₀ + ΔR **S** uses a separate sensitivity **S** at each pose. A second-order rule adds (ΔR)² **C**. Both were fitted on the three training radii and tested on 120 matched, translated poses in each held-out eye. All test rays traced successfully in the initial sweep. The gaze range was ±25° on both axes.

| Radius dependence | Spot-coordinate RMS / max (µm) | P1 − P2 RMS / max (µm) |
|---|---:|---:|
| Use 7.77 mm model directly | 16.064 / 49.754 | 29.453 / 71.224 |
| Linear at each pose | 0.392 / 1.188 | 0.687 / 1.742 |
| Quadratic at each pose | 0.035 / 0.153 | 0.048 / 0.109 |

The baseline model captures most of the radius response once a pose-dependent slope is supplied. The difference signal retains a measurable quadratic dependence on radius. The corresponding RMS and maxima are pooled over both held-out radii, image components and test poses. [Ray collector](p2_finite_quadratic_geometry_raytrace.py) · [Transfer analysis](p2_finite_quadratic_geometry_fit.py)

A single affine transformation of the nominal eight-coordinate image vector across all gazes and translations gave 1.596 µm RMS and 8.196 µm maximum raw spot error. That transformation was learned from the artificial training eyes and scaled by ΔR. Fitting an unrestricted affine transformation to each target eye using its 81 zero-slip calibration gazes gave 4.963 µm RMS and 11.638 µm maximum error on the translated poses. Calibration at multiple known radii supplies the missing pose-dependent sensitivity. 

For the conditional image model, **D** is the difference between the two surface-mean image positions and **M** is their midpoint. The coordinate offsets u and v are measured in image mm from the nominal zero-slip midpoint at each gaze. In this common basis, the u², uv, and v² coefficients of **D** changed by 0.965 µm/mm² RMS across the two test radii, both output coordinates and all 81 gaze nodes. A linear radius rule left 0.0471 µm/mm² RMS error (4.88% of the change). A quadratic radius rule left 0.00483 µm/mm² (0.50%). 

### Is each quadratic coefficient linear in corneal radius?

For each of the six coefficients, C₀(g) is its measured value at R₀ = 7.77 mm and gaze g. The radius line is C(R,g) = C₀(g) + S(g)(R − R₀). The two training radii on either side of the reference were 7.50 and 8.30 mm. The table gives C₀ and S at ADE = BDE = +12.5°. Each percentage is the RMS prediction error over the held-out radii 7.64 and 8.00 mm and all 81 gazes, divided by the RMS measured change in that same coefficient from C₀. The final column restricts S(g) to αC₀(g) + β, with one fitted α and β per coefficient across all gazes.

| Output | Term | C₀ (µm/mm²) | S (µm/mm² per mm of radius) | Error with separate S at each gaze | Error with S inferred from C₀ alone |
|---|---|---:|---:|---:|---:|
| Dₓ | u² | −8.116 | +1.480 | 10.42% | 18.59% |
| Dₓ | uv | −0.951 | −5.416 | 0.64% | 49.51% |
| Dₓ | v² | +1.501 | +3.292 | 2.24% | 39.09% |
| Dᵧ | u² | +2.985 | +0.772 | 8.96% | 29.35% |
| Dᵧ | uv | −6.033 | −3.135 | 6.75% | 12.33% |
| Dᵧ | v² | −4.252 | −7.155 | 0.59% | 11.56% |

All six depart from an exact straight line at some gazes. For example, at the displayed gaze, the Dₓ u² slope is +0.643 per mm below R₀ and +1.698 per mm above R₀. For Dₓ uv the corresponding slopes are −5.355 and −5.432. 

### Gaze estimates from the radius-dependent model

The image-only inverse used the observed midpoint and all four F1 spots, with ADE and BDE as its only outputs. The following errors are per angular component, pooled across both test radii and 240 translated test poses.

| Radius transfer and subject information | Gaze RMS (arcmin) | Largest absolute component error (arcmin) |
|---|---:|---:|
| Linear radius dependence, known radius | 1.702 | 5.753 |
| Quadratic radius dependence, known radius | 0.315 | 1.278 |
| Quadratic radius dependence, effective radius fitted from nine zero-slip fixations | 0.300 | 1.137 |
| Quadratic radius dependence, known radius and target zero-slip anchors at all 81 gaze nodes | 0.298 | 1.133 |
| Target eye's own coefficients and the same 81 anchors | 0.298 | 1.137 |

The nine-fixation quadratic fit recovered effective radii of 7.64015 and 7.99958 mm. These are noiseless, single-prescription-family results spanning ±1 mm in XDE/YDE in calibration and ±25° in ADE/BDE. They support a radius-dependent artificial-eye prior. The observed maximum gaze errors exceed one arcminute. Transfer across different posterior shapes, rotation-center distances or human subjects requires separate measurements.

The corrected first pass recorded 30 CODE V surface-1 failures, 602 skipped records and 16,348 verified rays. Selective re-aiming recovered 630. For the remaining two at R = 8.30 mm, explicit F1 rays were solved to the center of stop S9 and independently confirmed with aperture checking enabled. Their stop residuals were below 1.6 × 10⁻¹¹ mm. All 16,980 final rays passed the 10⁻⁶ mm stop-radius tolerance. The nominal common-node comparison agreed with the earlier joint sweep to 2.62 × 10⁻⁹ mm. [Verified rays](../../data/p2_raytrace/p2_finite_quadratic_geometry_rays.pkl) · [Fitted coefficients and validation errors](../../data/p2_raytrace/p2_finite_quadratic_geometry_fit.pkl)

## Separate P1 and P2 quadratic fits at symmetric corneal radii

At each known gaze, P1 = (P11 + P12)/2 and P2 = (P21 + P22)/2 were fitted separately from the measured F1 rays. Each fit predicts the X and Y image position from the observed midpoint M = (P1 + P2)/2. The inputs u and v are the X and Y offsets of M from the 7.77 mm eye's zero-slip midpoint at that gaze. The four polynomials have the form a₀ + aᵤ u + aᵥ v + aᵤᵤ u² + aᵤᵥ uv + aᵥᵥ v², with image position in µm and u and v in mm. The newly traced 7.54 mm eye passed all 3,396 ray checks. The 8.00 mm and 7.54 mm targets are equidistant from the 7.77 mm reference.

| Position at ADE = BDE = +12.5° | Radius (mm) | Constant | u | v | u² | uv | v² |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 X | 7.54 | −574.9370 | 958.9893 | −0.0862 | −4.1395 | +0.1409 | +0.3762 |
| P1 X | 7.77 | −561.7130 | 946.5920 | +0.5171 | −4.0581 | −0.4756 | +0.7505 |
| P1 X | 8.00 | −549.1152 | 934.7164 | +1.0989 | −3.9021 | −1.0983 | +1.1291 |
| P1 Y | 7.54 | 265.1414 | −2.4924 | 977.2028 | +1.3719 | −2.5852 | −1.2955 |
| P1 Y | 7.77 | 254.7592 | −2.5316 | 971.7812 | +1.4927 | −3.0166 | −2.1261 |
| P1 Y | 8.00 | 244.7661 | −2.5392 | 966.5207 | +1.5874 | −3.3899 | −2.9513 |
| P2 X | 7.54 | −642.5180 | 1041.0107 | +0.0862 | +4.1395 | −0.1409 | −0.3762 |
| P2 X | 7.77 | −655.7420 | 1053.4080 | −0.5171 | +4.0581 | +0.4756 | −0.7505 |
| P2 X | 8.00 | −668.3397 | 1065.2836 | −1.0989 | +3.9021 | +1.0983 | −1.1291 |
| P2 Y | 7.54 | 324.4022 | +2.4924 | 1022.7972 | −1.3719 | +2.5852 | +1.2955 |
| P2 Y | 7.77 | 334.7844 | +2.5316 | 1028.2188 | −1.4927 | +3.0166 | +2.1261 |
| P2 Y | 8.00 | 344.7776 | +2.5392 | 1033.4793 | −1.5874 | +3.3899 | +2.9513 |

P1 + P2 = 2M is linear in u and v. Thus for a chosen coordinate the P1 and P2 coefficients of u², uv, and v² sum to zero. The separate fits confirmed this identity to 9 × 10⁻¹² µm/mm² across the gaze and radius grid. The two fits therefore give the same normalized radius-law errors for these quadratic image terms.

Radius dependence was fitted separately for every coefficient and gaze using 7.50, 7.77, and 8.30 mm, then tested at 7.54 and 8.00 mm. The pure R² rule predicts C₀(R/7.77)². The affine R² rule predicts C₀ + k(R² − 7.77²). The general quadratic rule predicts C₀ + sΔR + q(ΔR)², where ΔR = R − 7.77 mm. The s and q columns below describe the P1 fits at the displayed gaze. For P2 their signs reverse. Errors are RMS over the two held-out radii and 81 gazes, divided by the measured RMS change in the individual coefficient from its reference.

| Image coordinate and term | P1 s | P1 q | Linear in R | Proportional to R² | Affine in R² | General quadratic |
|---|---:|---:|---:|---:|---:|---:|
| X u² | +0.4994 | +0.6594 | 16.55% | 51.31% | 18.76% | 0.79% |
| X uv | −2.6905 | −0.0483 | 1.07% | 95.18% | 3.37% | 0.09% |
| X v² | +1.6341 | +0.0325 | 3.91% | 89.84% | 3.16% | 0.32% |
| Y u² | +0.4721 | −0.2351 | 14.18% | 43.57% | 16.60% | 0.60% |
| Y uv | −1.7586 | +0.5234 | 10.84% | 59.55% | 13.43% | 0.49% |
| Y v² | −3.5980 | +0.0556 | 0.90% | 87.10% | 3.62% | 0.04% |

The two-parameter radius correction predicted every quadratic image coefficient within 0.8% RMS of its radius-induced change on the two test eyes. [7.54 mm ray data](../../data/p2_raytrace/p2_finite_quadratic_geometry_r7p54_rays.pkl) · [Separate-fit script](p2_finite_symmetric_radius_surface_fits.py)

## Direct P1 calibration at zero translation

During calibration each fixation supplies known gaze angles and measured P1 sensor coordinates. The forward model predicts the coordinates directly from the anterior vertex radius $R$, conic constant $K$, and neutral vertex-to-rotation-center depth $L$. XDE and YDE are zero. P11 and P12 retain their native camera axes, and F1 and F2 retain their distinct source positions. [Implementation](../p1_finite_analytic_calibration.py)

In the neutral eye frame, the corneal vertex is the origin, positive Z points into the eye, and the pivot is at $(0,0,L)$. A surface point $(x,y,z)$ satisfies $x^2+y^2+(1+K)z^2-2Rz=0$ on the anterior branch. Rotate this surface about the pivot by the known ADE and BDE. With the finite source and camera stop fixed, solve for the point where the outward surface normal bisects the unit directions toward the source and the stop center. The implementation independently reflects the incident unit vector and checks where the outgoing ray crosses the stop plane.

In the nominal CODE V camera, the stop is at the front nodal center. The signed distance from the rear nodal center to the sensor is $-5.704301867+(-5.83)-(-3.2)=-8.334301867$ mm. The chief-ray sensor coordinates are this distance times $(d_x/d_z,d_y/d_z)$ in camera axes. These distances come from the lens prescription. [Camera and sensor definition](../../Lens/p2_finite.seq)

The forward check used one eye with $R=7.77$ mm, $K=-0.15$, and $L=13.8$ mm. There were 2,601 gaze pairs from −25° to +25° and four P1 rays per gaze. Of 10,404 geometrical rays, 9,972 had their reflection inside the 5 mm S4 aperture. Their two-dimensional sensor displacement from CODE V had RMS 0.000519 nm and maximum 0.00549 nm. The remaining 432 intersections lie outside the specified reflecting aperture and are flagged in the table. These residuals quantify numerical agreement with this prescription.

For the inverse calibration, `fit_biometry` minimizes the sum of squared differences between the measured and predicted P1 coordinates over the known fixations, views, and fields. Supply the observed spots in millimetres in their calibrated sensor frames. Missing spots can be represented by NaN. A check started from $R=8.0$ mm, $K=-0.40$, and $L=14.5$ mm and used 25 gaze pairs formed from −20°, −10°, 0°, +10°, and +20° on each axis. The fit recovered $R=7.770000$ mm, $K=-0.150000$, and $L=13.800000$ mm. On the remaining 9,872 in-aperture rays the sensor RMS error was 0.000514 nm. This tests recovery from simulated calibration measurements with known instrument geometry. Real-eye precision also depends on fixation, spot localization, and instrument calibration.

## Calibrating both surfaces and tracking the eye from individual spots

During calibration, the targets give the gaze angles and the eye is at its reference position. First fit the anterior radius, conic constant, and rotation-center depth to the measured P1 sensor coordinates. Carry those estimates into the P2 model and fit the posterior radius, conic constant, and central corneal thickness to the measured P2 coordinates at the same fixations. The P2 predictor applies Snell's law at the anterior surface on entry and exit and reflects at the posterior surface. This calibration holds the instrument geometry and the corneal refractive index fixed, with $n=1.36873$ at 850 nm for this prescription.

Two different starting prescriptions both recovered the simulated eye from 25 zero-translation CODE V gaze targets. The uncertainty column below assumes independent 50 nm standard deviation on each sensor coordinate and known fixation angles. It propagates uncertainty from the anterior fit into the posterior fit.

| Fitted parameter | Recovered value | Predicted calibration standard deviation |
| --- | ---: | ---: |
| Anterior radius | 7.770000 mm | 0.335 µm |
| Anterior conic constant | −0.150000 | 0.000117 |
| Rotation-center depth | 13.800000 mm | 0.348 µm |
| Posterior radius | 6.400000 mm | 0.306 µm |
| Posterior conic constant | −0.275000 | 0.000092 |
| Central corneal thickness | 0.550000 mm | 0.023 µm |

For tracking, hold this calibrated eye fixed and vary four pose coordinates together. They are ADE and BDE in degrees and XDE and YDE in millimetres, with translation defined relative to the glasses. Each candidate pose predicts an X and Y sensor position for every visible, identified spot. Estimate the pose by minimizing the sum of squared sensor-coordinate residuals for those spots. Keeping the positions in their calibrated camera frames preserves the shared image motion that helps constrain translation. With two fields in each camera and both reflecting surfaces, a frame supplies up to 16 scalar observations.

The Python implementation is in [p1_p2_finite_calibration.py](../p1_p2_finite_calibration.py). `calibrate_cornea` accepts gaze arrays in degrees and P1 and P2 observations in millimetres, keyed by view and field. Build a `JointPoseEstimator` once from the fitted cornea, then call `estimate(raw_xy_mm)` for each frame. Its eight rows, in order, are P11/F1, P11/F2, P12/F1, P12/F2, P21/F1, P21/F2, P22/F1, and P22/F2. Each row contains sensor X and Y. Pass NaN for missing measurements. The tested tracking range is ±25° on each rotation and ±1 mm on each translation.

To check a frame against a precision target, supply the estimated standard deviation of a sensor coordinate, for example `estimate(raw_xy_mm, centroid_noise_nm=50)`. The result carries `gaze_rms_arcmin` and `translation_rms_um` for that frame's visible spots and fitted pose. A rank-deficient frame raises an error. A full-rank fit can still report large uncertainty.

### Gaze and translation precision for the simulated eye

XDE and YDE describe the eye relative to the glasses. In this model the cameras and LEDs form a rigid assembly, so a rightward shift of the entire frame is equivalent to a leftward eye displacement of the same size. The 25 calibration fixations define zero shift. The four-parameter tracker estimates the unknown relative shift anew on each frame.

The [zero-translation P1−P2 gaze map](#gaze-from-paired-differences-at-the-calibration-position) and the independent-pose checks at [100 nm](#independent-code-v-poses-at-100-nm-centroid-noise), [70 nm](#single-frame-results-at-70-nm), and [75 nm](#record-level-rms-at-75-nm-with-unknown-translation) give results for each sensor-noise setting.

The [joint tracking check](p1_p2_finite_joint_check.py) estimated 24 separately traced CODE V poses from the observed spots, using image-based starting values. Twenty-one records had gaze angles outside the 25 calibration directions. Across all 24 noiseless records, the largest great-circle gaze error was $7.24\times10^{-6}$ arcmin and the largest planar translation error was $1.24\times10^{-5}$ µm. This checks the optical calculation and inverse solver. 

Across the 23,409 simulated poses, with 50 nm independent noise per available sensor coordinate and fixed calibrated biometry, 23,141 poses (98.9%) had predicted two-dimensional gaze RMS below 1 arcmin. Over the 23,165 full-rank poses, gaze RMS had a median of 0.386 arcmin and a 95th percentile of 0.566 arcmin. Planar translation RMS had a median of 0.752 µm and a 95th percentile of 1.083 µm. These percentiles describe variation **across poses**. The angular RMS at one pose is the root-sum-square of the two local angular uncertainties on the gaze sphere.

The aperture explained all 268 exceptions. At 244 poses only one P2 spot remained visible, leaving two coordinates for four unknowns. At 24 poses two P2 spots remained and the inverse was too sensitive to noise. At zero translation, all 2,589 full-rank gazes were below 1 arcmin RMS, and the other 12 gazes had only one visible spot. The simulation assumes detected spots have been assigned to the correct camera, field, and surface.

At straight-ahead gaze and zero shift, the predicted single-frame RMS was 0.490 arcmin for gaze and 0.981 µm for translation. Propagating the uncertainty from the 25-target calibration gave gaze RMS of 0.390–0.490 arcmin across four representative poses. In a separate check, the nonlinear inverse converged in all 48 trials with noise added directly to CODE V coordinates (12 per pose). Pooled gaze RMS was 0.438 arcmin and translation RMS was 0.842 µm. Of the 48 gaze errors, 45 were below 1 arcmin and the largest was 1.142 arcmin. Run the joint check with `--noise-trials 12` to repeat this test. Measured centroid noise, fixation error, and instrument calibration determine how these predictions transfer to a real eye.

### Gaze from paired differences at the calibration position

At known fixations and zero translation, define a two-dimensional function for each camera and source. For a gaze $g=(\mathrm{ADE},\mathrm{BDE})$, its output is the sensor vector $D_j(g)=P_{1j}(g,0,0)-P_{2j}(g,0,0)$. The four pairs are P11−P21 for F1 and F2, and P12−P22 for F1 and F2. The calibrated optical model evaluates all four functions directly. For an observation at the reference position, estimate gaze by varying just the two angles to minimize the sum of squared differences between measured and predicted $D_j$. Each pair needs both spots visible. [Forward and inverse gaze functions](p1_p2_finite_difference_gaze.py)

On 2,576 gaze pairs outside the 25 calibration directions, the model predicted the 9,872 visible CODE V differences with 0.00069 nm two-dimensional sensor RMS discrepancy. For four tested gaze directions with 12 independent noisy frames each and 100 nm noise per raw sensor coordinate, the difference-only inverse produced 0.985 arcmin pooled gaze RMS. The RMS at an individual direction ranged from 0.647 to 1.444 arcmin. 

For equal independent noise on P1 and P2, the measurement noise on each difference coordinate is $\sqrt{2}\,\sigma$. To examine alternative costs, decompose a pair of spot residuals into $m=(r_1+r_2)/\sqrt{2}$ and $d=(r_1-r_2)/\sqrt{2}$. Fit the sum of $\|m\|^2+w\|d\|^2$ over pairs and retain the ordinary squared residual for an unmatched spot. The weight $w=1$ exactly reproduces the raw-coordinate cost. With other weights, propagate the original sensor noise through the weighted inverse. The local predictions below are two-dimensional gaze RMS at straight ahead, using 100 nm independent noise per raw X and Y coordinate.

| Cost used for gaze | Translation fixed to its calibration value | Translation also estimated |
| --- | ---: | ---: |
| Raw coordinates ($w=1$) | 0.107 arcmin | 0.980 arcmin |
| Double weight on differences ($w=2$) | 0.108 arcmin | 0.980 arcmin |
| Fourfold weight on differences ($w=4$) | 0.116 arcmin | 0.980 arcmin |
| Paired differences alone | 0.726 arcmin | 167.2 arcmin |

The unknown-translation column fits four pose variables. The fixed-translation column fits two. At neutral gaze, a 1 arcmin BDE change resembles a 1.99 µm XDE change in the raw sensors. The largest residual coordinate after accounting for that translation is 0.062 µm. The estimator accepts a different $w$ through `estimate(raw_xy_mm, difference_weight=w, centroid_noise_nm=100)`.

On the same 48 noisy frames with unknown translation, the joint estimator produced gaze RMS of 0.8754, 0.8789, and 0.8822 arcmin at weights 1, 2, and 4. Giving extra weight to differences brought no gain in this noise test. The zero-shift gaze map is sensitive to subsequent slip. At neutral gaze in a noiseless simulation, a 10 µm X shift alone appeared as +1.788 arcmin BDE, and a 10 µm Y shift alone appeared as −1.050 arcmin ADE. 

### Independent CODE V poses at 100 nm centroid noise

A further 40 gaze pairs were distinct from the calibration, the integer-degree grid, and the earlier 24-record test. Thirty-two scrambled Sobol samples span the two rotations and two translations. Eight samples straddle predicted aperture transitions. The macro traced both fields at all four zooms, recorded each sensor position and S4/S5 intercept, and verified the commanded pose and stop crossing. Continuing rays from neutral gave 320 successful traces and 269 spots inside the physical apertures. Default aiming initially reached an out-of-aperture root for two P2 rays. The neutral-continuation result and the initial traces are both saved. The final physical visibility masks agreed with the optical model for all 320 rays. [Continued CODE V traces](../../data/p2_raytrace/p1_p2_finite_offgrid_40poses_continued.npz) · [Reproducible check](../p1_p2_finite_offgrid_check.py)

For the 32 spread poses, the calibrated model blindly recovered all 32 noiseless poses. With 12 independent trials per pose at 100 nm per sensor coordinate, all 384 fits converged. The pooled gaze RMS was 0.808 arcmin and translation RMS was 1.566 µm. Of those frames, 302 had gaze error below 1 arcmin. At the eight deliberately chosen aperture cases, four had just one P2 spot and could not constrain four unknowns. The other four yielded 48 noisy fits with 1.788 arcmin pooled gaze RMS and 3.450 µm translation RMS.

### Single-frame results at 70 nm

The following trials use independent Gaussian noise of 0.070 µm standard deviation on each raw sensor X and Y. They reuse the same CODE V rays, standardized random draws, and fixed corneal calibration as the 100 nm check. The estimator fits both gaze angles and both lateral translations from all available spot positions. Angular errors are great-circle distances and translation errors are planar distances. RMS and maximum error use solved frames. The last column counts all attempted frames.

| Independent pose set | Frames solved | Gaze RMS | Maximum gaze error | Translation RMS | Frames within 1 arcmin |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 spread poses | 384/384 | 0.566 arcmin | 2.435 arcmin | 1.096 µm | 359/384 |
| 8 aperture-transition poses | 48/96 | 1.251 arcmin | 3.187 arcmin | 2.415 µm | 32/96 |

Among the 48 solved edge frames, 32 were within 1 arcmin. Four of the eight edge poses supplied only one P2 spot and could not determine four unknowns. In the separate 23,409-pose grid calculation, 23,037 poses (98.4%) had predicted gaze RMS below 1 arcmin. The median prediction among full-rank poses was 0.541 arcmin. At straight ahead the predicted gaze RMS was 0.686 arcmin with unknown translation and 0.075 arcmin with translation held fixed.

For a direct comparison at **known zero translation**, the two-angle inverses used identical noisy sensor images at four gaze poses. Fitting the individual P1 and P2 spots gave 0.0750 arcmin gaze RMS and 48/48 frames within 1 arcmin. Fitting their four paired differences gave 0.6893 arcmin RMS and 41/48 within 1 arcmin. With independent 70 nm noise on the two underlying coordinates, the standard deviation of one difference coordinate is 99.0 nm. 

### Record-level RMS at 75 nm with unknown translation

Start each simulated frame with the clean CODE V X/Y measurement for each visible spot. Add independent zero-mean Gaussian noise of 0.075 µm standard deviation to every measured coordinate. From the noisy P1 and P2 spots, estimate ADE, BDE, XDE, and YDE together. For each recovered frame, $e_i$ is the great-circle angle between estimated and commanded gaze, and $t_i$ is the Euclidean distance between estimated and commanded lateral translation. The pooled errors are $\sqrt{\sum_i e_i^2/N}$ and $\sqrt{\sum_i t_i^2/N}$ over the $N$ frames with a pose estimate. Each commanded pose contributes 12 independent noise realizations.

| Pose set | Recovered frames / requested | Pooled gaze RMS | Pooled translation RMS |
| --- | ---: | ---: | ---: |
| 32 spread poses | 384/384 | 0.6062 arcmin | 1.1743 µm |
| 8 poses near the aperture limits | 48/96 | 1.3407 arcmin | 2.5878 µm |
| Both sets | 432/480 | 0.7255 arcmin | 1.4035 µm |

Four aperture-edge poses each had one visible P2 spot, so their 48 frames did not yield a pose estimate. For comparison, the same 32 spread poses at 70 nm gave 0.5658 arcmin gaze RMS and 1.0960 µm translation RMS. The separate sensitivity-map prediction at straight ahead and 75 nm is 0.7350 arcmin and 1.4717 µm.
