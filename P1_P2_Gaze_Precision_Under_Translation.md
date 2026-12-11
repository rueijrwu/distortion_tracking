# How P1 and P2 separate gaze rotation from eye translation

A lateral shift can imitate much of the sensor motion from a small eye rotation. P1 and P2 disagree about how much shift would be needed. Measuring both reflections lets the tracker use that disagreement to estimate gaze while fitting translation in the same frame.

With **75 nm independent noise standard deviation per sensor coordinate**, the model predicted **0.593 arcmin** two-dimensional gaze RMS across 32 translated eye poses. Blind fits to independent CODE V spots gave **0.606 arcmin** over 384 noisy simulated frames. The corresponding translation errors were **1.158 µm predicted** and **1.174 µm observed**.

## Why the two reflections move differently

P1 reflects at the front of the cornea. P2 refracts through that surface, reflects at the posterior surface, and refracts again as it exits. Translation moves both surfaces rigidly relative to the fixed LEDs and cameras. Rotation also turns the surface normals and moves each surface about the eye’s rotation axis. The two paths sample different reflecting points. [Purkinje surface anatomy](https://doi.org/10.1167/jov.23.5.4)

Consider a spherical front mirror. At neutral gaze its center of curvature is 7.77 mm behind the corneal apex and the rotation center is 13.8 mm behind it. Turning through one arcminute moves the mirror center sideways by **(13.8 − 7.77) × π/10800 mm = 1.754 µm**. A lateral translation can reproduce that first-order motion. The back surface has a different curvature center, 0.55 + 6.40 = 6.95 mm behind the apex, and P2 also passes through the front surface twice.

With two cameras and two source fields per camera, there are four P1 and four P2 spots. Their 16 sensor coordinates constrain vertical and horizontal rotation (ADE and BDE) and rigid eye translation relative to the glasses (XDE and YDE). The calibrated eye geometry stays fixed.

### One arcminute of horizontal rotation

At neutral gaze, take two spots from the same camera and source field. Read their sensor X coordinates while varying BDE or XDE alone.

| Spot | Sensor shift for +1 arcmin BDE (µm) | Sensor shift for +1 µm XDE (µm) | XDE that imitates +1 arcmin BDE (µm) |
|---|---:|---:|---:|
| P1, view 1, field 1 | −0.4522 | −0.2581 | +1.752 |
| P2, view 1, field 1 | −0.6354 | −0.2908 | +2.185 |

An X translation chosen to reproduce P1 falls short at P2. The P2-to-P1 translation gain ratio is **1.127**, while the gaze gain ratio is **1.405**. If the ratios were equal, the pair would supply only one independent equation for horizontal gaze and shift. The full test below allows a combination of X and Y translation.

## The gaze signal that translation cannot reproduce

Collect the visible sensor coordinates in a vector $s$, in micrometres. At a given pose, $G$ contains the two derivatives with respect to rotation in arcminutes, and $T$ contains the two derivatives with respect to translation in micrometres. A small change in the raw spots is

$$
\Delta s = G\,\Delta g + T\,\Delta t + \varepsilon .
$$

For a gaze step $\Delta g$, the eye shift that best imitates it is $\Delta t_{\star} = T^+ G\,\Delta g$, where $T^+$ is the least-squares pseudoinverse. That shift moves the sensor spots by $T\,\Delta t_{\star}$. Subtract this displacement from $G\,\Delta g$. The two columns of $R$ give the sensor motion that remains for each gaze direction. [Least-squares projection](https://doi.org/10.1137/0710036)

$$
R = (I-TT^+)G, \qquad C_g \approx \sigma^2 (R^{\mathsf{T}}R)^{-1}.
$$

If $R$ has two independent columns, both gaze directions are locally observable. Its singular values set the sensitivity to centroid noise $\varepsilon$. For independent errors with common standard deviation $\sigma$, $C_g$ is the local gaze covariance with translation free. The tracker fits the full nonlinear model to the raw spots.

### Residual at all eight spots

For **+1 arcmin BDE** at neutral gaze, the best translation-only alternative is **+1.993 µm XDE** and approximately zero YDE. The residual at each sensor coordinate is the displacement from rotation minus the displacement from that best translation. A finite one-arcminute optical calculation agrees with the local calculation to within 0.2 nm per coordinate.

| Spot | Field | Sensor X residual (nm) | Sensor Y residual (nm) |
|---|---|---:|---:|
| P11 | F1 | +62.27 | −4.09 |
| P11 | F2 | +62.27 | +4.09 |
| P12 | F1 | +62.27 | +4.09 |
| P12 | F2 | +62.27 | −4.09 |
| P21 | F1 | −55.72 | −4.28 |
| P21 | F2 | −55.72 | +4.28 |
| P22 | F1 | −55.72 | +4.28 |
| P22 | F2 | −55.72 | −4.28 |

The largest residual is **62 nm**, and its sign on sensor X reverses between P1 and P2. Across all 16 coordinates the residual vector is **168 nm** long for horizontal gaze and **129 nm** for vertical gaze. Along each unit residual direction, the independent coordinate noise has standard deviation **75 nm**. The signal-to-noise ratios for a one-arcminute step are therefore **2.23** and **1.72**.

At neutral gaze the two angular directions are effectively orthogonal after removing translation. The corresponding one-axis uncertainties are **0.448 arcmin BDE** and **0.583 arcmin ADE**. Combining their variances gives **0.735 arcmin** two-dimensional gaze RMS.

## Which measurements distinguish the motions

Repeat the local calculation at the same neutral pose with different observations. In each free-translation case, fit the best XDE and YDE for that set of observations. The last two columns give the surviving one-arcminute signal divided by its noise standard deviation along the weakest and strongest angular directions.

| Observed coordinates | Translation | Weakest direction | Strongest direction |
|---|---|---:|---:|
| All P1 and P2 spots | Known exactly | 15.49 | 20.82 |
| All P1 and P2 spots | Estimated | 1.72 | 2.23 |
| P1 spots only | Estimated | 0.00036 | 0.00115 |
| P2 spots only | Estimated | 0.00149 | 0.187 |
| Paired P1 − P2 only | Estimated | 0.00798 | 0.186 |

These dimensionless ratios are the singular values of $R$ divided by the coordinate noise standard deviation. With known translation, use $G$ directly. Each matched P1 − P2 coordinate has noise standard deviation $\sqrt{2}\times75 \approx 106$ nm because it combines two independent noisy centroids.

With translation known exactly, the all-spot two-dimensional gaze RMS is **0.0805 arcmin**. Allowing translation to vary raises it to **0.735 arcmin** at the same pose. P1 alone has almost the same rotation and translation pattern near straight ahead. Keeping all four P1 spots still leaves that ambiguity. P2 supplies a complementary pattern.

### Why subtracting the raw spots loses information

For the view 1, field 1 pair above, a 1 µm X shift changes P2 − P1 by −0.0327 µm. A locally translation-cancelling combination is $\Delta P2 - 1.127\,\Delta P1$. It keeps a −0.126 µm signal per arcminute of BDE with 0.113 µm noise standard deviation. This calculation explains one pair and one gaze direction. The full estimator uses both coordinates and all visible pairs, and reevaluates the gains at each pose.

### A translated eye fitted with and without translation

One held-out CODE V eye had ADE +5.972°, BDE −15.578°, XDE +0.427 mm and YDE −0.783 mm. With translation incorrectly fixed to zero, a gaze fit from 25 starting points returned **ADE +12.575° and BDE −11.797°**. Its angular error was **446.7 arcmin** and its sensor residual was **15.96 µm RMS**. All eight predicted spots were visible.

With the same noiseless observations and all four variables free, the blind joint fit recovered gaze within **0.000002 arcmin** and both shift components within **0.000004 µm**. The known-translation control in the table assumes the true translation is supplied.

## Predicted and observed errors on independent rays

Calibration used 25 known fixation angles at zero translation. We then held the calibrated geometry fixed and used 40 new CODE V poses within ±25° rotation and ±1 mm on each translation axis. Thirty-two poses sampled the operating range and eight targeted the aperture edges. Actual lateral displacement magnitudes across the 32 spread poses ranged from **0.238 to 1.189 mm**.

At each pose, twelve simulated frames received fresh independent Gaussian noise with standard deviation 0.075 µm per sensor X or Y coordinate. The fitter used only visible spots. It estimated ADE, BDE, XDE and YDE without the commanded pose or a previous frame. Gaze error is the great-circle angle between true and fitted directions. Translation error is the Euclidean distance in X and Y.

| CODE V pose set | Frames solved / attempted | Predicted gaze RMS (arcmin) | Observed gaze RMS (arcmin) | Predicted translation RMS (µm) | Observed translation RMS (µm) |
|---|---:|---:|---:|---:|---:|
| 32 spread poses | 384 / 384 | 0.593 | 0.606 | 1.158 | 1.174 |
| 8 aperture-edge poses | 48 / 96 | 1.352 | 1.341 | 2.614 | 2.588 |

Observed RMS pools squared frame errors over successful fits. Predicted RMS pools variances over the same poses and weights. Four edge poses had only one visible spot each, so their 48 frames could not constrain four pose parameters.

The 32-pose prediction is within **2.2%** of the observed gaze RMS and **1.4%** of the observed shift RMS. **349 of 384 frames** had less than one arcminute of gaze error. A second noise realization on the same CODE V coordinates yielded **0.594 arcmin** and **1.149 µm**.

<details>
<summary>Predicted and observed RMS at each of the 32 spread poses</summary>

Each row represents 12 noisy frames. True shift is the magnitude of the commanded X/Y translation. Gaze, shift, and spot visibility all vary among these poses.

| Pose | True shift (mm) | Predicted gaze (arcmin RMS) | Observed gaze (arcmin RMS) | Predicted shift (µm RMS) | Observed shift (µm RMS) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.8921 | 0.6003 | 0.3587 | 1.1806 | 0.6866 |
| 2 | 1.0169 | 0.5134 | 0.4910 | 0.9983 | 0.9841 |
| 3 | 0.6203 | 0.5435 | 0.4544 | 1.0849 | 0.9529 |
| 4 | 0.6788 | 0.5637 | 0.6331 | 1.0989 | 1.2302 |
| 5 | 1.0613 | 0.4952 | 0.3014 | 0.9735 | 0.6554 |
| 6 | 0.4926 | 0.6457 | 0.7633 | 1.2487 | 1.4113 |
| 7 | 0.4587 | 0.6282 | 0.7084 | 1.1895 | 1.3630 |
| 8 | 1.0761 | 0.4952 | 0.4808 | 0.9923 | 0.8980 |
| 9 | 0.4613 | 0.5714 | 0.6195 | 1.1291 | 1.2537 |
| 10 | 1.1456 | 0.6091 | 0.4658 | 1.1644 | 0.9235 |
| 11 | 0.9742 | 0.6373 | 0.5892 | 1.2304 | 1.0788 |
| 12 | 0.2860 | 0.5404 | 0.5622 | 1.0411 | 1.0925 |
| 13 | 0.8113 | 0.6351 | 0.6842 | 1.2037 | 1.3212 |
| 14 | 0.9511 | 0.5019 | 0.5058 | 1.0027 | 1.0451 |
| 15 | 0.6252 | 0.5019 | 0.4634 | 0.9841 | 0.9352 |
| 16 | 0.8157 | 0.6511 | 0.5659 | 1.2551 | 1.1283 |
| 17 | 0.7929 | 0.6805 | 0.6811 | 1.3618 | 1.3435 |
| 18 | 0.6981 | 0.7049 | 0.6189 | 1.3521 | 1.2339 |
| 19 | 0.9903 | 0.6374 | 0.5839 | 1.2170 | 1.0525 |
| 20 | 0.7981 | 0.4872 | 0.4292 | 0.9700 | 0.8551 |
| 21 | 0.2379 | 0.5721 | 0.6248 | 1.0938 | 1.2166 |
| 22 | 1.0168 | 0.6074 | 0.6956 | 1.2013 | 1.3487 |
| 23 | 1.1886 | 0.5367 | 0.3763 | 1.0537 | 0.7081 |
| 24 | 0.4181 | 0.6086 | 0.5822 | 1.1880 | 1.0820 |
| 25 | 1.0893 | 0.6364 | 0.8686 | 1.2163 | 1.6076 |
| 26 | 0.4667 | 0.4832 | 0.4600 | 0.9625 | 0.9332 |
| 27 | 0.4125 | 0.7342 | 0.9472 | 1.4700 | 1.7782 |
| 28 | 1.1392 | 0.7944 | 1.0712 | 1.5421 | 2.1077 |
| 29 | 0.7273 | 0.5055 | 0.4691 | 1.0065 | 0.9574 |
| 30 | 0.5897 | 0.5793 | 0.5423 | 1.1469 | 1.0117 |
| 31 | 1.0063 | 0.5306 | 0.4602 | 1.0322 | 0.8971 |
| 32 | 0.9554 | 0.5929 | 0.6240 | 1.1822 | 1.2115 |

</details>

## Where the precision estimate applies

### Visibility and gaze change the useful signal

At ADE +12.5°, BDE −12.5°, all eight spots are visible. Predicted gaze RMS is **0.550 arcmin** at zero translation and **0.543 arcmin** after moving the same eye +0.5 mm in X and −0.5 mm in Y. At an aperture-edge pose (ADE −18.12°, BDE −24.63°, XDE −0.93 mm, YDE +0.94 mm), only three spots remain visible. Predicted gaze RMS rises to **1.352 arcmin**. Precision depends on the derivatives of the spots that are actually measured.

### Evidence for the asymmetric cornea

The biconic eye has independent X and Y radii and conic constants on each surface, with rotation-center depths of 12.5 mm for ADE and 15.3 mm for BDE. An independent zero-translation CODE V check covered five gazes. Maximum coordinate discrepancies were **0.000108 nm for P1** and **0.000737 nm for P2**. These are numerical forward-model residuals.

We also generated biconic spots at the same 32 translated poses and fit the model to its own noisy predictions. All **384 of 384** frames were recovered. Predicted and observed gaze RMS were **0.634 and 0.630 arcmin**. Translation RMS was **1.169 and 1.121 µm**. This translated biconic test is an internal simulation. The independent translated CODE V rays in the preceding table concern the axisymmetric eye.

### Interpreting the noise budget

The results describe single-frame precision for a rigid eye with known biometry, two lateral shifts, correctly paired spots and independent 75 nm errors. Human accuracy also depends on calibration bias and real centroid errors. For a noisier P2 or correlated spots, let $\Sigma$ be the measured noise covariance. Left-multiply the sensor residual vector, $G$, and $T$ by $\Sigma^{-1/2}$ before projecting out translation. The same calculation then predicts the gaze penalty for that camera and subject.

## How to reproduce the numbers

For the nominal eye, the anterior and posterior radii are 7.77 and 6.40 mm, the conic constants are −0.150 and −0.275, the thickness is 0.55 mm, the index is 1.36873, and the common rotation-center depth is 13.8 mm. An exact replay uses the locally saved calibrated geometry and CODE V rays. The project workflow documents how to generate both. Given a calibrated tracker, its `linearize` method returns sensor µm per arcmin or per µm, in ADE, BDE, XDE, YDE order. [Optical model](native/src/optics.cpp) · [Pose estimator](native/src/tracker.cpp) · [Calibration and validation workflow](MODEL_P1_P2.md)

~~~python
import numpy as np

xy, visible, J = tracker.linearize([0, 0, 0, 0])
G, T = np.split(J[visible].reshape(-1, 4), 2, axis=1)
R = G - T @ np.linalg.lstsq(T, G, rcond=None)[0]
C_g = 0.075**2 * np.linalg.inv(R.T @ R)
~~~

For pooling, use $\cos^2(\mathrm{BDE})\,C_{aa} + C_{bb}$ for gaze and $C_{xx} + C_{yy}$ for shift from the joint covariance, then average and take the square root. The 32 spread poses use Sobol seed 20261208. The pooled results above use the continued 40-pose CODE V fixture and NumPy’s per-pose noise seed, `SeedSequence([20261208, pose_id])`. [Validation and scoring](Script/p1_p2_finite_offgrid_check.py)
