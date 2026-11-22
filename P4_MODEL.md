# P4 model: default FL gaze and accommodation

## 1. Accepted default and scope

**FL is the accepted default as of 2026-11-16.** The user accepts approximately 1 arcmin gaze error and selects linear accommodation-dependent laws. Algorithm F, with quadratic coefficient trends, is retained as a fallback or future option. This closes the present model-selection goal under [CURRENT_PLAN.md, Section 17](CURRENT_PLAN.md#17-accept-fl-as-default-consolidate-p4-documentation-close-the-goal).

FL estimates gaze and accommodation from eight measured ring points. The sensor mean supplies gaze conditional on accommodation; ring spacing supplies accommodation conditional on gaze. Alternating these two conditional estimates resolves their coupled dependence empirically. The accepted default is a calibrated estimator, not an identified physical eye model or a reconstruction of all ring coordinates.

The recorded comparison is noise-free development evidence. Its original strict maximum-gaze test failed for FL: 1.0176 arcmin is above the required $<1.0$ arcmin. The unchanged experiment therefore reports `CLOSE: F`. The later user decision accepts the approximately 1 arcmin FL result and selects FL as default; it does not change that gate or verdict. Numerical procedures, constants, counts and detailed results are consolidated in [P4_IMPLEMENTATION.md](P4_IMPLEMENTATION.md).

## 2. Measurements, coordinates and notation

Select the four edge midpoints and four corners of the original $3\times3$ pattern by label from the $5\times5$ traces. The dimensionless labels and signed reference directions are

$$
\mathcal L=\{(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)\},
\qquad \mathbf d_i=-\boldsymbol\ell_i.
$$

The sign reversal fixes the traced pattern's orientation. Let $r_i^2=\lVert\mathbf d_i\rVert_2^2$: edges have $r_i^2=1$ and corners have $r_i^2=2$. Each sensor position $\mathbf X_i$, its arithmetic mean $\overline{\mathbf X}$, the fixed A00 zero-gaze mean origin $\mathbf o_0$ and the mean displacement $\mathbf m$ are in mm:

$$
\overline{\mathbf X}=\frac18\sum_{i=1}^8\mathbf X_i,
\qquad \mathbf o_0=\overline{\mathbf X}(A=0,\mathbf w=\mathbf0),
\qquad \mathbf m=\overline{\mathbf X}-\mathbf o_0.
$$

The origin stays fixed for every accommodation. The measured mean is not the traced centre E1; neither E1 nor a centre-minus-mean correction is a runtime input. Shared positive A00 axis scales $s_x,s_y$ in mm give dimensionless polynomial coordinates

$$
x=m_x/s_x,\qquad y=m_y/s_y.
$$

Accommodation $A$ and its estimate $\widehat A$ are in dioptres (D). Gaze targets and outputs are $\mathbf w=(\mathrm{BDE},-\mathrm{ADE})^T$ in degrees. Convert to radians before evaluating trigonometric functions. The dimensionless size coordinates are

$$
\boldsymbol\theta=\frac{\pi}{180}\mathbf w,
\qquad \tau_x=\frac{\tan\theta_x}{\cos\theta_y},
\qquad \tau_y=\tan\theta_y.
$$

Thus $\boldsymbol\tau=(\tan(\mathrm{BDE})/\cos(\mathrm{ADE}),-\tan(\mathrm{ADE}))^T$ when the named angles are in radians. Signs and the secant factor are part of the model convention.

| Symbol | Meaning | Units |
|---|---|---|
| $\mathbf X_i,\overline{\mathbf X},\mathbf o_0,\mathbf m$ | Sensor points, mean, fixed mean origin, displacement | mm |
| $s_x,s_y$; $x,y$ | Shared axis scales; normalized mean coordinates | mm; dimensionless |
| $A,\widehat A$; $\mathbf w$ | Accommodation; two-axis gaze | D; deg |
| $\mathbf c_{\rm cam},\mathbf z_i,\mathbf S_i$ | Camera centre, pre-camera point, mean-free point | mm |
| $H_A,q_A$ | Zero-gaze radial scale and relative curvature | mm, dimensionless |
| $\mu,\beta,\boldsymbol\tau,\boldsymbol\gamma(A)$ | Size, relative corner-shape change, tangents, size-response coefficients | dimensionless |

## 3. Default FL gaze polynomial

Spatial cubic order and accommodation-law degree are separate choices. At every fixed $A$, FL evaluates the same order-3, two-output polynomial with ten monomials per output, or twenty coefficient positions in total:

$$
\boldsymbol\phi(x,y)=(1,x,y,x^2,xy,y^2,x^3,x^2y,xy^2,y^3)^T,
\qquad \widehat{\mathbf w}=P_A(\mathbf m)=C(A)\boldsymbol\phi(x,y).
$$

The full two-axis expression is

$$
\begin{aligned}
\widehat w_x={}&c^x_{00}+c^x_{10}x+c^x_{01}y+c^x_{20}x^2+c^x_{11}xy+c^x_{02}y^2
+c^x_{30}x^3+c^x_{21}x^2y+c^x_{12}xy^2+c^x_{03}y^3,\\
\widehat w_y={}&c^y_{00}+c^y_{10}x+c^y_{01}y+c^y_{20}x^2+c^y_{11}xy+c^y_{02}y^2
+c^y_{30}x^3+c^y_{21}x^2y+c^y_{12}xy^2+c^y_{03}y^3.
\end{aligned}
$$

Every $c^\alpha_{ij}=c^\alpha_{ij}(A)$ multiplies $x^iy^j$ in output axis $\alpha$. Because $x,y$ are dimensionless, the evaluated coefficients are in degrees. Each term has the following role; the role does not assert a uniquely identified optical mechanism.

| Monomial | Contribution to each output |
|---|---|
| $1$ | Constant offset |
| $x$ | Linear sensitivity to horizontal mean displacement |
| $y$ | Linear sensitivity to vertical mean displacement |
| $x^2$ | Horizontal-coordinate quadratic curvature |
| $xy$ | Mixed quadratic coupling |
| $y^2$ | Vertical-coordinate quadratic curvature |
| $x^3$ | Horizontal-coordinate cubic curvature |
| $x^2y$ | Vertical displacement modulated by horizontal displacement squared |
| $xy^2$ | Horizontal displacement modulated by vertical displacement squared |
| $y^3$ | Vertical-coordinate cubic curvature |

FL enforces independent-axis reflection symmetry. Only six positions are allowed:

$$
\widehat w_x=c^x_{10}(A)x+c^x_{30}(A)x^3+c^x_{12}(A)xy^2,
\qquad
\widehat w_y=c^y_{01}(A)y+c^y_{21}(A)x^2y+c^y_{03}(A)y^3.
$$

The first output is odd in $x$ and even in $y$; the second is even in $x$ and odd in $y$. The fourteen forbidden positions are exactly zero: both constants; $y$ in output $x$ and $x$ in output $y$; all six quadratic positions; $x^2y,y^3$ in output $x$ and $x^3,xy^2$ in output $y$. No equality between swapped x/y coefficients is imposed. Antipodal oddness alone would leave twelve positions; the separate reflections yield six. These reflections are a property of the aligned, centred design traces and of the reflection-symmetric training grid (Section 8.5). Decentration or tilt can break these reflections, so the fourteen positions would need to be re-tested for real hardware.

Each of the six allowed coefficients has a linear accommodation law:

$$
c(A)=c_0+c_1A.
$$

Intercepts are in deg and slopes in deg/D. With tensor axis order `(A power, monomial, gaze axis)`, runtime stores a $2\times10\times2$ view; forbidden intercepts and slopes remain exactly zero. Six lines require twelve independently fitted values. **Twenty polynomial positions at each $A$, twelve stored gaze-law values, and twenty-four total FL law values are different counts.** The fallback F retains all twenty positions, each with a quadratic trend, giving sixty gaze-law values.

Historical raw-mm coefficients require basis conversion: $c^{\rm raw}_{ij,\alpha}(A)=c^\alpha_{ij}(A)/(s_x^is_y^j)$, with units $\mathrm{deg}/\mathrm{mm}^{i+j}$. They cannot be inserted directly into the normalized basis.

## 4. Camera, lens reference and ring size

The two measurement branches use different frames. Gaze uses the sensor mean directly. Size removes the fixed camera distortion from each point before removing translation. The camera centre $\mathbf c_{\rm cam}$ is distinct from $\mathbf o_0$; shifting an origin and changing magnification are different operations.

For pre-camera point $\mathbf z$ in mm, the camera map is

$$
\mathbf X=\mathbf c_{\rm cam}+\operatorname{Cam}(\mathbf z),
\qquad \operatorname{Cam}(\mathbf z)=\mathbf z(1+\kappa_1\lVert\mathbf z\rVert^2+\kappa_2\lVert\mathbf z\rVert^4),
$$

$$
\kappa_1=K_1/F_{\rm cam}^2,\qquad \kappa_2=K_2/F_{\rm cam}^4.
$$

Here $F_{\rm cam}$ is in mm, $K_1,K_2$ are dimensionless, and $\kappa_1,\kappa_2$ have units $\mathrm{mm}^{-2},\mathrm{mm}^{-4}$. The quartic-radius term means whole-field behaviour cannot be classified from $K_1$ alone.

At zero gaze, the two-radius empirical lens reference is

$$
\mathbf z_i^{\,0}(A)=H_A\mathbf d_i(1+q_A\lVert\mathbf d_i\rVert^2).
$$

$H_A$ describes radial scale or magnification and $q_A$ describes the relative edge/corner spacing. Negative $q_A$ gives barrel-like compression relative to the linear reference on a valid monotone branch; positive $q_A$ gives pincushion-like expansion. Two radii do not identify the full physical lens law away from the samples. The runtime reference is the fixed A00 pair $H_0,q_0$.

Earlier angular-response interpretations used, with $\rho^2=\lVert\boldsymbol\tau\rVert^2$,

$$
\mathbf m\approx G_A\boldsymbol\tau(1+\epsilon_A\rho^2+\epsilon_{5,A}\rho^4),
\qquad
\mathbf k\approx\kappa\boldsymbol\tau,\quad
\boldsymbol\delta\approx\delta_0\boldsymbol\tau,\quad
L\approx I+m_1\rho^2I+m_2\boldsymbol\tau\boldsymbol\tau^T.
$$

$G_A$ is a mean-motion gain in mm, the epsilon terms describe empirical angular curvature, $\mathbf k$ is a candidate dimensionless keystone vector, $\boldsymbol\delta$ a barrel-input offset in pattern units, and $L$ a dimensionless stretch map. These historical forms describe possible mechanisms, not FL runtime equations or accepted fitted physical laws. Mean shift, radial curvature, keystone-like perspective deformation and stretch can mix under camera composition; offset, prism and keystone can mimic one another at low order. Fitted inverse-polynomial coefficients are least-squares coefficients, not Taylor identities for those mechanisms. FL neither estimates an identifiable physical keystone law nor runs the separate lens-form LF mean inverse.

For size, compute

$$
\mathbf z_i=\operatorname{Cam}^{-1}(\mathbf X_i-\mathbf c_{\rm cam}),
\qquad \overline{\mathbf z}=\frac18\sum_i\mathbf z_i,
\qquad \mathbf S_i=\mathbf z_i-\overline{\mathbf z}.
$$

Pointwise camera inversion comes **before** mean removal. Nonlinear camera inversion and averaging do not commute. Normalize the two radii by their own positive A00 baselines:

$$
B_i=H_0(1+q_0r_i^2),\qquad \mathbf Y_i=\mathbf S_i/B_i.
$$

$B_i$ is in mm and $\mathbf Y_i$ is dimensionless. Project onto an overall radial pattern and an extra corner pattern:

$$
(\widehat u,\widehat v)=\arg\min_{u,v}\sum_{i=1}^8
\lVert\mathbf Y_i-u\mathbf d_i-v\mathbf d_i(r_i^2-1)\rVert_2^2,
\qquad \mu_{\rm raw}=\widehat u,\quad \beta_{\rm raw}=\widehat v/\widehat u.
$$

$\beta_{\rm raw}$ is defined only when $\widehat u\ne0$. The reconstructed radial part is

$$
\widehat{\mathbf S}_i=B_i\mu_{\rm raw}\mathbf d_i[1+\beta_{\rm raw}(r_i^2-1)].
$$

Thus the edge factor is $\mu_{\rm raw}$ and the corner factor is $\mu_{\rm raw}(1+\beta_{\rm raw})$, relative to their respective A00 baselines. Only $\mu_{\rm raw}$ drives accommodation inference. The relative shape and projection residual are descriptive; this statistic is not an RMS radius.

Zero-gaze anchor rings supply measured ratios

$$
\mu_j=\frac{H_{A_j}(1+q_{A_j})}{H_0(1+q_0)},
\qquad
\beta_j=\frac{H_{A_j}(1+2q_{A_j})}{H_0(1+2q_0)\mu_j}-1.
$$

The measured A00 ordinate is $\mu_0=1$. It measures the product $H_A(1+q_A)$ relative to A00, not $H_A$ alone. The fitted FL size-line intercept is estimated from all five anchors and need not equal one exactly.

## 5. Default FL size surface

Gaze changes the measured ring size as well as its mean. The five-term even, dimensionless basis is

$$
\mathbf E(\boldsymbol\tau)=(\tau_x^2,\tau_y^2,\tau_x^4,\tau_x^2\tau_y^2,\tau_y^4).
$$

The squared terms express second-order size response, the pure fourth powers express fourth-order axis response, and the mixed fourth-order term couples both axes. There is no intercept, so $\mathbf E(\mathbf0)=0$. The code name `E4` denotes this fourth-order size basis, not the historical four-corner estimator with the same name.

FL fits a line for each of the five size-response components and one line for zero-gaze size:

$$
\boldsymbol\gamma(A)=\boldsymbol\gamma_0+A\boldsymbol\gamma_1,
\qquad \mu_{\rm cal}(A)=u_0+u_1A,
$$

$$
M(A,\boldsymbol\tau)=(u_0+u_1A)
\left[1+\mathbf E(\boldsymbol\tau)\mathbin{\cdot}(\boldsymbol\gamma_0+A\boldsymbol\gamma_1)\right].
$$

$\boldsymbol\gamma_0,u_0$ are dimensionless and $\boldsymbol\gamma_1,u_1$ have units $\mathrm D^{-1}$. The five gamma lines contain ten fitted values; the mu line contains two. The complete size surface generally contains

$$
u_1[\mathbf E(\boldsymbol\tau)\mathbin{\cdot}\boldsymbol\gamma_1]A^2.
$$

This induced product term must be kept even though every separately fitted law is linear in $A$: the gamma targets are calibrated as ratios to the fitted size line, so runtime must evaluate the same product. This is a consistency requirement; no ablation without the term has been recorded. It is neither an independently fitted quadratic trend nor an additional stored coefficient. Do not flatten $M$ into a straight line in $A$.

The empirical observation relation is $\mu_{\rm raw}=M(A,\boldsymbol\tau)+\varepsilon_\mu$, with dimensionless mismatch $\varepsilon_\mu$ even for noise-free traces. Its dominant part is the chord error of the linear gamma laws, described in Section 8.3. The size-response coefficients are not uniquely identified barrel/keystone constants and are distinct from $q_A$ and the camera coefficients. A gaze correction frozen at A00 followed by pure size correction is the rejected separable baseline; the response must vary with candidate accommodation inside the inversion.

## 6. Two-stage inference and iteration

At a current accommodation guess $a$, estimate gaze and its tangents:

$$
\mathbf w_a=P_a(\mathbf m),\qquad \boldsymbol\tau_a=\boldsymbol\tau(\mathbf w_a).
$$

Then hold that gaze fixed and solve the sampled fixed-gaze equation

$$
M(A,\boldsymbol\tau_a)=\mu_{\rm raw}.
$$

Candidate $A$ varies **both** $u_0+u_1A$ and $\boldsymbol\gamma_0+A\boldsymbol\gamma_1$. The observed mean and size remain fixed. Let $T_{\rm clip}(a)$ denote this complete conditional gaze, table construction and endpoint-clipped inverse update. Iterate

$$
A^{(0)}=0\ \mathrm D,\qquad A^{(k)}=T_{\rm clip}(A^{(k-1)}),
\qquad |A^{(k)}-A^{(k-1)}|\le10^{-6}\ \mathrm D.
$$

At most twenty passes are allowed. Each table has 401 nodes from 0 to 4 D at 0.01 D spacing and must be finite and strictly monotone. In-range inversion interpolates between sampled nodes; finite out-of-range sizes select the nearest endpoint, with ties selecting 0 D. Invalid tables and states that fail to stop are failures. Final gaze is recomputed at the returned accommodation:

$$
\widehat A=A^{(k)},\qquad \widehat{\mathbf w}=P_{\widehat A}(\mathbf m).
$$

This is alternating conditional inference, not simultaneous nonlinear least squares. Stopping controls an accommodation update; a clipped endpoint may be stable while retaining size mismatch. Fixed-gaze table monotonicity does not prove contraction, uniqueness or convergence of the coupled map. The start value 0 D is also the lower clipping endpoint. A state whose first table places the observed size beyond the 0 D end stops immediately at 0 D; when the true accommodation is 0 D this reproduces the truth without solving the size equation. See [implementation Section 5](P4_IMPLEMENTATION.md#5-table-inversion-and-runtime-iteration) for failure and diagnostic rules.

## 7. Calibration and fallback

Only the five anchors $A_j=j\ \mathrm D$, $j=0,\ldots,4$, calibrate the runtime laws. Full cubics are first fitted on training gazes at each anchor. FL records the largest forbidden coefficient at each anchor, sets the fourteen forbidden positions to exact zero, then fits the six allowed coefficient lines on the gated design $[1,A]$.

The five measured zero-gaze size ordinates fit $u_0,u_1$. Runtime uses ordinates generated by that fitted line. Anchor gamma vectors are then refitted using true-gaze tangents and targets $\mu_{\rm raw}/\mu_{\rm FL}(A_j)-1$, followed by five gated $[1,A]$ gamma trends. Gamma is not obtained by deleting a quadratic row from F: the fitted size-line denominator changes its anchor targets. The small size-line residual at an anchor changes the gamma targets away from zero gaze and can partly enter their least-squares fit; because $\mathbf E(\mathbf0)=0$, the zero-gaze residual remains. True gaze is used for calibration targets and scoring, not as a runtime input.

Shared preparation also fits own-accommodation cubics and performs checks on non-anchor shards, but no non-anchor fitted quantity calibrates either FL or F. All numerical/data gates remain unchanged. The FL laws require $12+10+2=24$ independently fitted values; fixed scales, mean origin and radial reference raise the count to 30, and the fixed camera raises it to 35. These are stored law/calibration counts, not the number of monomials at fixed accommodation.

Fallback F retains twenty gaze coefficients with quadratic accommodation trends (60 values), five quadratic gamma trends (15 values), and piecewise-linear interpolation through five measured size ordinates (5 values): 80 law values, or 86/91 with the same reference/camera additions. F's size ordinates are not a fitted quadratic law. Each FL gaze law equals the corresponding F law with $A^2$ replaced by its anchor chord $4A-2$, so the F-minus-FL coefficient difference is the known term $c_2[(A-2)^2-2]$ of Section 8.3. Its greater development accuracy remains available without changing FL's accepted default status.

## 8. Why a linear-in-A model matches

This section interprets the accepted estimator; it does not turn FL into an identified eye model. Each claim is labelled **[Derived]** (follows from stated premises or from the stored laws), **[Hypothesis]** (plausible, not verified here) or **[Empirical]** (observed in the recorded constants and results). The way the traced eye changes with accommodation is not specified in these documents, so statements about its internal mechanism are hypotheses.

### 8.1 Dioptres are the additive variable

**[Derived]** Paraxial vergence $L=n/l$ adds across a refracting element, $L'=L+F$, and a thin element of power $F$ has the ray-transfer matrix

$$
T(F)=\begin{pmatrix}1&0\\-F&1\end{pmatrix},
$$

which is affine in $F$. If one thin element has power $F_0+kA$ and all spacings are fixed, the system matrix is exactly affine in accommodation:

$$
S(A)=S_2\,T(F_0+kA)\,S_1=S^{(0)}+A\,S^{(1)}.
$$

**[Derived form; Hypothesis that it applies]** A two-surface lens has $F=F_1+F_2-(t/n)F_1F_2$. If both surface powers are affine in $A$, the product contributes a genuine $A^2$ term, and any accommodation-dependent thickness or position adds more.

**[Derived under the affine-system premise above]** Magnifications and displacement gains that are ratios of system-matrix elements are homographic in $A$. About a mid-range value $A_c$, with $\delta=A-A_c$,

$$
g(A)=g_c\,\frac{1+\beta\delta}{1+\eta\delta}
=g_c\left[1+(\beta-\eta)\delta-\eta(\beta-\eta)\delta^2+O(\delta^3)\right].
$$

The quadratic-to-linear ratio is $-\eta\delta$. A line in $A$ is accurate whenever the fractional change of the denominator over the half-range is small. **[Hypothesis]** That small-denominator-variation condition is a possible explanation for the observed near-linearity over the calibrated range; the measured net fractional slopes alone do not determine $\eta$.

### 8.2 Coefficient families

- **Zero-gaze size $u_0+u_1A$.** **[Empirical]** The five anchor ordinates are affine in $A$ far more closely than a reciprocal law $1/(1+\epsilon A)$ of the same slope would allow. **[Hypothesis]** Within the homographic interpretation, accommodation therefore enters the ring magnification mainly through the numerator ($\eta\approx0$). **[Derived]** The ordinate is the product $H_A(1+q_A)$ relative to A00; if both factors are affine, their cross term is second-order small in their fractional changes. **[Hypothesis]** $q_A$ represents third-order distortion in this sampled radial law, so its first-order change with $A$ may be linear.
- **Gaze gains ($x$ in $\widehat w_x$, $y$ in $\widehat w_y$).** **[Derived]** If the forward mean-motion gain is affine, $G_A=G_0(1-\epsilon_GA)$, the inverse gain is reciprocal,

$$
\frac1{G_A}=\frac1{G_0}\left(1+\epsilon_GA+\epsilon_G^2A^2+\cdots\right),
$$

so a relative quadratic term of order $\epsilon_G^2$ is unavoidable even under that affine forward-gain premise. **[Empirical]** The quadratic gain term fitted by F has that sign and order.
- **Cubic gaze terms.** **[Hypothesis]** They arise from inverting $\mathbf m\approx G_A\boldsymbol\tau(1+\epsilon_A\rho^2)$ and from the tangent-to-angle conversion, and so vary through $G_A^{-3}$ and $\epsilon_A$. **[Empirical]** They vary by large fractions with $A$ but remain near-linear, with larger relative curvature than the gains. They are least-squares coefficients, not Taylor identities.
- **Size response $\boldsymbol\gamma(A)$.** **[Derived under the reflection premise of Section 8.5]** Ring size is even in each tangent, so the response starts at second order in $\boldsymbol\tau$. **[Empirical]** The second-order components are near-linear in $A$; the fourth-order components are the least linear part of FL.

### 8.3 Where the quadratic remainder appears

**[Derived]** For the anchors $A_j\in\{0,1,2,3,4\}$ D, the least-squares line of $A^2$ is $4A-2$, with $A$ numerically in D. If a law is $c_0+c_1A+c_2A^2$ at the anchors, the fitted line stores $c_0-2c_2$ and $c_1+4c_2$. Define its F-minus-FL coefficient difference as

$$
\Delta c(A)=c_F(A)-c_{\rm FL}(A)=c_2\left[(A-2)^2-2\right].
$$

The difference vanishes at $A=2\pm\sqrt2$ D and has equal magnitude $2|c_2|$ at 0, 2 and 4 D. Because FL and F use the same anchor cubics, each allowed FL gaze law is exactly the corresponding F law with $A^2$ replaced by $4A-2$. **[Empirical]** The recorded per-accommodation errors follow the profile $|(A-2)^2-2|$: small near its two zeros and largest near the middle and upper endpoint, with the lower endpoint masked by clipping (Section 8.4).

**[Derived]** The product term $u_1[\mathbf E(\boldsymbol\tau)\mathbin{\cdot}\boldsymbol\gamma_1]A^2$ is the cross term of two fitted lines. It is not a correction for the chord error.

**[Derived local approximation from the stored laws]** For an unclipped solution, neglecting the direct gaze-law mismatch contribution to the size residual and F's remaining gaze residual, a size mismatch $\varepsilon_\mu$ maps to an accommodation error through the total slope along the coupled solution,

$$
\delta A\approx\frac{\varepsilon_\mu}{D_A},
\qquad
D_A=\left.\frac{\partial M}{\partial A}\right|_{\boldsymbol\tau}
+\nabla_{\boldsymbol\tau}M\cdot\frac{\partial\boldsymbol\tau(P_A(\mathbf m))}{\partial A},
$$

$$
\left.\frac{\partial M}{\partial A}\right|_{\boldsymbol\tau}
=u_1\left[1+\mathbf E\mathbin{\cdot}\boldsymbol\gamma(A)\right]
+\mu_{\rm cal}(A)\,\mathbf E\mathbin{\cdot}\boldsymbol\gamma_1,
$$

and to a gaze error

$$
\delta\mathbf w\approx\frac{\partial P_A(\mathbf m)}{\partial A}\,\delta A-\Delta C(A)\boldsymbol\phi(x,y).
$$

Here $\Delta C=C_F-C_{\rm FL}$ uses the same sign convention as $\Delta c$. With the recorded signs ($u_1<0$, $\mathbf E\mathbin{\cdot}\boldsymbol\gamma_1>0$), the two terms of the fixed-gaze slope oppose each other, so accommodation observability from ring size weakens as gaze eccentricity grows. The error concentrates at the field corners for three multiplying reasons: the size-law chord error scales with $\mathbf E(\boldsymbol\tau)$, $|D_A|$ shrinks with field, and $\partial P_A/\partial A$ scales with the mean displacement. **[Empirical interpretation of recorded errors and hand estimates]** The gaze error is dominated by the propagated accommodation error; the direct gaze-law error largely cancels between the linear and cubic terms. The FL error is therefore a smooth systematic bias with correlated gaze and accommodation components, not scatter. The quantitative hand estimates supporting this interpretation are explicitly unverified by new runs in implementation Section 7.

### 8.4 Endpoint behaviour

**[Derived from the stored laws; Empirical endpoint pattern]** At 0 D the chord error makes the observed ring larger than the model can produce at any accommodation in the table for states away from a small central region. Those states clip to 0 D, which is also the start value and the true value. Their zero accommodation error is therefore produced by the clip and is not evidence of size-equation accuracy; the retained size residual is the relevant measure. The remaining unclipped A00 states retain small nonzero accommodation error. At 4 D the same bias moves most estimates inward and clips a group of states. **[Hypothesis]** The A20 clipped region forms a central disc; its shape has not been verified. Slightly above 0 D the estimate is biased low and can read 0 D; the width of this region has not been measured.

### 8.5 Symmetry

**[Derived under the aligned, centred optical premise]** The eight labels are invariant under $x\to-x$ and under $y\to-y$ separately. If the optics are rotationally symmetric about an axis through the camera centre and the mean origin, reflecting one gaze axis reflects the matching sensor axis, $\mathbf m(-w_x,w_y)=(-m_x,m_y)$ and likewise for $y$; the tangent coordinates share this parity. The inverse map inherits it, which leaves exactly the six allowed positions, and ring size is even under both reflections, which leaves only even powers in $\mathbf E$ and no $\tau_x\tau_y$ term. Because the training grid is itself reflection-symmetric, monomials of different parity are orthogonal over the sample and the forbidden least-squares coefficients vanish to rounding under that premise. No $x\leftrightarrow y$ equality follows, because the two gaze rotations are nested and the axis scales differ. **[Hypothesis]** Decentration or tilt in real hardware would break these reflections.

### 8.6 Why alternation works

**[Derived under the local weak-coupling premise]** To first order gaze translates the ring and accommodation rescales it. Gaze changes ring size only at second order in $\boldsymbol\tau$, and accommodation changes the mean-to-gaze gain only weakly, so the Jacobian is nearly block-diagonal and the unclipped local alternation is a block Gauss-Seidel iteration with convergence factor

$$
k=\frac{\left|\nabla_{\boldsymbol\tau}M\cdot\partial\boldsymbol\tau/\partial A\right|}
{\left|\partial M/\partial A\right|_{\boldsymbol\tau}}.
$$

$k$ is zero at zero gaze and grows with eccentricity under these local premises. **[Empirical]** The recorded pass counts agree with this local rate. It is a linearised local statement, not a contraction or uniqueness proof.

## 9. Recorded performance and limits

The completed comparison covers $21\times10{,}201=214{,}221$ noise-free design states over $A=0$ to $4$ D and a $\pm12.5^\circ$ field per axis. Both models have 100% coverage. FL gaze RMS/maximum is 0.1544/1.0176 arcmin; F is 0.0195/0.1904 arcmin. FL accommodation RMS/maximum is approximately 0.019/0.168 D; F is approximately 0.0019/0.033 D. Eight FL states exceed 1 arcmin: exactly four at A09 and four at A10. The identities of all eight states have not been enumerated; the recorded maxima are at field corners. The FL error is not confined to mid-range: it follows the chord profile of Section 8.3, small near 0.6 and 3.4 D and largest near 2 D and at the 4 D endpoint, and it concentrates at the field corners. At 0 D nearly every state is clipped to the endpoint, so the accommodation error of those clipped states is zero by construction and is not accuracy evidence (Section 8.4); removing the A00 shard from the saved pool changes accommodation RMS from 0.0189708 to 0.0194393 D (2.47 percent), a denominator effect that does not show what would happen without clipping. The original strict result is `L0=True`, `L1=True`, `L2=False`, `CLOSE: F`; the user subsequently accepts approximately 1 arcmin and selects FL.

These are development traces, with non-anchor accommodations previously inspected. No measurement-noise, real-eye or blind validation has been performed. Anchor/all-state summaries include training gazes. No accommodation-error acceptance threshold has been set. Fixed camera/reference assumptions and empirical mismatch limit interpretation. Endpoint clipping hides size-equation roots outside 0 to 4 D: FL clips almost all 0 D states and a group of 4 D states, while most 4 D estimates move inward; the proposed central-disc shape at 4 D is a hypothesis (Section 8.4). The possible low bias and clipping just above 0 D are hypotheses whose range has not been measured (Section 8.4). The FL error is a systematic bias with correlated gaze and accommodation components, not scatter. Local sensitivity to an equal perturbation of the scalar ring-size statistic is larger at field corners; measurement-noise propagation through both inference branches has not been validated. No extrapolation beyond the calibrated field is supported. There is no contraction or unique-fixed-point proof, off-grid accuracy claim or guarantee over a continuous domain. AE7 simultaneous fitting has not been performed. [Implementation Section 7](P4_IMPLEMENTATION.md#7-recorded-results-and-acceptance) contains the numerical comparison and maxima locations.

## 10. HANDOFF: goal closed

The current goal is closed by the user's 2026-11-16 acceptance: **FL default; F/quadratic fallback or future use.** The completed comparison and its strict verdict remain intact. These two P4 documents define the accepted estimator and its implementation; `CURRENT_PLAN.md` Section 17 records this documentation/handoff contract, and the dated `Record.md` closure preserves the decision and evidence.

Candidate next goals are blind/noisy/real-eye validation, accommodation accuracy criteria, iteration robustness and convergence analysis, or AE7 simultaneous fitting. They are separate goals; none is a prerequisite left open for this closure. Reproduction is documented in [implementation Section 8](P4_IMPLEMENTATION.md#8-reproduction-and-source-references); no execution is part of this documentation update.
