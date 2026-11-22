# Alternative model: gaze-only tilt transformation (A = 0 D)

**Status:** design, revision 8, 2026-11-19. Revision 8 applies the audit of revision 7 and the coordinator's decisions on it (Appendix C). The user rules stay in force:

1. **Metric:** "From now on, only use RMS for the ring as the metric. Neglect gaze. The key is how to find the transformation. Once the transformation is found, the reverse transform can be found."
   - The model is judged only by the ring RMS of the forward transformation, training and held-out.
   - Gaze is a known input of the fit.
   - There is no inverse, no gaze gate and no FL or gaze baseline. The reverse transform is a later task.
2. **Minimal parameters, one term after the other.** Each rung adds at most one new fitted value. It is tested against a pre-registered ring-RMS gate and recorded in `Record.md`.
3. **Permission:** "Show me the result for each added term. No automatic term addition without my permission." After every rung the coordinator shows the user the result and waits. No rung, N0 and N1 included, is implemented, dispatched or run without the user's explicit permission for that rung.
4. **No script line limit** (Q10 answered).

**The user's concept (verbatim):** "The general idea is the eye and the camera lens form a single reduced lens to the sensor for p4. When eye tilt is equivalent to lens tilt and offset. The camera transformation is included in the reference when (ADE=BDE=0)." Also: "Use general form, not hardcoded. The magnifications need to be fitted."

**Proposed next rungs [Proposed; not yet permitted]:** N0 (zero-torsion tilt, no new fitted value), then N1 = $(F,d)$ (projective tilt; one new term).
- Each rung is a separate cycle: permission, preservation of the current script, implementation, audit, run, audit, record, show the result, wait (3.6, 7.5).
- N1 is implemented only after the user has seen the N0 result and permits N1.
- L0 is complete and audited (`Record.md`, 2026-11-18).

**File status:** The user asked for this separate file. It is an exception to the one-plan-file rule in `CLAUDE.md`. Do not copy or fold it into `CURRENT_PLAN.md`.

**Scope:** A = 0 D only; shard A00 (noise-free design traces); the eight ring points only.

**Relation to FL:** This model has not replaced FL. FL stays the accepted gaze model. This work changes no FL document, constant, gate or verdict, and it uses no FL value.

**Sources read:** `CLAUDE.md`, `Manifest.md`, `P4_MODEL.md`, `P4_IMPLEMENTATION.md`, `Record.md` (with the L0 section), the round-1 script `Script\p4_tiltA0.py`, the L0 run outputs, revisions 5–7 with their audits, and the lens-model advice. The advice used Wang, Shi, Zhang and Liu, Pattern Recognition 41 (2008) 607–615.

This document is self-contained. It needs no file in `runs\`. Section 1.4 holds every L0 number that it uses.

Labels: **[Derived]** follows from stated premises; **[Empirical]** is observed in recorded data; **[Hypothesis]** is not verified; **[Unverified]** cannot be traced to a source or a derivation. "Rough" marks an estimate that a run must check.

## 0. Summary

1. **Goal and metric.** Find the forward transformation: from the zero-gaze ring $\mathbf Z^0$ and a known gaze $\mathbf w$, predict the eight ring points at $\mathbf w$.
   - The only metric is the ring RMS in µm, on the 2,600 training states and the 7,600 held-out states. Split pools are for diagnosis only.
   - No gaze metric, MAX or P95 is a metric. The 1 µm goal is an RMS goal.
2. **Concept and control.** The eye and the camera form one reduced lens. $\mathbf Z^0$ already contains all radial distortion (eye and camera). So the concept model **S** works in the sensor frame, with no camera step. The control **P** keeps the known camera as a separate stage (3.1).
3. **Model of a rung (S).**
   $$\widehat{\mathbf X}_{n,i}=\mathbf c+H_{F,\boldsymbol\vartheta(\mathbf u_n)}(\mathbf Z^0_i-\mathbf c)+\mathbf o(\mathbf u_n),\qquad
   H_{F,\boldsymbol\vartheta}(\mathbf z)=F\,\frac{[\tilde R(\boldsymbol\vartheta)(z_x,z_y,F)^T]_{xy}}{[\tilde R(\boldsymbol\vartheta)(z_x,z_y,F)^T]_z}.$$
   - $H$ is the projective tilt about the projection centre: the imaged ray bundle turns, or equivalently the lens and the sensor turn together relative to the fixed sources.
   - $F$ (mm) is the effective projection distance.
   - $\tilde R$ is the nested rotation of L0, or the zero-torsion rotation $R_{\rm TF}$ (N0).
   - The tilt equals the gaze, $\boldsymbol\vartheta=\mathbf w$ (known).
   - $\mathbf o$ is a lateral offset: in N1, $\mathbf o=d\,(\tilde R_{13},\tilde R_{23})$. There is no constant term.
   - **Caution:** an ideal lens that turns alone about its projection centre does not move the image. So $H$ is an effective map.
4. **Ladder (3.6): at most one new fitted value per rung.**
   - N0: zero-torsion tilt (+0; $b$).
   - N1: $H$ with $F$; $d$ is L0's $b$ renamed (+1).
   - N2: offset cubic (+1). N2b: axis and cross cubic (+1).
   - N3a: $\mu_\parallel$ (+1). N3b: $\mu_\perp$ (+1).
   - N4: moving distortion centre (+1).
   - Counts: 1, 2, 3, 4, 5, 6, 7.
5. **Per-rung cycle (3.6, 7.5).** Permission; a copy of the current script as the diff base; edit; audit; Codex review; run; rung gate (ring RMS, pre-registered); record; show the result to the user; wait. A passed gate never starts the next rung.
6. **Relation to L0 (3.4) [Derived].** L0's term $b(R_{13},R_{23})$ is exactly the tied offset. So N1 adds one new term ($F$) and fits two values against one. No parameter limit of N1 gives L0.
7. **N1 mechanism (3.8) [Derived; compared with the L0 modes].**
   - The linear part of $H$ ($\sec^2$ along the tilt, $\sec$ across it) reproduces the L0 even residual within a few µm, with no fitted value.
   - The keystone sets $F\approx-14.3$ mm.
   - The L0 corner-minus-axis centroid prefers $F\approx-8.4$ mm. So N1 compromises and leaves a centroid residual for N2/N2b.
8. **N0 (3.5) [Derived].** The L0 roll residual is the nested tilt's roll, and the traces do not roll.
   - **Rung gate:** the fit in S is accepted, the S held-out RMS is below L0's, and the held-out $\Omega$ RMS in S is below 1 µm. This gate also selects the rotation of a later N1: $R_{\rm TF}$ on PASS, the nested $R$ on FAIL.
   - **Recorded prediction check (not a selector):** held-out RMS 150.28 µm (P) and 154.36 µm (S), ±0.5 µm. L0 had 152.30 / 156.33 µm.
9. **N1 (3.6, 3.8).**
   - **Rung gate:** the S fit is accepted and the S held-out RMS is ≤ 25 µm with $R_{\rm TF}$, or ≤ 40 µm with the nested $R$.
   - **Predicted bands [Hypothesis]:** S 8–25 µm ($R_{\rm TF}$) or 24–40 µm (nested). A value below the band is reported as "better than predicted".
10. **Identifiability (4.4).** N1 has rank 2, $|\mathrm{corr}(F,d)|\approx0.999$–0.9998, and a scaled condition of about 45–100 [Derived, rough].
11. **Floor and goal [Empirical, strong].** N0 to N3b are one homography per state. So their ring RMS cannot go below the per-state homography optimum, for which R4 gives 2.32 µm (P) and 2.31 µm (S). The 1 µm RMS goal needs a non-homography term (N4 or later).
12. **Validity gates kept (6.3):** loader, camera closure (its MAX is a validity check, not a metric), constants, fit acceptance (rank, condition, gradient, pole), zero-gaze identity, mode-basis rank, embedded L0 values, signs, and L0 reproduction (cost and held-out RMS).
13. **Implementation (7).**
    - One script, `Script\p4_tiltA0.py`.
    - No inverse code, no gaze statistics, no MAX or P95 outputs, no line limit.
    - The 11 retained scripts do not change.
    - Before each edit, luna copies the current script into `runs\p4_tiltA0` as the diff base.
    - `/codex:review --background` is a required step.
14. **Open item (9).** The user's permission for N0 (Q12). Q7–Q9 stay deferred.

## 1. Interpretation and assumptions

### 1.1 How this design reads the goal

1. The model predicts the eight sensor ring points at a known gaze $\mathbf w$ from the measured zero-gaze ring $\mathbf Z^0$ (known data). The fit target and the metric are the ring points. Gaze is an input, not an output.
2. **Reduced lens.** The eye and the camera act as one lens. $\mathbf Z^0$ is its image at zero gaze. It contains the eye's radial law ($H_0$, $q_0$) and the camera's radial law ($\kappa_1$, $\kappa_2$).
3. **Eye tilt = lens tilt + offset.** The eye turns about its rotation centre, not about the projection centre of the reduced lens. A turn about one point equals a turn about the other point plus a decentration. So a gaze change is a projective tilt ($H$) plus a lateral image offset ($\mathbf o$) [Hypothesis for the mechanism].
4. **"The camera transformation is included in the reference."** S does not remove or re-apply the camera. P keeps the camera as a separate stage and is the control.
5. **"Use general form, not hardcoded."** No ratio between magnifications is fixed. The two magnifications are fitted one after the other (N3a, N3b).
6. **"Minimal; one term after the other; show me the result; no automatic addition."** Each rung adds at most one new fitted value and has a pre-registered ring-RMS gate. It is recorded and shown to the user. The next rung waits for the user's permission.
7. **"Neglect gaze."** The reverse transform (gaze from a ring) is a later task.

### 1.2 Choices

| ID | Question | Choice | Tag |
|---|---|---|---|
| A1 | What does the gaze set? | The tilt $\boldsymbol\vartheta=\mathbf w$ (known) and the offset $\mathbf o$ (tied in N1; cubic terms later). | [Decision]; user concept; advice |
| A2 | Positions | Tilt and offset each use FL's six allowed positions (the reflection rule, 3.3). No constant term. | [Decision] |
| A3 | Placements | S (concept): $\mathbf c+H(\mathbf Z^0-\mathbf c)+\mathbf o$. P (control): $\mathbf c+\operatorname{Cam}(H(\mathbf z^0)+\mathbf o)$. Both are fitted and reported in every run. | User concept; Q2 kept |
| A4 | Tilt map | Projective tilt $H$ about the projection centre; one lens value $F$; exact trigonometry. | [Decision]; advice |
| A5 | Rotation | Nested $R$ of L0, or $R_{\rm TF}$. The N0 rung gate selects it (3.5). | Coordinator (revision-7 audit M1) |
| A6 | Tilt gain | Fixed: 12.5 deg per unit $u$. A free gain is a later check only. | [Decision] |
| A7 | Illumination | One viewing tilt; the sources are fixed (user, Q3). | User |
| A8 | Data | A00; the eight ring points; 2,600 training and 7,600 held-out states; zero gaze is the reference only. | User (Q6) |
| A9 | Metric | Ring RMS (µm), training and held-out; pools for diagnosis only. No gaze metric, MAX or P95. | User |
| A10 | Goal | Held-out ring RMS < 1 µm; reported, not a gate. | User |
| A11 | Magnifications | N3a fits $\mu_\parallel$ with $\mu_\perp=0$; N3b then fits $\mu_\perp$. No ratio is fixed. | User; coordinator |
| A12 | Start values | Known constants embedded from the L0 record. $b_{\rm L0}$ is used as recorded. The N1 seeds come from the L0 ring modes (4.2). No gaze baseline and no FL value is used. | Coordinator (revision-7 audit m6) |
| A13 | Verdict lines | Ring RMS only: S (concept) and P (control), plus the lower-RMS placement as information (6.4). | User |
| A14 | Gate between rungs | A pre-registered ring-RMS rung gate (3.6). | Coordinator; user |
| A15 | Line limit | None; the line count is information only. | User (Q10) |
| A16 | Inverse | None; the reverse transform is a later task. | User |

Reasons:

- **A4.** The L0 even residual ($M$, $S_+$, $S_\times$) is the linear shape of $H$ (3.8). $H$ also has the keystone that L0 lacks. Wang et al. tilt the sensor relative to the lens (eqs. 15–20). That gives the same projective class, but it needs one more isotropic $\sec$. Their order, radial distortion first (eq. 14) and then the tilt (eq. 20), supports S.
- **A6.** With the tilt fixed, the $\sec^2/\sec$ shape fixes the size of the tilt. A cubic tilt and a cubic offset are nearly degenerate (ratio about 0.035), so all curvature goes into the offset [Derived, rough].
- **A11.** $\mu_\perp=0$ is neutral: N3a at $\mu_\parallel=0$ reproduces N2b exactly. Any other tie would either fix a ratio (rejected by the user) or bring the camera into S (against the concept). $\mu_\parallel$ comes first because the even residual along the tilt is the larger one.

### 1.3 Documented constants used (known data, never fitted)

| Quantity | Value |
|---|---|
| $F_{\rm cam}$; $K_1$; $K_2$ | 425.137557657 mm; 2.943551420; −106.482286730 |
| $\kappa_1=K_1/F_{\rm cam}^2$; $\kappa_2=K_2/F_{\rm cam}^4$ | $1.6285934\times10^{-5}$ mm⁻²; $-3.2596\times10^{-9}$ mm⁻⁴ |
| $\mathbf c$ (camera centre) | (0, 0) mm |
| $H_0$; $q_0$ (A00 radial reference) | 2.591651929169045 mm; −0.030048720379678887 |
| $\rho=H_0(1+q_0)$; $c_r=H_0(1+2q_0)$; $C_0/8=(2\rho^2+4c_r^2)/8$ | 2.513776 mm; 2.435900 mm; 4.546573 mm² |
| $w_{\max}$ (gaze normalization) | 12.5 deg |

### 1.4 L0 baseline results used by this revision [Empirical, audited]

From the audited L0 run of 2026-11-18 (round-1 script SHA-256 `5c5f4c61734fb95e8efac86db623cae7804c3b658af796dd8ffca355b7f24521`, recorded in `Record.md`).

**Values embedded in the script (at the precision of the JSON file; V10 checks them against `constants_L0.json` when the file exists).**

| Quantity | JSON key in `constants_L0.json` | P | S |
|---|---|---:|---:|
| $b_{\rm L0}$ (mm) | `fits.<P\|S>.b_mm` | −31.705432974366325 | −31.736164447154525 |
| $\Phi_{\rm L0}$ (mm²) | `fits.<P\|S>.Phi_mm2` | 505.9452035545055 | 533.1086801990386 |
| Held-out ring RMS (mm) | `placements.<P\|S>.ring_mm.held_out.RMS` | 0.15229922014728164 | 0.15632636827891602 |
| Rung tag; status | `rung`; `status` | `L0`; `completed` | same |

**Ring RMS (µm).** Training P 155.96, S 160.09. Held-out P 152.30, S 156.33. R4 per-state homography floor, held-out RMS: P 2.320, S 2.312.

**Held-out residual modes (RMS of the coefficient, µm; residual = measured − model; diagnostics only).**

| Placement | $T_x$ | $T_y$ | $M$ | $S_+$ | $S_\times$ | $\Omega$ | $K_x$ | $K_y$ | $B$ | $\Pi_x$ | $\Pi_y$ | Remainder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P | 46.26 | 46.02 | 100.60 | 26.73 | 42.68 | 20.047348 | 59.77 | 59.26 | 1.54 | 0.80 | 0.79 | 0.97 |
| S | 47.59 | 47.35 | 103.54 | 27.52 | 43.88 | 20.011752 | 60.52 | 60.03 | 1.55 | 0.98 | 0.97 | 0.97 |

$M$ and $S_+$ are even in $u_x$ and $u_y$. $S_\times$ and $\Omega$ are odd × odd. $T_x$, $K_x$ and $\Pi_x$ are odd in $u_x$ and even in $u_y$; $T_y$, $K_y$ and $\Pi_y$ are the reverse.

**Mode coefficients at the diagnostic gazes (µm).** $\mathbf u=\mathbf w/12.5$ deg. "Axis" is $(\pm1,0)$ or $(0,\pm1)$; "corner" is $(\pm1,\pm1)$.

| Mode | P axis | P corner | S axis | S corner | Sign |
|---|---:|---:|---:|---:|---|
| $M$ | 126.168 | 250.421 | 129.882 | 257.448 | positive |
| $S_+$ | 62.471 | 1.588 | 64.284 | 1.587 | axis: + on x, − on y; corner: + |
| $S_\times$ | 0 | 123.989 | 0 | 127.323 | sign of $u_xu_y$ |
| $\Omega$ | 0 | 59.064 | 0 | 58.896 | sign of $u_xu_y$ |
| $K_x$ | 102.929 (x axis) | 104.012 | 104.257 | 105.113 | $-\operatorname{sign}(u_x)$ |
| $K_y$ | 102.929 (y axis) | 101.373 | 104.257 | 102.561 | $-\operatorname{sign}(u_y)$ |
| $T_x$ | 72.413 (x axis) | 13.862 | 73.846 | 10.420 | $\operatorname{sign}(u_x)$ |
| $B$ | −1.684 | −5.007 | −1.701 | −5.039 | negative |
| $\Pi_x$ | 0.125 (x axis) | 3.301 | 0.778 | 2.614 | axis: $-\operatorname{sign}(u_x)$; corner: $+\operatorname{sign}(u_x)$ |

**R4 residual modes (P).** $M$ 2.322 / 5.619 µm and $B$ −3.558 / −8.623 µm (axis / corner). Held-out RMS: $M$ 1.97, $B$ 3.02, remainder 1.45 µm. $S_+$, $S_\times$ and $\Omega$ are below 0.1 µm.

**Selftest.** The round-1 selftest (ST1–ST9 PASS) is recorded in `Record.md`. Each later selftest run replaces the selftest files.

## 2. Geometry and notation

### 2.1 Data and frames

1. Shard A00 holds 10,201 gaze states with 25 nodes each (sensor mm). State $n=101g_a+g_b$: ADE $=-12.5+0.25g_a$ deg, BDE $=-12.5+0.25g_b$ deg, $\mathbf w_n=(\mathrm{BDE},-\mathrm{ADE})^T$; zero gaze $n_0=5100$.
2. The ring is the eight labels $\boldsymbol\ell_i$ of `P4_MODEL.md` Section 2 ($\mathbf d_i=-\boldsymbol\ell_i$), selected by label. No other node is used (user, Q6).
3. **Camera and reference.** $\mathbf X=\mathbf c+\operatorname{Cam}(\mathbf z)$, $\operatorname{Cam}(\mathbf z)=\mathbf z(1+\kappa_1s+\kappa_2s^2)$, $s=z_x^2+z_y^2$. $\mathbf Z^0_i=\mathbf X_{n_0,i}$ and $\mathbf z^0_i=\operatorname{Cam}^{-1}(\mathbf Z^0_i-\mathbf c)$.
   - $\operatorname{Cam}^{-1}$ is the existing radial inverse; its closure is below $10^{-9}$ µm.
   - $\mathbf Z^0$ is known data and is never refitted.
4. **Ring symmetry [Derived].** The points form pairs $\pm\mathbf z^0_i$, so $\sum_i\mathbf z^0_i=\mathbf 0$. The second moment is isotropic: $\sum_i\mathbf z^0_i\mathbf z^{0T}_i=C_0I$ with $C_0=36.3726$ mm². Both hold for $\mathbf Z^0-\mathbf c$ to rounding.

### 2.2 Gaze, tilt and rotations

1. $\mathbf u=\mathbf w/12.5$ deg. The tilt is $\boldsymbol\vartheta=\mathbf w$ (deg). In rad: $\boldsymbol\theta=\frac{\pi}{180}\boldsymbol\vartheta$, $\beta=\theta_x$, $\alpha=-\theta_y$, $s_\theta=\boldsymbol\theta\cdot\boldsymbol\theta$ (rad²).
2. **Nested rotation (L0):**
$$R=R_x(\alpha)R_y(\beta)=\begin{pmatrix}\cos\beta&0&\sin\beta\\\sin\alpha\sin\beta&\cos\alpha&-\sin\alpha\cos\beta\\-\cos\alpha\sin\beta&\sin\alpha&\cos\alpha\cos\beta\end{pmatrix}.$$
3. **Tilted axis.** $\mathbf a=R\mathbf e_Z=(\sin\beta,-\sin\alpha\cos\beta,\cos\alpha\cos\beta)^T$, with tangent $\boldsymbol\tau_R=(a_x,a_y)/a_z$, which equals the secant tangent of `P4_MODEL.md` Section 2 [Derived]. The total tilt angle $\varphi$ has $\cos\varphi=a_z$.
4. **Zero-torsion rotation** (the shortest arc from $\mathbf e_Z$ to $\mathbf a$):
$$R_{\rm TF}=I+[\mathbf v]_\times+\frac{[\mathbf v]_\times^2}{1+a_z}=\begin{pmatrix}1-\frac{a_x^2}{1+a_z}&-\frac{a_xa_y}{1+a_z}&a_x\\-\frac{a_xa_y}{1+a_z}&1-\frac{a_y^2}{1+a_z}&a_y\\-a_x&-a_y&a_z\end{pmatrix},\qquad\mathbf v=(-a_y,a_x,0)^T.$$
   It has the same tilted axis as $R$ and a symmetric upper-left block. It is complex-safe (rational in $\mathbf a$). $R_{\rm TF}(\mathbf 0)=I$ exactly. $\tilde R$ denotes the rotation of a rung.
5. At 12.5 deg: $\theta_0^2=0.0475964$, $\tan\theta_0=0.2216947$, $\sin\theta_0=0.2164396$, $\cos\theta_0=0.9762960$, $\sec\theta_0=1.0242801$, $\sec^2\theta_0=1.0491496$. At a corner $a_z=\cos^2\theta_0=0.9531539$ and $|\boldsymbol\tau_R|=0.317355$.

### 2.3 Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $\mathbf X_{n,i}$, $\widehat{\mathbf X}_{n,i}$; $\mathbf Z^0_i$, $\mathbf z^0_i$; $\mathbf c$ | Measured and model points; reference with and without the camera; camera centre | mm |
| $F$; $H_{F,\boldsymbol\vartheta}$; $J$; $\mathbf q$; $D_H$ | Projection distance; projective tilt; its linear part at $\mathbf z=\mathbf 0$; keystone vector $(\tilde R_{31},\tilde R_{32})/(F\tilde R_{33})$; projective denominator $[\tilde R(\mathbf z,F)]_z/F$ | mm; mm → mm; —; mm⁻¹; — |
| $\mathbf o(\mathbf u)$; $d$; $e_o$, $e_{oa}$, $e_{oc}$; $b$ | Lateral offset; tied offset value (L0's $b$ renamed); offset cubic coefficients; L0 offset value | mm |
| $g_0$ | Zero-gaze gain of N1, $F+d+C_0/(8F)$ | mm/rad |
| $\mu_\parallel$, $\mu_\perp$; $\Lambda$ | Magnifications along and across the tilt (N3a, N3b); $\Lambda=(1+\mu_\perp s_\theta)I+(\mu_\parallel-\mu_\perp)\boldsymbol\theta\boldsymbol\theta^T$ | rad⁻²; — |
| $\lambda$ | Fraction of the ring motion that the distortion centre follows (N4) | — |
| $\Phi$; $\gamma$ | Training loss; scaled gradient | mm²; — |
| RMS$_{\rm tr}$, RMS$_{\rm ho}$ | Training and held-out ring RMS | µm |
| $G_k$; $G_{\rm L0}$ | Relative fall of RMS$_{\rm ho}$ over rung $k-1$; the same over L0 | — |

## 3. The reduced-lens model

### 3.1 Concept and placements

1. **S, the concept.** $\widehat{\mathbf X}_{n,i}=\mathbf c+H_{F,\boldsymbol\vartheta}(\mathbf Z^0_i-\mathbf c)+\mathbf o(\mathbf u_n)$. No camera step follows the tilt. $F$ and $\mathbf o$ are in sensor mm.
2. **P, the control.** $\widehat{\mathbf X}_{n,i}=\mathbf c+\operatorname{Cam}\big(H_{F,\boldsymbol\vartheta}(\mathbf z^0_i)+\mathbf o(\mathbf u_n)\big)$. It is the same rung, fit and gates. Only the known camera is removed from the reference once and applied once after $H$ and $\mathbf o$. It costs no fitted value.
3. **Verdict.** S gives the concept result and P the control result, each as a ring RMS (6.4). The placement with the lower held-out RMS is information only. The rung gate is judged in S.
4. **What S cannot model and P can [Derived].**
   - The camera stretch at a displaced ring: $3\kappa_1t^2+5\kappa_2t^4$ radially and $\kappa_1t^2+\kappa_2t^4$ tangentially, with $t$ the distance of the ring centre from $\mathbf c$. At the 12.5-deg axis gaze ($t=6.866$ mm) this is 5.70 µm radially (5.56 µm after the $\cos\theta_0$ foreshortening) and 1.91 µm tangentially over $\rho$.
   - The camera centre shift $\kappa_1t^3$, about 14 µm at the corner.
   - L0 showed this: S − P of the even modes was +5.53 / +1.90 µm along / across the tilt at the axis gaze [Empirical].
   - Prediction: P ≤ S at N1, by about 3–8 µm RMS [Hypothesis].
5. **Physics caution.** An ideal lens that turns alone about its projection centre leaves the image of fixed sources unchanged. $H$ is the image change when the imaged ray bundle turns, or equivalently when the lens and the sensor turn together. So $F$ and $d$ are effective constants of the reduced system (the P4 reflection path), not eye distances [Derived for an ideal thin lens; Hypothesis for the interpretation].

### 3.2 The projective tilt $H$

$$H_{F,\boldsymbol\vartheta}(\mathbf z)=F\,\frac{[\tilde R\,(z_x,z_y,F)^T]_{xy}}{[\tilde R\,(z_x,z_y,F)^T]_z},\qquad D_H(\mathbf z)=\tilde R_{33}+\frac{\tilde R_{31}z_x+\tilde R_{32}z_y}{F},\qquad\text{pole gate }D_H\ge0.1.$$

- **H1 [Derived].** $\boldsymbol\vartheta=\mathbf 0$ gives $H(\mathbf z)=\mathbf z$ exactly.
- **H2 [Derived].** $H(\mathbf 0)=F\boldsymbol\tau_R$. It is the same for $R$ and $R_{\rm TF}$.
- **H3, linear part [Derived].** $J=\tilde R_{33}^{-1}[\tilde R_{xy,xy}-\boldsymbol\tau_R(\tilde R_{31},\tilde R_{32})]$. It does not depend on $F$.
  - Nested $R$ on an axis: $\mathrm{diag}(\sec^2\theta,\sec\theta)$.
  - Nested $R$ in general: $(\cos\alpha\cos\beta)^{-1}\begin{pmatrix}\sec\beta&-\tan\alpha\tan\beta\\0&\sec\alpha\end{pmatrix}$, with a roll of about $\alpha\beta/2$.
  - $R_{\rm TF}$: $\sec^2\varphi\,\mathbf n\mathbf n^T+\sec\varphi\,\mathbf k\mathbf k^T$, symmetric with no roll.
  - L0 has $\cos$ along the tilt and 1 across it.
- **H4, keystone [Derived].** The quadratic term is $-(\mathbf q\cdot\mathbf z)J\mathbf z$.
  - For $R_{\rm TF}$, $\mathbf q=-\boldsymbol\tau_R/F$.
  - On an axis the $K$ coefficient is about $\tan\theta\sec^2\theta\,\rho^2/F=1.47/F$ mm² at 12.5 deg (1.46/F by least squares on the eight points).
  - Its ring mean moves the centroid by $(C_0/8)\tan\theta\sec^2\theta/F$, which is 1.0575/F mm² at 12.5 deg.
  - The cubic term $(\mathbf q\cdot\mathbf z)^2J\mathbf z$ is about 4 µm at the edge points at the axis gaze and about 16 µm at the two corner points along the tilt at the corner gaze.
- **H5, class [Derived].** For a fixed state, $H+\mathbf o$ is a homography (S), and P is Cam ∘ homography. So no rung up to N3b can go below the per-state homography optimum.
- **H6, mirror [Derived].** $(\boldsymbol\vartheta,F,d)\to(-\boldsymbol\vartheta,-F,-d)$ leaves $H+\mathbf o$ unchanged for $R$ and $R_{\rm TF}$. The tilt is fixed at $+\mathbf w$, so the data set the signs (V11).
- **H7 [Derived].** $H$ equals the revision-4 map with $\kappa=1/F$ and $b=F$ (pivot at the projection centre). So the round-1 function `transform`, called with $b=F$ and $\kappa=1/F$, computes $H$, and its denominator is $D_H$.

### 3.3 The offset $\mathbf o(\mathbf u)$

1. **N1, tied offset.** $\mathbf o=d\,\mathbf a_{xy}$, with one value $d$ (mm). A turn about the point $(0,0,c)$ on the axis gives the lateral offset $-c\,\mathbf a_{xy}$. So $d=-c$, where $c$ is the axial position of the rotation centre relative to the projection centre [Derived]. Only the lateral part is used [Hypothesis for the mechanism].
2. **Later rungs.** N2: $\mathbf o\mathrel{+}=e_o\lVert\mathbf u\rVert^2\mathbf u$. N2b: $o_x\mathrel{+}=e_{oa}u_x^3+e_{oc}u_xu_y^2$ and $o_y\mathrel{+}=e_{oa}u_y^3+e_{oc}u_x^2u_y$, with x and y tied. The linear positions are not used, because $d\,\mathbf a_{xy}$ carries the linear offset.
3. **Symmetry [Derived].** $o_x$ is odd in $u_x$ and even in $u_y$, and $o_y$ the reverse. All terms above obey this.
4. **No constant term.** $\mathbf o(\mathbf 0)=\mathbf 0$. A constant offset is a shift of $\mathbf Z^0$; it is not identifiable and is forbidden by the symmetry and by V8.

### 3.4 Relation to L0: N1 adds one term

1. **$d$ is L0's $b$ under a new name [Derived].** L0 is $R_{xy,xy}\mathbf z+b\,(R_{13},R_{23})$. Its offset term is exactly $d\,\mathbf a_{xy}$ (identical columns). So $b$ and $d$ are never fitted together.
2. **One new term.** N1 replaces the orthographic tilt by $H$, with one new value $F$.
   - This one term changes the linear shape from ($\cos$, 1) to ($\sec^2$, $\sec$).
   - It adds the keystone $1/F$.
   - It adds the centre motion $F\boldsymbol\tau_R$.
   - So N1 fits two values against one at L0.
3. **$F+d$ [Derived].** For a single-axis tilt the N1 centroid is
   $$\bar x(\theta)=F\tan\theta+d\sin\theta+\frac{C_0}{8F}\tan\theta\sec^2\theta=g_0\,\theta+\Big(\frac F3-\frac d6+\frac43\frac{C_0}{8F}\Big)\theta^3+\dots$$
   $g_0$ must match the linear gain of the traces. L0's $b_{\rm L0}=-31.705$ mm is an upper bound in magnitude, because the sine law also absorbed curvature. So $F+d\approx-31.1$ to $-31.4$ mm for $F\approx-14$ mm [Derived, rough].
4. **No nesting [Derived].** As $F\to\pm\infty$ with $F+d$ fixed, $F(\tan\theta-\sin\theta)$ diverges, and the linear part stays ($\sec^2$, $\sec$). So no parameter limit gives L0. Consequences:
   - no nested start;
   - $\Phi_{\rm N1}\le\Phi_{\rm L0}$ is not guaranteed;
   - V12 checks that L0 is still reproduced.
5. **One-value variants, considered and not chosen (revision-6 audit P1).**
   - **N1a-b: $d=b_{\rm L0}-F$.** Then $g_0=b_{\rm L0}+C_0/(8F)\approx-32.03$ mm/rad, against a trace gain of about −31.47 mm/rad (the zero-gaze gain recorded in the L0 run; quoted here only to explain this variant). $F$ cannot repair this, because $dg_0/dF\approx-0.023$ per mm. That leaves about 123 µm linear and 22 µm cubic error at the 12.5-deg edge, so the held-out RMS would stay at about 100–115 µm [Derived, rough].
   - **N1a-G: $g_0$ tied to the B3 gain.** The model would import a value from a gaze baseline.
   - **Chosen: N1 = $(F,d)$.** One new term, one new value, and $d$ stays free as $b$ was.

### 3.5 Zero-torsion tilt (rung N0)

1. **Evidence [Empirical + Derived].**
   - The L0 roll residual at the 12.5-deg corners is 59.064 µm (P) and 58.896 µm (S).
   - The roll of the nested tilt is $\rho\omega$ with $\omega=\tfrac12\sin\alpha\sin\beta=-\tfrac12\sin^2\theta_0$. So $\rho\omega=-58.880$ µm, or 59.057 µm with the P camera factor of 1.0030. So the traced ring rolls by less than 0.02 µm.
   - The held-out $\Omega$ RMS (20.05 µm) agrees within about 1 % with the RMS of the model roll (about 19.8 µm).
   - So N0's result is largely predicted by L0.
2. **Why no other Euler order [Derived].** $R_xR_y$ reproduces the traces' secant tangent exactly, so the only freedom is the roll about the tilted axis.
3. **The rung.** L0 with $R$ replaced by $R_{\rm TF}$: $R_{{\rm TF},xy,xy}\mathbf z+b\,\mathbf a_{xy}$. One fitted value, $b$; no new value. The centre law is unchanged.
4. **Predicted change [Derived, second order; revision-7 audit m2].**
   - The roll mode $\Omega$ is removed (58.88 µm at the corners).
   - At a corner the symmetric part changes as well: $\Delta M=\rho(1-\cos\alpha)(1-\cos\beta)/2=+0.706$ µm in the model, $\Delta S_+\approx-1.41$ µm, $\Delta S_\times\approx0.02$ µm.
   - The other modes change by at most 1.4 µm at a corner ($S_+$), and their held-out RMS by less than 0.2 µm.
   - $b$ changes by less than $10^{-4}$ relative, because the change is a linear field, orthogonal to the translation.
5. **Predicted held-out RMS [Derived].**
   - First order: removing the $\Omega$ part gives $\sqrt{\mathrm{RMS}_{\rm L0}^2-1.4390\,\Omega_{\rm L0}^2}$, that is 150.39 µm (P) and 154.47 µm (S).
   - The $\Delta M$ cross term with the L0 $M$ residual adds about −0.11 µm. So the predictions are **150.28 µm (P) and 154.36 µm (S)**. The training RMS falls in the same way.
6. **N0 rung gate and rotation rule (revision-7 audit M1).** N0 PASSES, and a later N1 uses $R_{\rm TF}$, if all three hold:
   - (a) the S fit is accepted;
   - (b) the S held-out RMS is below L0's (156.32636827891602 µm);
   - (c) the held-out $\Omega$ RMS in S is below 1 µm.
   Otherwise N0 FAILS, a later N1 uses the nested $R$, and the record and the report state this. The rule uses S only, so an unavailable P fit does not change it.
7. **Recorded checks (not selectors).**
   - The prediction check: $|\mathrm{RMS}_{\rm ho}-\text{prediction}|\le0.5$ µm, in S (154.36 µm) and in P (150.28 µm). If the P fit is not accepted, the P check is "UNAVAILABLE".
   - The mode-RMS check: every other mode's held-out RMS is within 1 µm of L0.
8. **The rule fixes only the rotation.** It does not permit N1. N1 takes the result as a required option, `--tilt zero-torsion` or `--tilt nested`.
9. **Keystone pattern [Derived; Empirical comparison].** With $R_{\rm TF}$, $|K_x|:|K_y|=1.024$ at a corner, against 1.026 in the traces. The nested $R$ gives 0.976.

### 3.6 Ladder and per-rung cycle

**Per-rung cycle (user rules).** Every rung, N0 and N1 included, follows these steps:

1. The user gives explicit permission for that rung.
2. luna copies the current script as the diff base (7.5).
3. The rung is implemented, audited and reviewed by Codex.
4. The rung runs.
5. The results audit checks the validity gates, the rung gate and the predicted band.
6. The rung is recorded in `Record.md`.
7. The coordinator shows the user the result: training and held-out ring RMS in S and P, the floor RMS, the rung gate, the band, and the residual-mode RMS against the prediction.
8. The coordinator **waits**.

A passed gate never starts, implements or dispatches the next rung. A failed gate is recorded, and the user decides what follows. Status: L0 is done; every other row is proposed and not permitted.

| Rung | Added term | Fitted values | Count | Meaning | Trigger (mode diagnostics of the previous rung) | Rung gate (ring RMS; judged in S) | Predicted band [Hypothesis] |
|---|---|---|---:|---|---|---|---|
| **L0** | orthographic tilt, offset $b\,\mathbf a_{xy}$ | $b$ | 1 | Baseline (done) | — | — | — |
| **N0** | zero-torsion rotation | $b$ | 1 (+0) | The traced ring does not roll | $\Omega$ odd × odd, about ±58.9 µm at the corners | PASS if (a) S fit accepted, (b) S RMS$_{\rm ho}$ below L0's, (c) $\Omega$ RMS (S) < 1 µm. It also selects the N1 rotation (3.5 item 6). | 154.36 µm (S), 150.28 µm (P), ±0.5 µm; recorded only [Derived] |
| **N1** | projective tilt $H$ with $F$; $d=$ L0's $b$ renamed | $F,d$ | 2 (+1) | The reduced system tilts with the eye; rotation centre at $c=-d$ | $M\propto\lVert\mathbf u\rVert^2$; $S_+$/$S_\times$ in the $\sec^2/\sec$ pattern; $K$ odd | PASS if the S fit is accepted and S RMS$_{\rm ho}$ ≤ 25 µm ($R_{\rm TF}$) or ≤ 40 µm (nested $R$) | S: 8–25 µm ($R_{\rm TF}$), 24–40 µm (nested) [prediction widened by about ±5 µm] |
| **N2** | offset cubic $e_o\lVert\mathbf u\rVert^2\mathbf u$ | $F,d,e_o$ | 3 (+1) | Curvature of the decentration; in S also the camera centre shift | Centroid residual $T+0.72K+1.44\Pi$, odd and cubic | PASS if $G_k\ge0.10$ | Set in the N2 amendment from the N1 result |
| **N2b** | split $e_o$ into $e_{oa}$, $e_{oc}$ (x, y tied) | $F,d,e_{oa},e_{oc}$ | 4 (+1) | Axis and diagonal curvature differ | Centroid residual at the diagonals differs from the axes | PASS if $G_k\ge0.10$ | Set in the N2b amendment |
| **N3a** | $\mu_\parallel$, with $\mu_\perp=0$ | $\ldots,\mu_\parallel$ | 5 (+1) | Tangential magnification; in S the camera stretch along the tilt | Along-tilt even residual ($M+S_+$ on the axes, $M+S_\times$ at the corners) exceeds R4's by more than 1 µm, or the S − P gap of it exceeds 1 µm | PASS if $G_k\ge0.10$ | Set in the N3a amendment |
| **N3b** | $\mu_\perp$ (general form) | $\ldots,\mu_\parallel,\mu_\perp$ | 6 (+1) | Sagittal magnification. The ratio $\mu_\parallel/\mu_\perp$ is reported, flagged "near 3" when $\lvert\mu_\parallel/\mu_\perp-3\rvert<0.15$, and never fixed. | Across-tilt even residual ($M-S_+$, $M-S_\times$) exceeds R4's by more than 1 µm | PASS if $G_k\ge0.10$ | Set in the N3b amendment |
| **N4** | distortion centre that follows the ring (fraction $\lambda$) | $\ldots,\lambda$ | 7 (+1) | Decentred radial law of the reduced lens (paper eq. 4 form) | At the R4 floor (RMS ≤ 1.5 × floor RMS), with $B$, $\Pi$ and the remainder dominant | PASS if $G_k\ge0.10$ | Set in the N4 amendment |

Notes:

1. **Band and gate (revision-7 audit M2).**
   - For N1, the gate is the upper edge of the band, so the two cannot disagree.
   - A value below the lower edge PASSES and is reported as "better than predicted". Its prediction is then recorded as wrong in that direction.
   - The bands are hypotheses: the rough predictions of 3.8, widened by about ±5 µm.
2. **N2 to N4.** Their bands depend on earlier results. Each rung's amendment sets its band before the user is asked for permission. The gate $G_k\ge0.10$ uses the threshold of the deferred stop rule (Q9). This is low risk, because every rung still needs permission.
3. **N3 form.**
   - The ring part becomes $\Lambda\,(H(\mathbf z)-H(\mathbf 0))+H(\mathbf 0)+\mathbf o$; the N3a amendment fixes the exact form.
   - $\Lambda$ is linear per state, so H5 holds.
   - Pre-registered expectations [Derived, second order, rough]: after N1 in P, both values are about 0.01–0.04 rad⁻². In S the camera adds about +0.048 along and +0.016 across.
4. **N4 (defined, not built).** $\widehat{\mathbf X}=\mathbf c+D_{\mathbf c_d(\mathbf u)}\big(H(\boldsymbol\zeta)+\mathbf o\big)$.
   - $\boldsymbol\zeta$ is the ideal ring. $D$ is the known radial law (eye $H_0$, $q_0$; in P also Cam). $\mathbf c_d=\lambda(F\boldsymbol\tau_R+\mathbf o)$.
   - It is the only rung that is not a homography per state. It needs its own amendment.
5. A free tilt gain (+1) is a check only, if a $\sec^2/\sec$ mismatch remains after N3b.
6. **Order.**
   - N0 first: no new value, one mode, and a predicted result.
   - N1: it explains the largest modes.
   - The offset terms: the centroid residual after N1 is predicted to be larger than the even residual.
   - Then the magnifications, then N4.
7. **Tie map.**
   - Tilt: $\vartheta_x=12.5u_x$, $\vartheta_y=12.5u_y$; all other tilt positions are zero.
   - Offset: N1 uses only the tie $d\,\mathbf a_{xy}$. N2 uses $u_x^3$ and $u_xu_y^2$ (for $o_x$) and $u_x^2u_y$ and $u_y^3$ (for $o_y$). N2b unties the axis and cross positions.
   - No constants.

### 3.7 Stop rule [Proposed, not yet accepted by the user]

The user deferred this rule (Q9). It does not replace the rung gates or the user's permission. If the user accepts it, the coordinator uses it only to recommend a step:

1. If RMS$_{\rm ho}$ (S) is below 1 µm, recommend: stop and report.
2. If a rung fails its gate, recommend: keep the previous rung.
3. Otherwise, recommend the next row.

N1 is not nested with L0 or N0, so its gain compares two different structures.

### 3.8 Predicted effects of N1 (verification of the advice)

This section compares the formulas of 3.2–3.4 with the L0 modes of 1.4 at the diagnostic gazes. These are diagnostics. The rung gate is the ring RMS.

1. **Linear shape: confirmed [Derived; Empirical comparison].**
   - On the axis, $H-{\rm L0}$ is $(\sec^2\theta_0-\cos\theta_0)\rho=183.1$ µm along the tilt and $(\sec\theta_0-1)\rho=61.0$ µm across it. So $M=122.3$ and $S_+=61.2$ µm with the camera factor. The L0 residuals are 126.17 and 62.47 µm.
   - At the corner, the symmetric part of $J$ is 1.10041 / 1.04884; L0 has 0.95287 / 0.99972. So $M=247.9$ and $S_\times=123.7$ µm. The L0 residuals are 250.42 and 123.99 µm.
   - The cubic term of $H$ adds, in the model, about +2.0 µm $M$, +0.7 µm $S_+$ and +1.7 µm $B$ on the axis. At the corner it adds about +4.2 µm $M$, +5.3 µm $S_\times$ and +3.9 µm $B$ [Derived, rough].
   - So after N1 in P, $M$, $S_+$ and $S_\times$ are about 1–5 µm, of either sign.
   - In S the camera stretch adds about +3.7 / +1.8 µm ($M$ / $S_+$) on the axis, and +7.0 / +3.3 µm ($M$ / $S_\times$) at the corner.
2. **Keystone: confirmed [Derived].**
   - $K_x=-102.93$ µm at (12.5, 0) gives $F=-14.2$ to $-14.3$ mm, with $F<0$.
   - With $R_{\rm TF}$, the predicted corner keystone is 108.0 / 105.4 µm, against the traced 104.0 / 101.4 µm [rough]. So expect corner $K$ residuals of a few µm.
3. **Translation: the advice is not confirmed [Derived, approximate].**
   - The centroid includes the keystone mean $(C_0/8)\tan\theta\sec^2\theta/F$ (H4). The advice left this term out.
   - The L0 modes give the corner-minus-axis centroid residual: $(T_x+0.72K_x+1.44\Pi_x)$ is −56.23 µm at the corner and −1.82 µm on the axis. The difference is −54.40 µm. The L0 model has no corner-minus-axis difference.
   - N1 gives the difference $F\tan\theta_0(\sec\theta_0-1)+0.078907/F$ mm, with $\tan\theta_0(\sec\theta_0-1)=0.0053828$.
   - Setting this equal to −0.05440 mm gives $F=-8.35$ mm. The second root, $F=-1.76$ mm, is not physical.
   - So the centroid wants $|F|\approx8.4$ mm and the keystone wants 14.3 mm. They agree in sign but differ by about 40 %.
   - **Expected compromise [Hypothesis, rough].** The keystone dominates, so $F\approx-13.4$ to $-14.1$ mm. The centroid residual at the corners is then about +25 µm, from the cross term. The axis residual cannot be derived from one axis gaze; the run measures it, and it is probably 5–10 µm. The $K$ residual is about 5–10 µm. This is the N2/N2b trigger.
4. **Roll [Derived].**
   - With the nested $R$, $H$ enlarges the roll at a corner from 59.1 to about 65.0 µm (0.025783 against 0.023423).
   - As a per-point RMS, the L0 roll is $\sqrt{1.4390}\times20.05=24.05$ µm (P). With $H$ it is about 25–26.5 µm.
   - With $R_{\rm TF}$, it is below 1 µm.
5. **$B$ [Derived; Empirical comparison].** The cubic term moves $B$ to about −3.4 / −8.9 µm (axis / corner), near R4's −3.6 / −8.6 µm. So the $B$ RMS is about 3 µm.
6. **Ring RMS predictions (held-out; training similar) [Hypothesis, rough unless marked].**

| Rung | P | S |
|---|---:|---:|
| L0 (recorded) | 152.30 | 156.33 |
| N0 | 150.28 [Derived] | 154.36 [Derived] |
| N1 with $R_{\rm TF}$ | 10–15 | 13–20 |
| N1 with nested $R$ (roll about 25–26.5 µm, in quadrature with the rest) | 28–31 | 29–34 |
| R4 floor (recorded) | 2.32 | 2.31 |

7. **Floor and the 1 µm goal [Empirical, strong].**
   - N0 to N3b cannot go below the per-state homography RMS optimum. R4 gives an upper bound for it: 2.32 µm held-out (P).
   - The R4 residual is mainly $B$ (3.02 µm RMS) and the remainder (1.45 µm). These lie outside the first-order homography modes.
   - So the 1 µm RMS goal needs N4 or a later non-projective term, and it is still unlikely [Hypothesis].
   - Historical order-A fits with a free offset reached 1.72 µm RMS on all 25 nodes of a 441-state lattice (`Record.md`) [Empirical, historical].

## 4. Fit procedure at A = 0

### 4.1 Data, loss and fitted values

1. Load only shard A00 and the manifest, through the unchanged loader and its gates. Use the eight ring points of all 10,201 states.
2. Training: split `train` (even/even, without zero gaze), 2,600 states. Held-out: `even_odd`, `odd_even`, `odd_odd`, 7,600 states. Zero gaze is the reference only. Every held-out gaze lies inside the trained field (interpolation only).
3. Loss: $\Phi(\mathbf p)=\sum_{n\in\mathcal T}\sum_i\lVert\widehat{\mathbf X}_{n,i}(\mathbf p)-\mathbf X_{n,i}\rVert^2$ (mm²), with 41,600 residuals, unit weights and no regularisation. The gaze is a known input.
4. Fitted values: N0 $\mathbf p=(b)$; N1 $\mathbf p=(F,d)$ (mm; pre-camera mm in P, sensor mm in S).

### 4.2 Start values (known constants from the L0 record; revision-7 audit m6)

1. **Embedded L0 values.** The script holds the values of 1.4 as known constants.
   - If `runs\p4_tiltA0\constants_L0.json` exists, the script checks it: the same path checks as the output guard; rung `L0`; status `completed`; every embedded value equal to its JSON key within $10^{-12}$ relative. It records the file's SHA-256.
   - A mismatch exits with code 2 (V10). A missing file is reported only.
2. **N0.** One start per placement: $b=b_{\rm L0}$. N0 is linear in $b$ in S [Derived].
3. **N1.** Two seeds per placement. Each comes only from the L0 ring record (the $b_{\rm L0}$ values and the L0 mode table). No value comes from a gaze baseline or from FL.
   - **Seed A:** $F_A=-14.3$ mm, from the L0 $K_x$ mode (3.8 item 2).
   - **Seed B:** $F_B=-8.35$ mm, from the L0 corner-minus-axis centroid (3.8 item 3).
   - For each seed, $d=b_{\rm L0}-C_0/(8F)-F$. In P: $d_A=-17.087491$ mm and $d_B=-22.810933$ mm. In S: $d_A=-17.118222$ mm and $d_B=-22.841664$ mm.
   - The seeds set only the starting point. The run selects the accepted start with the lower $\Phi$.
   - It flags "distinct equal-cost minima" if both starts are accepted, their $\Phi$ agree within $10^{-9}$ relative, and their values differ by more than $10^{-6}$ relative (report only).
4. No mirrored start. The tilt is fixed at $+\mathbf w$, so the data set the signs (V11).

### 4.3 Solver (round-1 Levenberg–Marquardt, unchanged in behaviour)

1. The residual must be finite, with $D_H\ge0.1$. N1 reuses `transform` with $b=F$ and $\kappa=1/F$ (H7), so the round-1 denominator test covers $D_H$ without change.
2. Jacobian by complex step: $h_k=10^{-20}\max(1,|p_k|)$. The forward code is complex-safe. There is no `abs`, norm or comparison inside differentiated code.
3. **Iterations (revision-7 audit m8).** `solve` and `factor` run the iterations without change. `factor` uses its own rank and condition test for more than one column (rank tolerance $\sigma_{\max}\max(\text{shape})\varepsilon$, condition ≤ $10^8$).
4. Damped step with $\lambda=10^{-10}\sigma_{\max}^2$ per iteration. Accept a trial only if the cost does not increase ($\le$). After 18 rejections the iteration stalls. At most 200 iterations.
5. **Acceptance.** As in the round-1 `fit`, acceptance uses `joint.scaled_svd` on the final Jacobian: full column rank and a scaled condition of at most $10^8$. It also needs solver code 0, $\gamma\le10^{-10}$ with $\gamma=\lVert\widetilde J^T\mathbf r\rVert_\infty/\max(1,\sigma_{\max}\lVert\mathbf r\rVert_2)$, and $D_H\ge0.1$ on the training states. These gates do not change.
6. R4 keeps strict decrease ($<$) and its 10-iteration cap.

### 4.4 Identifiability and signs

1. **Report** for every accepted fit: rank, scaled condition, singular values, the right singular vector of the smallest singular value, and the correlations.
2. **N0 [Derived].** One column, so the condition is 1. The zero-torsion change is orthogonal to the translation, so $b$ stays as at L0.
3. **N1 [Derived; size rough].**
   - $\partial H/\partial F=\boldsymbol\tau_R+(\mathbf q\cdot\mathbf z)J\mathbf z/F+\dots$: a translation ($\tan$) plus the keystone over $F$.
   - $\partial\mathbf o/\partial d=\mathbf a_{xy}$: a translation ($\sin$).
   - The keystone and the third-order $\tan-\sin$ difference separate them.
   - Expected: rank 2, $|\mathrm{corr}(F,d)|\approx0.999$–0.9998, scaled condition about 45–100. The well-determined combination is $g_0=F+d+C_0/(8F)$, which is reported.
4. **Signs (V11).** N0: $b<0$. N1: $F+d<0$ (the translation sign). The sign of $F$ is a result; the prediction is $F<0$.
5. **Later rungs [Hypothesis].**
   - The offset cubic shares the cubic centroid with $F$. After N2, $F$ rests mainly on the keystone, so the condition can reach about $10^3$–$10^4$.
   - $\mu_\parallel$ and $\mu_\perp$ give orthogonal along-only and across-only stretches, because the ring's second moment is isotropic [Derived].

| Rung | Count | Data values per fitted value | Expected scaled condition |
|---|---:|---:|---|
| N0 | 1 | 41,600 | 1 [Derived] |
| N1 | 2 | 20,800 | 45–100 [Derived, rough] |
| N2; N2b | 3; 4 | 13,867; 10,400 | about $10^3$–$10^4$ [Hypothesis] |
| N3a; N3b | 5; 6 | 8,320; 6,933 | as N2 [Hypothesis] |
| N4 | 7 | 5,943 | unknown |

### 4.5 How to avoid fitting the camera twice

The camera constants and $\mathbf Z^0$ are known data and are never fitted. S uses no camera step. P removes the camera from the reference once (exact inverse) and applies it once after $H$ and $\mathbf o$. The excess of S's ring RMS over P's measures the camera effect at displaced rings.

## 5. Reverse transform

The reverse transform (gaze from a measured ring) is a later task. Once the forward transformation is found, the reverse transform can be found (user). This revision has no inverse, no gaze metric and no gaze baseline.

## 6. Metrics, diagnostics and gates

### 6.1 The metric

1. **Ring RMS (µm).** Point error $e_{n,i}=1000\lVert\widehat{\mathbf X}_{n,i}-\mathbf X_{n,i}\rVert_2$, and $\mathrm{RMS}=\sqrt{\operatorname{mean}e^2}$ over the states and points of a pool. The metric is RMS$_{\rm tr}$ (2,600 × 8 points) and RMS$_{\rm ho}$ (7,600 × 8 points), in the sensor frame, for both placements.
2. **Pools for diagnosis only.** The parity splits; all nonzero states; the gaze bins $|\mathbf w|<4$, 4–8, 8–12 and ≥ 12 deg. Zero gaze is reported separately; it is exact by construction (V8).
3. **RMS only (revision-7 audit M4).** `ring_scores`, `mode_table` and `distribution` return only RMS values (and counts). They return no MAX and no P95. The camera-closure MAX of V3 stays, because it is a validity check, not a metric.
4. **R4 floor.**
   - For each state, a free homography (the unchanged round-1 method: a linear start, then at most 10 strict LM steps).
   - The floor is the per-state choice between R4 and the rung, by the lower sum of squares.
   - Report its training and held-out RMS. R4 is an upper bound on the per-state homography optimum.
5. **Goal.** RMS$_{\rm ho}<1$ µm. It is reported, but it is not a gate.

### 6.2 Diagnostics (used only to choose the next term)

1. **Residual modes.** The 11-mode basis at $\mathbf p_i=\mathbf z^0_i$ ($\rho=2.5138$ mm):

| # | Mode | Vector at point $i$ | # | Mode | Vector at point $i$ |
|---|---|---|---|---|---|
| 1 | $T_x$ | $(1,0)$ | 7 | $K_x$ | $p_{i,x}\mathbf p_i/\rho^2$ |
| 2 | $T_y$ | $(0,1)$ | 8 | $K_y$ | $p_{i,y}\mathbf p_i/\rho^2$ |
| 3 | $M$ | $\mathbf p_i/\rho$ | 9 | $B$ | $\mathbf p_i(\lVert\mathbf d_i\rVert^2-1)/\rho$ |
| 4 | $S_+$ | $(p_{i,x},-p_{i,y})/\rho$ | 10 | $\Pi_x$ | $(\lVert\mathbf p_i\rVert^2/\rho^2,0)$ |
| 5 | $S_\times$ | $(p_{i,y},p_{i,x})/\rho$ | 11 | $\Pi_y$ | $(0,\lVert\mathbf p_i\rVert^2/\rho^2)$ |
| 6 | $\Omega$ | $(-p_{i,y},p_{i,x})/\rho$ | | | |

   - Report the held-out RMS of each mode coefficient, its values at the nine diagnostic gazes, its parity RMS and the remainder RMS. Do this for the rung and for R4, in both placements.
   - The basis must have rank 11 (V9). It is not orthogonal: read the centroid as $T_x+0.72K_x+1.44\Pi_x$.
2. **Tilt and offset table.** At the nine diagnostic gazes: $\boldsymbol\vartheta$, $F\boldsymbol\tau_R$, $\mathbf o$ (mm), and the rotation used.
3. **Fit report.** N1: $F$, $d$, $g_0$, the sign of $F$, both seeds and the uniqueness flag. N0: $b$ and its change from $b_{\rm L0}$.
4. **Gain over L0.** RMS$_{\rm ho}$ beside the embedded L0 value, with $G_{\rm L0}=(\mathrm{RMS}^{\rm L0}-\mathrm{RMS})/\mathrm{RMS}^{\rm L0}$. The coordinator takes $G_k$ (the gain over the previous rung) from `Record.md`.
5. **N0 checks.** The prediction check and the mode-RMS check of 3.5 item 7.

### 6.3 Validity gates (they protect the fit)

A failed gate prints only `TILT-A0 <rung>: INVALID RUN; this model has not replaced FL`. Exit codes: 4 for V1; 2 for V2 and V10; 3 for the others.

| Gate | Requirement |
|---|---|
| V1 | The selftest passes before any trace input. |
| V2 | The A00 loader gates pass; 10,201 states; splits 2,600/2,550/2,550/2,500/1. |
| V3 | Camera-inverse closure below $10^{-9}$ µm for every ring point (a MAX, kept as a validity check); positive branch eigenvalues. |
| V4 | $\lVert\mathbf c\rVert\le10^{-12}$ mm; $H_0$ and $q_0$ equal their documented values within $10^{-12}$. The round-1 scale and origin checks are removed, because they served only the gaze baselines. |
| V5, V6 | Removed in revision 7 (FL reproduction and the B3 baseline; gaze only). |
| V7 | The fit code ends without a crash or a nonfinite value outside the acceptance checks. A fit that is not accepted is a defined outcome, not a V7 failure. An accepted N1 placement has $D_H\ge0.1$ at all states and points. |
| V8 | The rung and the L0 model reproduce $\mathbf Z^0$ at $\mathbf w=\mathbf 0$ within $10^{-9}$ µm in both placements. The round-1 clause on the B1/B2 estimates is removed. |
| V9 | The mode basis has rank 11. |
| V10 | The embedded L0 values pass the cross-check of 4.2 item 1. Exit code 2. |
| V11 | Signs in every accepted placement: N0 $b<0$; N1 $F+d<0$. |
| V12 | The L0 model with the embedded $b_{\rm L0}$ reproduces the embedded $\Phi_{\rm L0}$ and the embedded held-out ring RMS, each within $10^{-12}$ relative, in both placements (revision-7 audit m10). |

### 6.4 Verdict lines (ring RMS only)

```
TILT-A0 <rung> S (concept): ring RMS held-out = <x> um; training = <y> um; floor RMS = <f> um; goal 1 um: <MET|NOT MET>
TILT-A0 <rung> P (control): ring RMS held-out = <x> um; training = <y> um; floor RMS = <f> um; goal 1 um: <MET|NOT MET>
TILT-A0 <rung>: rung gate = <PASS|FAIL>; lower held-out RMS = <P|S> (information only); this model has not replaced FL
```

- If the fit is not accepted in a placement, that line reads `... <S (concept)|P (control)>: UNAVAILABLE (fit not accepted)`. If the fit is not accepted in S, the rung gate is FAIL.
- For N0, PASS also means "a later N1 uses $R_{\rm TF}$", and FAIL means "a later N1 uses the nested $R$" (3.5 item 6). The summary file states the selected rotation in words.
- **Rule change.** This rule replaces the gaze-based verdict of revisions 4–6. The L0 verdict line in `Record.md` stays as recorded. In ring-RMS terms, L0 had held-out 156.33 µm (S) and 152.30 µm (P), and the goal was NOT MET. That is the same outcome under both rules.

## 7. Implementation plan

Each rung is implemented only after the user's permission for that rung. So there is one script edit per rung: the **N0 edit**, after the N0 permission, and the **N1 edit**, after the N1 permission.

### 7.1 Files

| Item | Content |
|---|---|
| Script | `Script\p4_tiltA0.py` only |
| Output folder | `runs\p4_tiltA0` only |
| Rung files | `summary_<rung>.txt`, `constants_<rung>.json`, `progress_<rung>.log` (N0; later N1) |
| Selftest files | `summary_selftest.txt`, `progress_selftest.log` (replaced by each selftest run) |
| Diff bases (revision-7 audit M5) | `runs\p4_tiltA0\round1\p4_tiltA0_round1.py.txt` (before the N0 edit); `runs\p4_tiltA0\round2_N0\p4_tiltA0_N0.py.txt` (before the N1 edit). luna makes them; the script never writes them. |
| Inputs (read only) | `data\p4_raytrace\p4_raytrace_5x5_101x101_12p5_A00.pkl`, `data\p4_raytrace\p4_raytrace_5x5_manifest.json` |
| Cross-check input (optional, read only) | `runs\p4_tiltA0\constants_L0.json`. A run never writes it. |

These `runs\` paths name script outputs, the diff-base copies and one optional cross-check input. No fact in this document depends on them (revision-7 audit m11). A rung run writes only its own three files.

### 7.2 Code contract

1. Before any project import, set `sys.dont_write_bytecode = True` and the single-thread environment variables (as in round 1).
2. Never call a retained `main`, `selftest`, `real_run`, `prepare_all`, `guard` or `log`. Never edit or monkeypatch a helper.
3. **The 11 retained scripts stay byte-for-byte unchanged:** `p4_linA.py`, `p4_final.py`, `p4_accom_test.py`, `p4_termwise_test.py`, `p4_a0_gazepoly.py`, `p4_a0_joint_fit.py`, `p4_a0_ninept5.py`, `p4_a0_ninept.py`, `p4_a0_data.py`, `p4_a0_gain.py` and `p4_a0_tilt_fit.py` (the import closure listed in `P4_IMPLEMENTATION.md`).
4. **Command line.**
   - N0 edit: `--selftest`; `--rung L0`; `--rung N0`.
   - N1 edit: adds `--rung N1 --tilt nested|zero-torsion`. `--tilt` is required with N1 and rejected otherwise.
   - Any other tag or option exits with code 2.
   - A re-run of `--rung L0` would replace the L0 files and needs the user's permission.
5. **Exit codes:** 0 completed; 2 data, tag, option or V10 error; 3 numerical, fit or reproduction failure (V12, `INVALID RUN`); 4 selftest failure.
6. **No line limit (Q10).** The line count is information only. Do not refactor audited code to save lines.

**N0 edit: action for every item of the round-1 script (revision-7 audit M3).** "Unchanged" means byte-for-byte unchanged unless an argument is added as stated.

| Round-1 item | Action in the N0 edit |
|---|---|
| Module docstring and notes | Change the docstring's first line to "ALTERNATIVE_MODEL.md v8: --selftest or --rung L0/N0". Keep the round-1 notes and add one line: "Round 2: inverse and gaze code removed (v8 Section 7.2)". |
| Imports | `p4_a0_gazepoly`: `accommodation_input, accommodation_states, BIN_NAMES` (drop `design`). `p4_a0_ninept5`: unchanged. `p4_accom_test`: `require, NumericalFailure` (drop `polynomial_fit`). `p4_final`: unchanged. `p4_termwise_test`: `TERMS3, ALLOWED, camera_constants` unchanged (still needed for `LINEAR`, `MASK`, `TILT`). |
| `FILES` | Add `'N0': ('summary_N0.txt', 'progress_N0.log', 'constants_N0.json')`. Keep `'L0'` and `'selftest'`. |
| `LABEL` | Replace with the label of 7.4. |
| `TURN`, `WMAX`, `ZERO`, `GRAD`, `POLE`, `DAMPING`, `REJECTIONS`, `H0`, `Q0`, `CAM`, `PLACEMENTS`, `PARITY`, `DIAG`, `DIAG_IDS`, `MODE_NAMES`, `OUT` | Unchanged. |
| `FIT_LIMIT, INVERSE_LIMIT, R4_LIMIT` | Remove `INVERSE_LIMIT`; keep the other two. |
| `ORIGIN`, `SCALE` | Remove (they served only the baselines and the V4 scale/origin check). |
| `CODES` | Remove (inverse codes). |
| `SUFFIX`, `INVALID` | `SUFFIX = '; this model has not replaced FL'`. `INVALID` becomes a function of the rung tag: `f'TILT-A0 {rung}: INVALID RUN' + SUFFIX`. |
| `LINEAR`, `TILT`, `tilt()`, `L0` dict | Unchanged. |
| `MASK` and the `B1` loop | Keep `MASK`; set it from the six names of `ALLOWED` (`a_x`, `c30`, `c12`, `a_y`, `c21`, `c03`) without values. Remove `B1` and the FL intercepts. |
| Rung table (new) | `RUNGS = {'L0': (L0, 'nested'), 'N0': (L0, 'zero-torsion')}`. |
| Embedded L0 values (new) | The constants of 1.4 (`b_mm`, `Phi_mm2`, held-out RMS in mm, per placement) and the N0 prediction values 150.28 and 154.36 µm (2 decimals; used only by the recorded check). |
| `options` | `--rung` choices `L0`, `N0`. |
| `guard`, `encode`, `camera`, `sensor`, `complex_jac`, `factor`, `solve`, `homography`, `r4`, `floor`, `mode_basis`, `decompose`, `rms`, `gate` | Unchanged. |
| `rotation(w)` | Add the argument `kind='nested'`. `'zero-torsion'` returns $R_{\rm TF}$ built from the third column of the nested $R$ (2.2 item 4). |
| `transform`, `forward` | Add the argument `kind='nested'` and pass it through to `rotation`. |
| `fit` | Add the argument `kind`. Otherwise unchanged for one value. |
| `mean_gain`, `inverse`, `gaze_scores`, `gaze_delta`, `baselines` | Remove. |
| `mode_table` | Return `RMS_um`, `diagnostic_um`, the parity RMS and `remainder_RMS_um` only (remove `MAX_um`, `remainder_MAX_um`; M4). |
| `ring_scores` | Return `states` and `RMS` only (remove `MAX`, `P95_state_MAX`; M4). |
| `distribution` | Return `count` and `RMS` only (it now serves only the R4 step counts; M4). |
| `verdict(fits, results, b2, invalid=0)` | New signature `verdict(rung, fits, results, gate_pass, invalid=0)`. It prints the lines of 6.4. Update every call to the new signature: the call in `run` and the two calls in `main` (the initial value and the exception path). Pass the rung tag to `INVALID` everywhere, including the early error path in `main` and the selftest-only path. |
| `start` (new) | The embedded values and the optional cross-check (V10, 4.2 item 1). |
| `run` | Change these parts:<br>• Check V10 before loading.<br>• Remove the baseline block (B1–B3, V5, V6, gaze scores, `b1`, `b2`) and `start = g_B...`. The N0 start is $b_{\rm L0}$.<br>• V4: drop the scale/origin part, so the `origin`, `m` and `scale` lines go.<br>• `report['known']`: remove `origin_mm` and `scales_mm`; add the rotation kind.<br>• V8: check the rung and the L0 model; remove the B1/B2 clause.<br>• Add V12 (L0 model: $\Phi$ on training and the held-out RMS).<br>• Fit N0; then R4 and the floor; the mode tables (rung and R4); the ring RMS pools; the N0 gate and checks; the tilt table; the fit and gain reports.<br>• Remove every inverse and gaze-scoring line. |
| `selftests` | As 7.3. The round-1 loop that mixed ST3 (recovery), ST4 (inverse) and ST5 (R4) is split. Its ST4 part is removed. |
| `test_verdict` | Rewrite for 6.4 (7.3 ST9). |
| `main` | Change these parts:<br>• File names by rung.<br>• `report` with the rung tag, the rotation, the embedded values, the cross-check result and the N0 checks.<br>• `settings = dict(limits=[FIT_LIMIT, R4_LIMIT], damping, rejections, gradient_limit, condition_limit, D_min, ring_goal_um=1.)`.<br>• `counts = dict(fitted={rung: count}, R4_per_state=8, known=dict(reference=16, camera_P=5, camera_S=0, wmax=1))`.<br>• Remove `k` and the "arcmin-equivalent" text: the summary prints µm only.<br>• Exit map `{'V1': 4, 'V2': 2, 'V10': 2}`. |

**N1 edit (only after the N1 permission).**
- `FILES` gains N1. `options` gains `--rung N1` and `--tilt`.
- `RUNGS` gains N1, with the names $F$ and $d$ and seeds A and B (4.2).
- `forward` for N1: `transform(z, w, F, 1/F, kind)` plus $d\,\mathbf a_{xy}$ (H7).
- `fit` follows the rung's value names, so it is no longer limited to one value `b`:
  - a start vector from the seeds;
  - an evaluate mapping from the parameter columns to $(F,d)$;
  - fitted values keyed by name (`F_mm`, `d_mm`) in place of `b_mm`;
  - the smallest right singular vector keyed by name;
  - the 2×2 correlation matrix from the scaled SVD, in place of `[[1.]]`.
- `fit` also runs both seeds and sets the uniqueness flag. The acceptance uses `joint.scaled_svd` on the final Jacobian, as in round 1 (4.3).
- Add the N1 gate, the offset table, the identifiability report and the N1 parts of 7.3.

### 7.3 Selftest (synthetic only; real camera constants; no trace input)

| Case | Check |
|---|---|
| ST1 maps | **N0 edit:** the round-1 ST1 checks stay (identity; $\kappa b=1$ centre; nested mirror; Cam; complex-step against central differences for $b$, $\kappa$, $\mathbf w$). Add for $R_{\rm TF}$: $R_{\rm TF}\mathbf e_Z=\mathbf a$ ($\le10^{-15}$); $R_{\rm TF}^TR_{\rm TF}=I$ ($\le10^{-14}$; revision-7 audit m9); $R_{\rm TF}(\mathbf 0)=I$ bit-exactly; symmetric upper-left block ($\le10^{-15}$); mirror ($\le10^{-13}$ mm). **N1 edit:** H1 ($\le10^{-15}$ mm); H2 ($\le10^{-12}$ mm); H7 ($\le10^{-12}$ mm); H3 for both rotations ($\le10^{-12}$); H6 for $H+\mathbf o$; complex-step derivatives for $F$ and $d$ ($\le10^{-6}$ relative). |
| ST2 rungs | The round-1 L0 tie check. Counts L0 1 and N0 1 (N1 2 in the N1 edit). Zero-gaze identity for L0 and N0 in P and S. **Reference (m9):** a frozen copy of the round-1 `rotation` and `transform` inside the selftest. The edited `transform(..., kind='nested')` must equal it bit-exactly on 50 random gazes at the eight points. |
| ST3 fit recovery | Synthetic rings on a 21×21 gaze grid through the real Cam, in P and S. L0 and N0 recover $b$ within $10^{-8}$ relative, with $\Phi\le10^{-20}$ mm² and all gates passing. **N1 edit:** N1 recovers $(F,d)=(-14.3,-17.7)$ mm from seeds A and B, for both tilts, within $10^{-8}$ relative; V11 holds; the two seeds agree. |
| ST4, ST4b, ST7 | Removed in revision 7 (inverse and baselines). |
| ST5 R4 | Unchanged: random near-identity homographies recovered within $10^{-10}$ mm; the floor takes the lower per-state sum of squares. |
| ST6 modes | Unchanged: rank 11; known coefficients within $10^{-12}$; zero remainder in span. |
| ST8 placement | S equals P when Cam is the identity, for L0 and N0 (N1 in the N1 edit) ($\le10^{-15}$ mm). |
| ST9 verdict and files | The test values are exactly representable in binary, and the comparisons use no tolerance (revision-7 audit m7):<br>• Goal: RMS 1.0 µm gives NOT MET; 0.75 µm gives MET.<br>• N0 gate: (b) with S RMS equal to the L0 value gives FAIL, and the L0 value minus 0.25 µm gives PASS; (c) $\Omega$ RMS 1.0 µm gives FAIL, and 0.75 µm gives PASS; an unaccepted S fit gives FAIL.<br>• Prediction check, with a test prediction of 150.25 µm: 150.75 µm is inside (difference exactly 0.5), and 151.0 µm is outside. An unaccepted P fit gives "P prediction check: UNAVAILABLE".<br>• **N1 edit:** N1 gate: 25.0 µm PASS and 25.25 µm FAIL ($R_{\rm TF}$); 40.0 µm PASS (nested); a value below the band reports "better than predicted".<br>• UNAVAILABLE lines. A tie in held-out RMS gives P. The `INVALID RUN` path works.<br>• The third verdict line and the `INVALID RUN` line end with "this model has not replaced FL".<br>• Tags L0 and N0 are accepted. N1 and `--tilt` give exit code 2 before the N1 edit. Unknown tags give exit code 2.<br>• A cross-check mismatch on a synthetic record in memory gives exit code 2. A V12 mismatch gives exit code 3. |

### 7.4 Output content

- **Label:** "noise-free design traces; A = 0 D only; eight ring points only; ground-truth gaze used as a known input; development data, not fresh validation".
- **`summary_<rung>.txt`:**
  - the label, rung tag, rotation (and the tilt option for N1), script SHA-256, the embedded values and the cross-check result, and the settings;
  - the validity gates;
  - the fitted values with their fit records, and the known data;
  - the tilt (and offset) table;
  - the ring RMS for training, held-out and the diagnostic pools, in both placements (RMS only);
  - the floor RMS and the goal;
  - the rung gate (for N0 with the selected rotation in words), the band or the N0 checks;
  - the gain over L0, the identifiability report, the mode tables (rung and R4) and the verdict lines.
- **`constants_<rung>.json`:** the same content at full precision, serialized with `plain` and `allow_nan=False`.
- **`progress_<rung>.log`:** UTC-timestamped lines for the selftest, the start values, loading, each fit, R4, scoring and the terminal status (for the heartbeat).
- No per-state arrays, maps, plots or NPZ files.

### 7.5 Order of work (roles and monitoring as in `CLAUDE.md`)

- The coordinator only delegates, tracks status and reports.
- The auditor (advisor tools) plans and audits.
- gpt-6.2-sol (xhigh) only edits; it never runs code.
- gpt-6-luna (low) runs, reads, hashes and copies.
- Haiku 5.5 is used only after a sandbox failure.
- **Monitoring:** dispatch every Codex role in the background. Every 5 minutes read the job log (not the agent `.output` file), match only timestamped lines, and write one status line to `runs\subagent_status.log`. During a run, also check `progress_<rung>.log`.

**Cycle N0.** No implementation, dispatch or run happens before the permission of step 2.

1. **Auditor:** amendment audit of revision 8. Acceptance: `PLAN READY`.
2. **Coordinator → user:** show the audited design and ask for the explicit permission to implement and run N0 (Q12). **Wait.**
3. **luna/low (`--write`):**
   - (a) Record 15 SHA-256 values: the 11 retained scripts (7.2 item 3), the A00 shard, the manifest, the round-1 `p4_tiltA0.py` and `constants_L0.json`.
   - (b) Copy `Script\p4_tiltA0.py` to `runs\p4_tiltA0\round1\p4_tiltA0_round1.py.txt`. Check that its SHA-256 equals `5c5f4c61734fb95e8efac86db623cae7804c3b658af796dd8ffca355b7f24521`. This copy is the diff base.
   - The user may also commit the round-1 script and the L0 record. This is not required.
4. **sol/xhigh:** the N0 edit (7.2). Report the line count as information.
5. **Auditor:** static audit against the diff base. Check every row of the N0 change table, the removed gaze and inverse code, and that no other behaviour changed. Acceptance: `READY TO RUN`.
6. **Codex review (required):** `/codex:review --background` on the edit against the diff base. Report it only when its completion notification arrives. The auditor judges the findings before step 7.
7. **luna:** `--selftest`. Acceptance: exit code 0, PASS, no trace input.
8. **Auditor:** selftest audit.
9. **luna:** `--rung N0`. Capture the exit code and hash all inputs again; `constants_L0.json` must be unchanged.
10. **Auditor: N0 results audit.**
    - The validity gates.
    - The N0 rung gate and the rotation it selects (3.5 item 6).
    - The recorded prediction check (±0.5 µm of 154.36 / 150.28 µm) and the mode-RMS check (3.5 item 7).
    - The diagnostics.
11. **sol:** append the N0 record to `Record.md`, with no `runs\` path dependency. It holds the ring RMS, the gate, the selected rotation, the checks and the diagnostics. Add two dated notes:
    - (a) after L0 the metric changed to ring RMS only;
    - (b) the L0 line "the ladder points to L1, which adds the keystone term kappa" is superseded.
    Update `Manifest.md`. The auditor checks the record.
12. **Coordinator → user:** show the N0 result:
    - training and held-out ring RMS in S and P;
    - the floor RMS;
    - the gate and the selected rotation;
    - the prediction check;
    - the mode RMS against the prediction.
    **Wait.** N1 needs a new, explicit permission.

**Cycle N1.** Only after the user's explicit N1 permission, given after step 12.

13. **luna/low (`--write`; revision-7 audit m12, M5):**
    - Record the 15 SHA-256 values of step 3, with the N0 script in place of the round-1 script, plus `constants_N0.json`.
    - Copy the N0 script to `runs\p4_tiltA0\round2_N0\p4_tiltA0_N0.py.txt` and record its SHA-256. This copy is the diff base.
14. **sol:** the N1 edit.
15. **Auditor:** static audit against the N0 copy.
16. **Codex review (required).**
17. **luna:** `--selftest`.
18. **Auditor:** selftest audit.
19. **luna:** `--rung N1 --tilt <rotation selected by N0>`. Hash all inputs again.
20. **Auditor: N1 results audit.**
    - The validity gates.
    - The N1 rung gate (S held-out RMS ≤ 25 µm with $R_{\rm TF}$, or ≤ 40 µm with the nested $R$).
    - The band report ("inside" or "better than predicted").
    - The diagnostic checks of 3.8, reported as met or not met (a miss is a finding): $F$ in −10 to −14.5 mm with $F<0$; $|\mathrm{corr}(F,d)|$ in 0.99–0.9999; scaled condition 20–300; $M$, $S_+$, $S_\times$ ≤ 5 µm RMS in P; $\Omega$ < 1 µm with $R_{\rm TF}$; P ≤ S.
21. **sol:** append the N1 record to `Record.md`, with no `runs\` path dependency (m11). The auditor checks it.
22. **Coordinator → user:** show the N1 result (as step 12). **Wait.**

**Later rungs.** The same cycle, each after its own audited amendment (with its pre-registered band) and its own explicit permission.

**Failure handling.** A failed validity gate or an audit defect stops the cycle. The auditor diagnoses it, each change becomes an audited amendment, and no gate is relaxed. A failed rung gate is a recorded result, and the user decides the next step.

### 7.6 Dispatch commands

| Role | Command |
|---|---|
| Plan, static, selftest, results and document audits | Auditor: advisor tools |
| Edits (sol never runs code) | `/codex:rescue --background --fresh --write --model gpt-6.2-sol --effort xhigh <task>` |
| Hashes (read only) | `/codex:rescue --background --fresh --model gpt-6-luna --effort low <task>` |
| Copies, runs (write `runs\p4_tiltA0`) | `/codex:rescue --background --fresh --write --model gpt-6-luna --effort low <task>` |
| Review (required, steps 6 and 16) | `/codex:review --background` |
| Sandbox failure only | Haiku 5.5, build/run only |

Use `--resume` only to continue the same task. Run from the repository root, each command only after the permission for its rung:

```powershell
& 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe' .\Script\p4_tiltA0.py --selftest
& 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe' .\Script\p4_tiltA0.py --rung N0
& 'C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe' .\Script\p4_tiltA0.py --rung N1 --tilt zero-torsion
```

The last line shows the zero-torsion case. Use `--tilt nested` if N0 selects it. The L0 run took about 6 s from loading to the terminal line [Empirical].

## 8. Risks

### 8.1 Diagnostic signatures and the term they suggest

| Signature (held-out modes of the last rung) | Meaning | Suggested next term (needs permission) |
|---|---|---|
| $\Omega$ odd × odd, equal to the model roll | The nested tilt rolls; the traces do not | N0 |
| $M\propto\lVert\mathbf u\rVert^2$; $S_+$/$S_\times$ in the $\sec^2/\sec$ pattern; $K$ odd | Projective tilt about the projection centre | N1 |
| Centroid residual odd and cubic | Curvature of the offset (in S also the camera centre shift) | N2 |
| Centroid residual at the diagonals differs from the axes | Axis and cross curvature differ | N2b |
| Along-tilt even residual > R4 + 1 µm | Tangential magnification | N3a |
| Across-tilt even residual > R4 + 1 µm | Sagittal magnification | N3b |
| At the R4 floor; $B$, $\Pi$ and the remainder dominate | Decentred radial law | N4 |
| A $\sec^2/\sec$ mismatch after N3b | The tilt per degree is not 1 | Check: free tilt gain |
| S close to P | The camera effect is absorbed | The user's premise is acceptable |

### 8.2 Other risks

1. **Keystone against translation.** The keystone wants $F\approx-14.3$ mm, and the L0 corner-minus-axis centroid wants about −8.4 mm. So N1 compromises. N2/N2b must free the curvature before $F$ can be read as the keystone value [Derived, approximate].
2. **$F$–$d$ correlation** (about 0.999). This is harmless on noise-free traces. With noise, $F$ would rest on the keystone only [Hypothesis].
3. **Effective optics.** $H$ is an effective projective tilt (3.1 item 5). $F$ and $d$ are not eye distances.
4. **Cubic tilt against cubic offset.** They are nearly degenerate, so all curvature goes into the offset.
5. **N4 against the keystone.** A decentred radial law gives $2K+\Pi$; only $\Pi$ separates it. It could bias $F$ by about 3 % [Hypothesis].
6. **The rotation rule.** If N0 fails, a later N1 uses the nested $R$. Then $\Omega$ stays as a floor through N3b: about 24 µm RMS per point at L0, and about 25–26.5 µm with $H$ (3.8 item 4).
7. **The 1 µm goal** needs a non-homography term (3.8 item 7).
8. **Single tilt with fixed sources (Q3).** The illumination direction relative to the eye changes with gaze. Expect a residual from it [Hypothesis].
9. **Scope.** A = 0 only; noise-free traces; interpolation only; no field holdout (Q6).
10. **Script changes between rungs.** The diff bases, the hashes, V10 and V12 protect the L0 path and the inputs.
11. **P against S.** The two cannot be told apart until the ring RMS is below about 10 µm. Report both.
12. **Ring RMS only.** A small ring RMS does not prove that the later reverse transform gives a small gaze error [Hypothesis]. That is a later task.

## 9. Open questions for the user

1. **Q1–Q6.** Answered and still valid:
   - Q1: the gaze sets the tilt and the offset.
   - Q2: zero tilt at zero gaze; both placements are kept.
   - Q3: one viewing tilt with fixed sources.
   - Q4: replaced by the ring-RMS rule.
   - Q5: no FL value is used now.
   - Q6: the eight ring points only.
2. **Q7, extensions after N4.** [Deferred.] Options: a free tilt gain; the two-stage illumination tilt; a general gaze-dependent homography; a magnification law not tied to the tilt.
3. **Q8, hardware and accommodation.** [Deferred.] Lateral pivot offsets for hardware (+2)? For A > 0, scale the reference and keep the law?
4. **Q9, stop rule (3.7).** [Deferred.]
5. **Q10, line limit.** Answered: no limit.
6. **Q11, inverse amendment.** Withdrawn: the inverse was removed (ring RMS only).
7. **Q12, permission for N0.** [Open.] Do you permit the implementation and the run of N0 only, as in 3.5 and 7.5 steps 3–12? N1 needs a separate permission after you have seen the N0 result.

## Appendix A. Sign and unit checks

1. **Units.** $F$, $\mathbf z$ and the ray $(z_x,z_y,F)$ are in mm, so $H$ is in mm. $D_H$ is dimensionless. $\mathbf q$ is in mm⁻¹. $\mu_\parallel$ and $\mu_\perp$ are in rad⁻² and $s_\theta$ is in rad², so $\Lambda$ is dimensionless.
2. **Direction of motion.** For $w_x>0$: $\beta>0$ and $\tau_{R,x}>0$. With $F<0$, $H(\mathbf 0)_x<0$, and with $d<0$, $o_x=d\sin\beta<0$. So the ring moves to $-x$, as in L0 ($b<0$) [Derived].
3. **Linear part on an axis.** $R=R_y(\theta)$ gives $R_{xy,xy}-\boldsymbol\tau_R(R_{31},R_{32})=\mathrm{diag}(\sec\theta,1)$. Divided by $R_{33}=\cos\theta$, this is $\mathrm{diag}(\sec^2\theta,\sec\theta)$ [Derived].
4. **Numbers of 3.8 item 1.**
   - Axis: $(\sec^2\theta_0-\cos\theta_0)\rho=0.072854\times2513.78=183.1$ µm, and $(\sec\theta_0-1)\rho=61.0$ µm. So $M=122.1$ and $S_+=61.05$ µm (122.3 and 61.2 µm with the camera factor of about 1.002).
   - Corner: $M=247.2$ µm (247.9 µm with the camera factor) and $S_\times=123.7$ µm.
5. **Keystone.** On an axis $\mathbf q=(-\tan\theta/F,0)$, so the $K_x$ coefficient is about $\tan\theta\sec^2\theta\,\rho^2/F<0$ for $F<0$. The traces have $K_x=-102.93$ µm at (12.5, 0). The keystone mean on an axis is $(C_0/8)\tan\theta\sec^2\theta/F$, which adds to the motion to $-x$.
6. **Centroid.**
   - Expansion: $\tan\theta\sec^2\theta=\theta+\tfrac43\theta^3$, $\tan\theta=\theta+\tfrac13\theta^3$, $\sin\theta=\theta-\tfrac16\theta^3$. So $\bar x=g_0\theta+(F/3-d/6+\tfrac43C_0/(8F))\theta^3+\dots$
   - Corner-minus-axis: the $d$ term cancels between the corner and the axis, so the difference is $F\tan\theta_0(\sec\theta_0-1)+(1.136402-1.057495)/F$. With −0.05440 mm, $F^2+10.1062F+14.6588=0$, so $F=-8.351$ or $-1.755$ mm [Derived].
7. **$R_{\rm TF}$.** $R_{\rm TF}\mathbf e_Z=\mathbf a$. Its third row is $(-a_x,-a_y,a_z)$, so $\mathbf q=-\boldsymbol\tau_R/F$. Its upper-left block is $I-\mathbf a_{xy}\mathbf a_{xy}^T/(1+a_z)$, which is symmetric [Derived].
   - At a corner, $a_x=\sin\theta_0$ and $a_y=\sin\theta_0\cos\theta_0$. So the diagonal is 0.976015 / 0.977139 and the off-diagonal is −0.023416. The nested $R$ has 0.976296 on the diagonal, and its symmetric off-diagonal is −0.023423.
   - The model change is $\Delta M=+0.706$ µm and $\Delta S_+=-1.413$ µm.
8. **Mirror.** $P(\mathbf z,-F)^T=(\mathbf z,F)^T$ and $R(-\boldsymbol\vartheta)=PRP$, so $H_{-F,-\boldsymbol\vartheta}=H_{F,\boldsymbol\vartheta}$. Also $\mathbf a(-\boldsymbol\vartheta)=(-a_x,-a_y,a_z)$, so $(-d)\mathbf a_{xy}(-\boldsymbol\vartheta)=d\,\mathbf a_{xy}$. For $R_{\rm TF}$, $\mathbf v\to-\mathbf v$ gives $PR_{\rm TF}P$ [Derived].
9. **Roll.** The nested $J$ at the corner has $J_{12}=0.051565$, so the roll is 0.025783, which is 64.8 µm over $\rho$ (65.0 µm with the camera factor). L0's roll is 58.88 µm (59.06 µm) [Derived; Empirical].
10. **Camera numbers.** $t=|b|\sin\theta_0=6.866$ mm. $(3\kappa_1t^2+5\kappa_2t^4)\rho=5.70$ µm, or 5.56 µm after the $\cos\theta_0$ foreshortening. $(\kappa_1t^2+\kappa_2t^4)\rho=1.91$ µm. L0 S − P: 5.53 and 1.90 µm [Derived; Empirical].
11. **N0 prediction [Derived].**
    - The $\Omega$ basis vector has $\sum_i\lVert\cdot\rVert^2=4+8c_r^2/\rho^2=11.5120$, that is 1.4390 per point. It is orthogonal to the other ten modes and to the remainder.
    - First order: P $\sqrt{152.29922^2-1.4390\times20.047348^2}=150.39$ µm; S $\sqrt{156.32637^2-1.4390\times20.011752^2}=154.47$ µm.
    - Second order: the $\Delta M$ cross term is about $-2\times1.4390\times\overline{M_{\rm L0}\Delta M}/(2\,\mathrm{RMS})\approx-0.11$ µm, with $M_{\rm L0}\approx126\lVert\mathbf u\rVert^2$ and $\Delta M\approx0.706\,u_x^2u_y^2$. So the values are 150.28 µm (P) and 154.36 µm (S).

## Appendix B. Fitted values and known data at A = 0

Fitted values are found by the fit. Known data are measured or fixed before the fit. The two kinds are never added.

| Model | Fitted values | Count | Fitted on |
|---|---|---:|---|
| L0 (done) | $b$ | 1 | training (2,600 states; 41,600 residuals) |
| N0 (proposed) | $b$ | 1 | training |
| N1 (proposed) | $F,d$ | 2 | training |
| N2 | $F,d,e_o$ | 3 | training |
| N2b | $F,d,e_{oa},e_{oc}$ | 4 | training |
| N3a | the N2b values and $\mu_\parallel$ | 5 | training |
| N3b | the N3a values and $\mu_\perp$ | 6 | training |
| N4 | the N3b values and $\lambda$ | 7 | training |
| R4 (diagnostic floor) | homography | 8 per state | each state |

| Known data (not fitted) | P | S |
|---|---:|---:|
| Reference ring $\mathbf Z^0$ (8 points × 2) | 16 | 16 |
| Camera $F_{\rm cam}$, $K_1$, $K_2$, $\mathbf c$ | 5 | 0 |
| Gaze (known input); $w_{\max}$; tilt = gaze (12.5 deg per unit $u$) | known | known |
| Rotation choice (nested or zero-torsion) | structural, set by the N0 gate | same |
| Structural zeros (other tilt positions; offset constants); $\mu_\perp=0$ in N3a | fixed | fixed |
| Embedded L0 values ($b_{\rm L0}$, $\Phi_{\rm L0}$, held-out RMS) and the N1 seeds | start and check values only | same |
| $H_0$, $q_0$ | loader check (N4: part of the known radial law) | same |

## Appendix C. Changes

### C.1 Revision 8 (audit of revision 7; coordinator decisions)

| Finding | Action |
|---|---|
| M1 | The N0 gate is now the rotation rule. It selects $R_{\rm TF}$ if the S fit is accepted, the S held-out RMS is below L0's, and the $\Omega$ RMS (S) is below 1 µm; otherwise it selects nested, and the record states it. The ±0.5 µm band is a recorded prediction check only, with the corrected values 150.28 / 154.36 µm. The P check reads "UNAVAILABLE" if the P fit is not accepted. A mode-RMS check is added (3.5 items 4–7). |
| M2 | One N1 rule: S held-out RMS ≤ 25 µm ($R_{\rm TF}$) or ≤ 40 µm (nested). The bands are labelled [Hypothesis], and the gate is the upper edge of the band. A value below the band is reported as "better than predicted". The nested predictions are 28–31 µm (P) and 29–34 µm (S). 8.2 item 6 now reads about 24 µm at L0 and 25–26.5 µm with $H$. |
| M3 | Complete N0 change table with one action per round-1 item (7.2): the imports (`TERMS3`, `ALLOWED` kept; `design`, `polynomial_fit` dropped), `MASK` without `B1`, `TILT`, `tilt()` and `L0` unchanged, `k` and the arcmin text removed in `main`, the V8 B1/B2 clause removed, the V4 scale/origin checks removed, the settings and counts rewritten, the new `verdict` signature, the start from the embedded $b_{\rm L0}$, ST3 split from the old ST4, the `INVALID`/`SUFFIX` text, and V10 → exit 2. |
| M4 | `ring_scores`, `mode_table` and `distribution` return RMS only. The V3 closure MAX stays as a validity check (6.1 item 3). |
| M5 | Before each edit, luna copies the current script into `runs\p4_tiltA0\round1\` (N0) or `round2_N0\` (N1) and checks or records its SHA-256. These copies are the diff bases of the static audit and the Codex review. Committing the script is optional. |
| m1 | P held-out RMS at the JSON precision: 0.15229922014728164 mm. |
| m2 | Second-order N0 prediction and the corrected claim about the other modes (3.5 item 4; Appendix A items 7 and 11). |
| m3 | Cross-references corrected (0 items 10 and 12; A13; 3.1 item 3). |
| m4 | $g_0$ is the zero-gaze gain, $G_k$ the gain over the previous rung, and $G_{\rm L0}$ the gain over L0. |
| m5 | $m_{\min}$ deleted. $\Lambda$ is placed in the N3 form (3.6 note 3). "At most one new fitted value per rung". |
| m6 | The N1 seeds come from the L0 ring record only ($F_A=-14.3$ from $K_x$, $F_B=-8.35$ from the corner-minus-axis centroid, $d=b_{\rm L0}-C_0/(8F)-F$). The FL-based centroid route and the FL constants are removed. $b_0$ is no longer embedded. |
| m7 | ST9 uses exactly representable test values with no tolerance. The embedded constants are stated (7.2). |
| m8 | Iterations by `solve`/`factor`, unchanged. Acceptance by `joint.scaled_svd` on the final Jacobian (4.3). |
| m9 | $R_{\rm TF}$ orthogonality to $10^{-14}$. The ST2 reference is a frozen copy of the round-1 `rotation`/`transform`. |
| m10 | V12 also reproduces the held-out ring RMS. |
| m11 | 7.1 now states that no fact depends on the `runs\` paths. Step 21 has the "no `runs\` path dependency" clause. The 11 retained scripts are named (7.2 item 3). |
| m12 | Pre-edit hash and copy step before the N1 edit (7.5 step 13). |
| m13 | Q11 is "withdrawn" everywhere. 3.8 item 3 is split into short sentences. The round-1 selftest result is recorded in `Record.md` (1.4). |
| Not applied | None. |

### C.2 Revision 7 (summary)

1. **Ring RMS only:** no inverse, no gaze gates, no $k$, no B1–B3, no V5/V6, no MAX/P95 metrics; RMS gates and RMS verdict lines.
2. **Permission rule:** a per-rung cycle with show-and-wait; separate N0 and N1 edits.
3. **No line limit.**
4. **The revision-6 audit findings P1–P5, M1, m1 and m3–m14 were applied.** M2, m2 and m8–m10 became moot with the inverse.

**Unchanged in revisions 7 and 8:** the scope (A = 0, shard A00, eight ring points), the data split, the R4 method, the mode basis (diagnostics only), the fit solver, the relation to FL and the role rules of `CLAUDE.md`.
