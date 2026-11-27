---
title: "Head pose and its time series: a comparison of numerical methods"
subtitle: "Numerical Methods for Scientific Computing, LM-18, 2026/27"
---

<!--
OUTLINE, 2026-11-27. Every section below lists: the message (one sentence), what it contains, its figures and tables,
where the material is (diary entries, results/<step>/report.json), and what it must not claim. Prose replaces the notes
section by section. Markdown with LaTeX math; PDF with pandoc. Target: about 30 pages of main text, appendices apart.

Rules carried over from the diary:
- each comparison follows: problem, methods (cost, assumptions), prediction, experiment, results (a figure and a table), verdict, gaps;
- numbers come from results/*/report.json, never retyped from memory; claims keep their hedges ("hypothesis", "in this setting");
- predictions are quoted as written before the experiment, with the disclosures where something was seen earlier.
-->

# Abstract

<!-- 150 words. Two projects on one pipeline: pose of a head from 2D landmarks (nonlinear least squares), then the
time series of its angles. ~40 methods compared under equal conditions on synthetic problems with known truth, then
on real data without truth. Three findings to name: (1) a result where the expected winner lost (e.g. A4 basin, B3
linear interpolation); (2) what transferred to real data and what did not (A8); (3) the review process found and
corrected real errors. -->

# 1. Introduction

<!-- Message: the application motivates the problems; the subject is the comparison of methods.
- The proposal (driver attention) and what the data allow: Sigillum is privacy in front of a screen, with features only
  (no landmarks, no video, EMA-filtered angles). State the gap between the two; the report does not validate a driving system.
- Pipeline figure: report/figures/pipeline.png (tools/pipeline_figure.py).
- Project A on single frames, Project B on the series: disjoint parts of the syllabus.
- Reading guide: synthetic first (truth known), real data last (A8, B7, B8: agreement, not accuracy).
Sources: proposta_progetti_NMSC.md sections 1-3; DIARY first entries (scope, BIWI not available). -->

# 2. How the work was done

<!-- Message: the method of work is part of the result; it is what lets a reader trust a verdict.
- Predictions written in the diary before each experiment (DIARY "design and predictions" entries); A2 is the exception,
  marked predicted_in_advance = false.
- Verdicts in code: each claim is a sentence, its numbers and a boolean check (report.py); a claim that stops holding
  fails the run. Its limit, from the final review: the check is written by the author and does not prove the sentence.
- Equal conditions: same problems, starts, tolerances, stopping rules; hyperparameters tuned on separate problems (A4_tune).
- Methods written from scratch; libraries (LAPACK, SciPy, OpenCV) as references only.
- Tests: identity tests, analytic checks, and mutation testing (98 known mutations, random AST mutations, 22 by the final
  reviewer): what it measures, and that it found weak spots.
- Independent reviews: three on A, one on B1-B4, one final; each found real errors. Summarized in Appendix A.
Sources: CLAUDE.md rules; DIARY entries on reviews and mutation testing; tools/mutations.py. -->

# 3. Data

<!-- Message: three sources, with different kinds of truth.
- Synthetic (main): canonical MediaPipe face (468 points, rigid subsets of 6, 30, 100), poses, noise and outlier models
  (A); head-motion signals with dt and gaps drawn from Sigillum statistics, copula of dt and gaps (B).
- Sigillum (B1, B7): 97 sessions, 3 subjects, scenario labels, EMA-filtered yaw and pitch; pitfalls (EMA inversion,
  placeholders, non-random missing frames). Table: B1 "Frames without head, by scenario".
- Own recordings (A8, B8): Mac webcam, 2 people, 3 takes each, guided protocol with voice; calibration with a printed
  chessboard; exclusions in notes.json. Consent; videos never leave the computer.
Figure: B1 "Frame intervals and gaps". Must not claim: that 3 + 2 people are a population. -->

# 4. Project A: head pose from landmarks

**The problem.** A face model gives $n$ points $X_i \in \mathbb{R}^3$ (centimetres) and a frame gives their images
$u_i \in \mathbb{R}^2$ (pixels). The pose $\theta = (\omega, t)$ is a rotation vector $\omega$ and a translation $t$. With the
rotation $R(\omega)$ of Rodrigues' formula and the intrinsic matrix $K$,
$$
\hat u_i(\theta) = \pi\big(K\,(R(\omega) X_i + t)\big), \qquad \pi(x, y, z) = (x/z,\; y/z),
$$
and the pose minimizes $F(\theta) = \tfrac12 \lVert r(\theta) \rVert^2$ with $r = (\hat u_i - u_i)_{i=1..n} \in \mathbb{R}^{2n}$:
a nonlinear least squares problem in six unknowns, solved once per frame. Its Jacobian $J = \partial r / \partial \theta$ is
computed analytically. The derivative of $R(\omega)$ with respect to $\omega$ uses the right Jacobian of the rotation group,
$\partial (R X) / \partial \omega = -R\,[X]_\times J_r(\omega)$, with $[\cdot]_\times$ the cross-product matrix.

Two properties of $J$ recur throughout Project A. First, its columns have different units: rotation in radians against
translation in centimetres. Raw condition numbers $\kappa(J)$ therefore mix geometry with units. Every $\kappa$ used to judge a
pose is taken after scaling the columns of $J$ to unit norm, which is the scaled $\kappa$. Second, a pose can be hard for two separate
reasons: an ill-conditioned geometry (few or nearly collinear points) and a large residual (noise, outliers, a wrong face). The steps
below separate the two.

**Synthetic data.** The face is the MediaPipe canonical model (468 vertices), rotated by $\mathrm{diag}(1,-1,-1)$ so that
$\omega = 0$ is a frontal face. Only rigid points are used (no eyelids, brows or jaw), in nested sets of 6, 30 and 100 chosen by
farthest-point sampling. The camera is 640×480 with a 600 px focal length. Poses span yaw ±90, pitch ±40 and roll ±30 degrees at 40 to
100 cm. Noise is 0 to 4 px; outliers (0 to 50%) are scattered, or clustered as a hand would move nearby points together.

## 4.1 A1. The model and its Jacobian

**Problem.** Every solver in A3 to A7 relies on $J$, so an error there would corrupt every comparison silently.

**Method and check.** The analytic $J$ is compared with forward and central differences over 200 random poses and a range of
steps $h$. Two expressions in Rodrigues' formula cancel badly for small angles: $(1-\cos t)/t^2$ is computed in half-angle form
and $(t - \sin t)/t^3$ by a Taylor series for $t < 0.3$. Rotation and projection are also compared with OpenCV.

**Result.** The difference falls with slope 1.000 for forward and 2.000 for central differences, down to a floor set by rounding.
The best median difference is $3.5\times10^{-8}$ at $h = 5.6\times10^{-8}$ (forward) and $6.5\times10^{-11}$ at $h = 10^{-5}$ (central).
These match the textbook optima: $h \approx \sqrt{\varepsilon}$ with error $O(\sqrt{\varepsilon})$ for forward differences, and
$h \approx \varepsilon^{1/3}$ with error $O(\varepsilon^{2/3})$ for central ones (Figure 4.1). The analytic Jacobian is right to the
accuracy that finite differences can show.

![Analytic Jacobian against finite differences: median difference over 200 poses against the step h.](../results/A1/jacobian_check.png)

This step compares no methods. It is where the project meets truncation and rounding error in their simplest form.

## 4.2 A2. A linear start: DLT with and without Hartley normalization

**Problem.** Nonlinear solvers need a starting pose. The direct linear transform (DLT) gives one without any start: it writes the
projection as $u \sim M X$ with an unknown $3\times4$ matrix $M$ and takes the right singular vector of the smallest singular value
of a $2n \times 12$ matrix $A$. The pose then follows from $M$ (rotation by orthogonal projection, sign by positive depth).

**Methods.** Four variants of $A$: raw pixels; pixels with Hartley's normalization (points shifted to their centroid and scaled to
mean distance $\sqrt2$, in the image and in the model); $K$ removed (normalized image coordinates); $K$ removed plus Hartley. The
SVD is our own (Householder QR followed by one-sided Jacobi) and is checked against LAPACK. OpenCV's SQPnP, a nonlinear method that
enforces the rotation constraints, is the reference. The quantity that measures conditioning is $\sigma_1/\sigma_{11}$, because
$\sigma_{12}$ belongs to the solution and vanishes without noise.

**Expectation, not a prediction.** Only "normalized much better conditioned" was written before the experiment. The further
expectation that the pose would also be less sensitive to noise was written after the results (diary, correction of 2026-11-25).
It is reported here as a common expectation, not as a prediction.

**Experiment.** 300 poses per case, the same for every variant; 6, 30 and 100 points; noise 0 to 4 px.

**Results.**

![Median rotation error of the DLT variants against landmark noise, for 6, 30 and 100 points.](../results/A2/noise.png)

*Table 4.2. Median rotation error (degrees) and conditioning; translation error as a fraction of the distance in brackets.*

| Points, noise | $\sigma_1/\sigma_{11}$, pixels → Hartley | Pixels | Pixels + Hartley | $K$ removed | SQPnP |
|---|---|---|---|---|---|
| 30, 0 px | $1.3\times10^4$ → 7.1 | $4.2\times10^{-13}$ | $1.4\times10^{-13}$ | $1.3\times10^{-13}$ | $3.3\times10^{-12}$ |
| 30, 1 px | | 4.48 | 4.48 | 4.42 | 0.54 |
| 30, 4 px | | 19.3 (0.244) | 18.3 (0.125) | 19.7 (0.244) | 2.2 (0.027) |
| 100, 2 px | $1.5\times10^4$ → 7.8 | 10.8 | 6.2 | 11.0 | 0.70 |
| 6, 1 px | $3.9\times10^5$ → 79 | 76 | 92 | 76 | 1.8 |

Errors without noise use our Jacobi SVD; with LAPACK's SVD, normalization lowers them from $7.8\times10^{-11}$ to
$2.1\times10^{-13}$ degrees.

**Verdict.** Normalization does what the theory promises for conditioning: $\sigma_1/\sigma_{11}$ falls from $1.3\times10^4$ to
7.1 at 30 points, and with LAPACK the rounding error falls by more than two orders of magnitude. Our one-sided Jacobi SVD is much less
sensitive to the column scaling of $A$ and gains only a factor of 3. Better conditioning does not make the pose less sensitive to noise
at 30 points (4.48 against 4.48 degrees at 1 px). It does halve the translation error at 4 px (0.244 → 0.125 of the distance), and it helps
clearly at 100 points (10.8 → 6.2 degrees at 2 px). Removing $K$ alone does not help: with equal focal lengths and no skew it differs from
raw pixels by a similarity, which Hartley's normalization undoes anyway. Conditioning bounds the effect of rounding; noise of a pixel is
ten orders of magnitude larger and propagates through the problem, not through the arithmetic.

With 6 points every DLT variant fails (95% of errors over 30 degrees at 1 px) while SQPnP stays at 1.8 degrees. The 6 points carry
enough information; the failure belongs to the 12-parameter linear model. A likely cause, not tested, is that it ignores the rotation
constraints and minimizes an algebraic error on a shallow face.

**Choice.** The DLT with $K$ removed and Hartley normalization is the start for A4 and A6 with 30 or 100 points. It is a start,
not an estimate: from it LM reaches the minimizer (A6). The sign of $M$ was first taken from $\det M$, which flipped the face behind the
camera in 14% of noisy cases. Positive depth replaced it before the results above were produced.

## 4.3 A3. The inner step: normal equations, QR, SVD

**Problem.** Each Gauss-Newton or LM iteration solves a linear least squares problem $\min_d \lVert J d + r \rVert$. How it is
solved decides how many digits survive when $J$ is ill conditioned.

**Methods** (all ours; reference: exact rational arithmetic).

| Method | Solves | Cost ($m \times 6$) | Error growth (theory) |
|---|---|---|---|
| Cholesky on the normal equations | $J^\top J\, d = -J^\top r$ | about $6^2 m$ flops | $\varepsilon\,\kappa(J)^2$ |
| Householder QR | $R\,d = -Q^\top r$ | about $2 \cdot 6^2 m$ | $\varepsilon\,\kappa + \varepsilon\,\kappa^2 \lVert r_{\min}\rVert / (\lVert J\rVert \lVert d\rVert)$ |
| One-sided Jacobi SVD | $d = -V \Sigma^{-1} U^\top r$ | several sweeps of $6^2 m$ | as QR |

**Prediction** (diary, 2026-11-25, before the code). At zero residual the Cholesky error grows like $\kappa^2$ (slope 2) and QR and
SVD like $\kappa$ (slope 1). With a large residual the least squares problem itself has sensitivity $\kappa^2$, so all three show
slope 2. Cholesky breaks down near $\kappa = \varepsilon^{-1/2} \approx 10^8$. Scaling the columns changes $\kappa$ but not the errors.
At realistic poses the scaled $\kappa$ is moderate and Cholesky is accurate enough and the cheapest. A seventh prediction, that a flat
face moving away would become degenerate, was refuted on a first look before the experiment; a second family (a face squeezed towards a
line) was added with its own prediction, written before it ran.

**Experiment.** Random matrices of prescribed $\kappa$ from 1 to $10^{12}$, with zero residual and with a residual ratio from
$10^{-6}$ to 10; the two face families; realistic poses. 60 trials per case. Errors are measured in the scaled norm.

![Relative error of the step against the condition number, for the three methods.](../results/A3/errors.png)

*Table 4.3. Median relative error of the step at zero residual, and time per step.*

| $\kappa(J)$ | Cholesky | QR | SVD |
|---|---|---|---|
| $10^2$ | $1.8\times10^{-13}$ | $1.5\times10^{-15}$ | $3.5\times10^{-15}$ |
| $10^4$ | $1.3\times10^{-9}$ | $5.7\times10^{-14}$ | $1.5\times10^{-13}$ |
| $10^6$ | $1.9\times10^{-5}$ | $7.3\times10^{-12}$ | $2.0\times10^{-11}$ |
| $10^8$ | 0.16 | $9.0\times10^{-10}$ | $2.1\times10^{-9}$ |
| $10^9$ | 17 (breakdown in 48%) | $7.0\times10^{-9}$ | $1.0\times10^{-8}$ |
| time, 60 rows, our code | 19 µs | 56 µs | 555 µs |
| time, 60 rows, NumPy/LAPACK | 4 µs | 10 µs | 9 µs |

**Verdict.** At zero residual the slopes are 1.98 for Cholesky, 0.93 for QR and 0.92 for SVD, as predicted. With a large residual
QR and SVD also rise to slope 1.86 and 1.87, but they lose only the slope, not the advantage. At $\kappa = 10^6$ with a residual equal
to $\lVert J d\rVert$ they are still 34 times more accurate than Cholesky, and the factor is set by the residual: from $2\times10^6$ at a
residual ratio of $10^{-6}$ down to 1.2 at a ratio of 10. This is the second term of the QR bound in the table above, made visible.
Cholesky breaks down later than predicted: never at $10^8$, where its error is already 15%, and in 48% of cases at $10^9$.

Units alone are harmless. For a flat face moving away, raw $\kappa$ reaches $2\times10^8$ but the scaled $\kappa$ stays 3.7, and Cholesky
keeps an error of $4\times10^{-16}$. Scaling leaves Cholesky and QR unchanged and improves our Jacobi SVD by a factor of 3.8. A real
degeneracy (points near a line) makes the scaled $\kappa$ grow like the inverse width, and there Cholesky loses twice the digits. At
realistic poses the scaled $\kappa$ is about 5 and every error stays within $2\times10^{-15}$.

**Choice.** Cholesky inside GN and LM at realistic poses: it is the cheapest of our codes (19 against 56 and 555 µs) and loses
nothing there. QR near a true degeneracy. Our timings are for Python code and say little about compiled libraries, where the three
are within a factor of 2.5.

## 4.4 A4. Solvers: Gauss-Newton, Levenberg-Marquardt, gradient, nonlinear CG, ADAM

**Problem.** Every frame needs the pose $\theta = (\omega, t) \in \mathbb{R}^6$ that minimizes
$F(\theta) = \tfrac12 \lVert r(\theta) \rVert^2$, where $r$ stacks the reprojection errors of the 30 landmarks (60 residuals).
The solver is the part of the pipeline that runs most often, so its cost and its reach (how far from the solution it may start) matter
more than any other choice in Project A.

**Methods.** Six solvers share one interface, one objective and one stopping rule.

| Method | Step | Cost per iteration | Assumes |
|---|---|---|---|
| Gauss-Newton (GN) | $J^\top J\,h = -J^\top r$, full step | one $r$, one $J$, a $6\times6$ solve | small residual, good start |
| Levenberg-Marquardt (LM) | $(J^\top J + \lambda D^2)\,h = -J^\top r$, accepted if $F$ falls | as GN, plus rejected trials | none beyond smoothness |
| Gradient descent (GD) | $p = -\nabla F$, strong Wolfe line search | several $r$, some $J$ | scaled variables |
| Nonlinear CG, Fletcher-Reeves (FR) and Polak-Ribière+ (PR) | $p_k = -\nabla F_k + \beta_k p_{k-1}$, same line search, restart every 6 steps | as GD | as GD |
| ADAM | moment estimates of $\nabla F$, fixed rate | one $r$, one $J$ | a tuned rate |

LM uses Marquardt's scaling ($D$ = column norms of $J$) and Nielsen's update of $\lambda$. The first-order methods work on scaled
variables $D\theta$, with $D$ taken at the start: rotation (radians) and translation (centimetres) differ in units, and raw variables are
kept only as an ablation. The line search satisfies the strong Wolfe conditions with $c_1 = 10^{-4}$, $c_2 = 0.1$. ADAM's rate was tuned on
problems separate from the test ones. The common stopping rule is a scaled gradient $\lVert D^{-1} J^\top r \rVert < 10^{-8}$ px, with at
most 1000 iterations. A run succeeds when it ends within $10^{-3}$ degrees of the minimizer.

**Prediction** (diary, 2026-11-25, written before the A4 code; that diary entry predates the rule of committing predictions, so its
precedence rests on the diary alone).
GN and LM converge with order about 2 at zero residual, and GN becomes linear with a small ratio when there is noise. GD needs a few
hundred iterations on scaled variables and fails within 1000 on raw ones. CG takes a few tens of iterations. ADAM with a constant rate does
not reach the tolerance. LM's basin is at least as large as GN's beyond 45 degrees, and nobody is reliable beyond 90. Stopping on the
relative change of $F$ is the worst rule for GD. GN and LM use at least ten times fewer evaluations than the first-order methods.

**Experiment.** 100 trials per case, from the true pose rotated by 5 to 150 degrees about a random axis, with the translation off by
up to 10% of the distance (up to 50% in a further test of 300 cases). The same poses, axes and noise are used for every solver: zero
residual, landmark noise of 1 and 4 px, and 20% outliers.

**Results.** Figure 4.4a shows one run; Figure 4.4b the reach of each method.

![One run from 30 degrees, zero residual: error against iteration.](../results/A4/convergence.png)

![Share of runs that reach the minimizer, against the starting error.](../results/A4/basin.png)

*Table 4.4a. Cost from a starting error of 15 degrees, noise 1 px (medians over successful runs; time of our Python code).*

| Solver | Success | Iterations | Evaluations of $r$ | Evaluations of $J$ | Time |
|---|---|---|---|---|---|
| Gauss-Newton | 100% | 5 | 6 | 6 | 0.49 ms |
| Levenberg-Marquardt | 100% | 5 | 6 | 6 | 0.51 ms |
| Gradient descent | 100% | 199 | 460 | 457 | 28.1 ms |
| CG Fletcher-Reeves | 100% | 31 | 86 | 68 | 4.0 ms |
| CG Polak-Ribière+ | 100% | 31 | 86 | 66 | 4.7 ms |
| ADAM | 100% | 432 | 434 | 434 | 25.0 ms |

OpenCV's iterative solver, in C++, takes 0.11 ms and lands within $7\times10^{-7}$ degrees of LM.

*Table 4.4b. Rate of convergence: observed order for GN and LM, error ratio per step for all.*

| Problem | GN | LM | GD | CG-FR | CG-PR | ADAM |
|---|---|---|---|---|---|---|
| zero residual | order 2.03 | order 1.14 | 0.93 | 0.31 | 0.35 | 0.86 |
| noise 1 px | ratio 0.009 | ratio 0.009 | 0.87 | 0.64 | 0.66 | 0.88 |
| noise 4 px | ratio 0.019 | ratio 0.019 | 0.88 | 0.65 | 0.68 | 0.91 |
| 20% outliers | ratio 0.088 | ratio 0.088 | 0.88 | 0.65 | 0.66 | 0.86 |

*Table 4.4c. Ablations (start 15 degrees unless stated).*

| Change | Effect |
|---|---|
| LM damping divided by 100 on success, instead of by at most 3 | order 1.15 → 2.04 |
| Raw instead of scaled variables | GD: success 100% → 1%; CG: 13 times more iterations |
| CG without restart, start 150 degrees | FR: success 99% → 47%; PR: 99% → 99% |
| Stopping on the relative change of $F$ instead of the gradient | GD stops $4\times10^{-3}$ degrees away instead of $6\times10^{-7}$ |
| Translation of the start off by 50%, start 150 degrees | GN 20%, LM 93.7%, CG-PR 98.7% |

**Verdict.** From a good start GN and LM cost the same: 12 evaluations against 152 for the best first-order method, a factor of 13, so
the predicted factor of ten holds. Evaluations of $r$ and $J$ do not cost the same, so this is a count and not a time. GN is quadratic at zero
residual (2.03) and linear with noise, with a ratio that grows with the residual (0.009, 0.019, 0.088), as the theory of Gauss-Newton on
nonzero-residual problems predicts. LM shows order 1.14, not 2. Its damping falls by at most a factor of 3 per accepted step, so the term
$\lambda D^2$ shrinks only geometrically and the step stays slightly damped. Dividing $\lambda$ by 100 on success restores order 2.04, which
confirms this explanation. The two remaining failures are both in the good direction for robustness. The basin is much wider than
predicted: from 150 degrees LM still succeeds in 99% of runs and CG-PR in 100%, while GN falls to 19%, and 99% of GN's failures are
divergence. ADAM, after tuning, stops by the rule in 99% of runs; why a constant rate suffices here was not studied.

**Choice.** LM is the solver for the rest of the project: it costs what GN costs from a good start and reaches as far as the line-search
methods from a bad one. CG-PR is as robust, at about ten times the evaluations. Scaling the variables is not optional for first-order
methods, and FR needs its restart.

**Gaps and limits.** 30 visible landmarks and the right face model throughout; the order is estimated from few iterations per run (median
over 100 runs). The CG here is nonlinear CG on $F$, not the linear method for symmetric positive definite systems. The first-order methods'
FR result and the 50% translation test were redone after review 2 (Appendix A), with predictions committed before the new code.

## 4.5 A5. Outliers: least squares, Huber and Tukey by IRLS

**Problem.** A hand, glasses or a phone can move some landmarks far from where the face model puts them. Least squares gives every
residual a quadratic weight, so a few such points can pull the whole pose.

**Methods.** M-estimators minimize $\sum_i \rho(\lVert r_i \rVert / s)$ over the landmarks, where $r_i \in \mathbb{R}^2$ is the
residual of landmark $i$ and $s$ a robust scale (1.4826 times the median absolute deviation, updated at every pass). They are solved by
iteratively reweighted least squares (IRLS): weights $w_i = \psi(z_i)/z_i$ from the current residuals, then a weighted LM solve, until
the weights settle. Huber's loss ($c = 1.345$) is convex and grows linearly beyond $c$; Tukey's biweight ($c = 4.685$) redescends to a
constant, so far points get zero weight but the problem is no longer convex. OpenCV's RANSAC, which searches among subsets of points
instead of reweighting them, is a reference outside the comparison. An IRLS pass whose inner LM fails is rejected (a fault found by
review 2, Appendix A).

**Prediction** (diary, 2026-11-25, before the code). Without outliers Huber loses at most 10%. With scattered outliers least squares
degrades at once while Huber stays below 2 degrees up to 20 or 30%, then fails. Clustered outliers break it earlier. Tukey does better at
high fractions but depends on the start. IRLS costs 3 to 6 times the iterations of least squares.

**Experiment.** 150 trials per case, 30 landmarks, 1 px noise, outliers from 0 to 50%, scattered or clustered. Each method starts 10
degrees from the truth and, separately, from the DLT, which has seen the outliers too.

![Median rotation error against the share of outliers, start 10 degrees from the truth.](../results/A5/outliers.png)

*Table 4.5. Median rotation error (degrees), start 10 degrees away; share of errors over 5 degrees in brackets.*

| Outliers | Least squares | Huber | Tukey | RANSAC (reference) |
|---|---|---|---|---|
| none | 0.60 | 0.61 | 0.63 | 0.64 |
| 5% scattered | 4.91 (49%) | 0.68 | 0.64 | 0.62 |
| 20% scattered | 9.89 (85%) | 0.89 | 0.66 | 0.66 |
| 40% scattered | 15.6 (95%) | 1.96 (13%) | 0.85 | 0.85 |
| 50% scattered | 16.1 (96%) | 6.47 (61%) | 1.06 (14%) | 0.93 |
| 20% clustered | 12.0 (93%) | 1.45 (6%) | 0.72 | 0.68 |
| 30% clustered | 15.4 (97%) | 14.0 (75%) | 1.39 (42%) | 0.80 |
| 40% clustered | 17.8 (96%) | 20.3 (96%) | 17.4 (78%) | 0.98 |

**Verdict.** Without outliers Huber loses 1.4% against least squares, as predicted. Least squares is already at 4.9 degrees with 5%
scattered outliers. Huber holds longer than predicted: 1.1 degrees at 30% and 2.0 at 40%, failing at 50%. Clustered outliers are harder,
as predicted, because the displaced points agree with each other and look like a consistent pose: at 30% Huber has 75% of its errors
over 5 degrees, against none with scattered ones. Tukey is the better loss from 5% scattered outliers on (20%: 0.66 against 0.89 degrees;
40%: 0.85 against 1.96), and its dependence on the start is real. At 30% clustered it reaches 1.4 degrees from 10 degrees away, 10.6 from
the DLT and 7.3 when started from Huber's answer. From the truth it gets even 40% clustered right (0.8). Good solutions exist, and the
start decides whether a nonconvex loss finds them. Huber costs 3.1 times the LM iterations of least squares, at the low end of the
prediction. At 20% scattered every loss constant tried, from 0.7 to 2 times the usual one, beats least squares. At 30% clustered the
result depends strongly on the constant (Tukey from 0.8 to 15.5 degrees).

**Choice.** Tukey from a good start when outliers are expected; Huber when the start is uncertain. Neither handles large clustered
occlusions: there RANSAC, a different idea, stays at 1 degree. A previous frame that itself had outliers was not tested as a start.

## 4.6 A6. Where to start: DLT, fixed pose, previous frame

**Problem.** In a video the previous pose is a free and usually close start. Whether it beats the DLT depends on how fast the head moves
and on what the DLT costs.

**Methods.** LM from three starts: the DLT of the frame, the previous pose (warm start), and a fixed frontal pose at 60 cm. When there is
no previous pose (the first frame, or after a lost one), the warm start uses the DLT, falling back to the fixed pose only when the DLT
is unusable.

**Prediction** (diary, 2026-11-25, before the code). The warm start needs fewer iterations only for slow motion and ties at high speed.
It always wins on total time, because the DLT costs much more than LM. The fixed start works with more iterations. With 6 points the
DLT fails often and the warm start does not. After 0.5 s of lost frames the warm start needs more iterations but does not fail.

**Experiment.** Smooth head motions at 16 frames per second (the Sigillum median interval is 64 ms), peak speeds from 20 to 600 degrees
per second, 1 px noise; 20 motions of 100 frames per case; a 0.5 s gap in each motion.

![LM iterations against peak head speed, for the three starts.](../results/A6/iterations.png)

*Table 4.6. Mean LM iterations and time per frame (30 points unless stated).*

| Start | 20 deg/s | 600 deg/s | after a 0.5 s gap (200 deg/s) | 6 points, 20 deg/s | time per frame |
|---|---|---|---|---|---|
| DLT | 4.85 | 4.85 | 4.90 | 11.3 (1.7% failures) | 2.92 ms (0.59 with LAPACK's SVD) |
| previous pose | 4.46 | 5.91 | 6.95 | 4.95 | 0.46 ms |
| fixed frontal pose | 6.12 | 6.12 | 6.23 | 6.42 | 0.56 ms |

**Verdict.** The warm start saves iterations only for slow motion (4.46 against 4.85 at 20 deg/s) and costs more at high speed (5.91
against 4.85 at 600 deg/s), where a tie was predicted. Most of its time advantage comes from our slow SVD: the DLT takes 2.4 ms in our
Python Jacobi SVD and 0.11 ms with LAPACK, which brings the totals to 0.46 against 0.59 ms. The prediction on time holds for our code,
not in general. The fixed start never failed, also on 2000 hard independent frames (yaw up to 85 degrees, 40 to 100 cm, off axis): 0% of
failures with 30 points and 0.05% with 6, well below the bounds predicted after the reviews. This reflects LM's wide basin (A4). With 6
points the DLT start fails in 1.5% of frames, less than predicted, at the price of 10 to 12 iterations. After a 0.5 s gap the warm start
needs more iterations (7.0 against 5.0 at 200 deg/s) and never fails in the 60 gaps of each case.

**Choice.** The previous pose; when there is none, the DLT, with the fixed pose as its fallback. This is the path measured here, and the
one used on our recordings (A8, where it saves 1.3 iterations per frame).

## 4.7 A7. Knowing when a pose is unreliable

**Problem.** A downstream index should not trust a bad pose. The proposal suggested the condition number of $J$; Sigillum's current idea
is a threshold on the eye width in the image. Which score actually ranks poses by their error?

**Methods.** Scores of a fitted pose: raw and scaled $\kappa(J)$; the smallest singular value of the scaled $J$; the residual scale $s$;
the eye width; and the covariance angle, the root mean square angular error predicted by the local covariance,
$\sqrt{\operatorname{tr}\big(J_r C_{\omega\omega} J_r^\top\big)}$ with $C = s^2 (J^\top J)^{-1}$ for least squares. For Huber the
covariance is the sandwich $M^{-1} B M^{-1}$, with $M$ the derivative of the estimating equation and $B = s_\psi^2 J^\top J$. A bad
pose has a rotation error over 5 degrees; a score is judged by the area under its ROC curve (AUC). For the smallest eigenvalue of
the scaled $J^\top J$: Gershgorin's discs as a cheap bound, inverse power iteration (two starts, residual stopping rule), our SVD, and
LAPACK as reference.

**Prediction** (committed before the redone code, after review 1 and 2; the original A7 conclusions were withdrawn, Appendix A).
With Huber the covariance reaches AUC at least 0.85 with outliers. One threshold does not transfer: in at least one group it rejects over
half of the good poses. With a face 10% wider than the model the AUC drops below 0.8. Off axis the inverse power has a median under 20
iterations and is less than 5 times faster than our SVD. After review 3, for the sandwich: calibration ratio between 0.9 and 1.15
without outliers and with scattered ones, above 1.3 with clustered ones, and AUC within 0.03 of the former score.

**Experiment.** Off-axis heads, yaw 0 to 90 degrees, all points or only visible ones, noise 0.5 to 4 px, outliers none, 20% scattered or
20% clustered, faces 0, 5 and 10% wider than the model; 2400 poses per outlier group. Thresholds are tuned on separate seeds;
intervals come from a bootstrap over trials.

![ROC of the covariance angle, each fit judged on its own errors.](../results/A7/roc.png)

*Table 4.7a. The covariance angle by group.*

| Group | Fit | Bad poses | AUC (95% interval) | rms error / rms predicted |
|---|---|---|---|---|
| no outliers | least squares | 90 of 2400 | 0.954 (0.94–0.97) | 0.95 |
| no outliers | Huber | 99 of 2400 | 0.948 (0.94–0.96) | 0.94 |
| 20% scattered | least squares | 2130 of 2400 | 0.730 (0.68–0.78) | 1.10 |
| 20% scattered | Huber | 228 of 2400 | 0.955 (0.95–0.96) | 1.08 |
| 20% clustered | Huber | 745 of 2400 | 0.963 (0.96–0.97) | 2.00 |
| face 10% wider | Huber | 31 of 1800 | 0.885 (0.84–0.93) | 1.80 |

*Table 4.7b. Single scores without outliers (least squares), AUC.* Covariance angle 0.954; residual scale 0.882; raw $\kappa$ 0.737;
scaled $\kappa$ 0.725; smallest singular value 0.708; eye width 0.623.

**Verdict.** With outliers, the covariance of a Huber fit ranks poses well (AUC 0.955 scattered, 0.963 clustered) and that of least
squares poorly (0.730, 0.722), as predicted. Huber also leaves far fewer bad poses (228 against 2130 of 2400, scattered). The sandwich is
calibrated where its assumptions hold, with ratios 0.94 without outliers and 1.08 with scattered ones, as predicted. With clustered
outliers it reaches 2.00: the displaced points bias the fit, and a covariance describes spread, not bias. One threshold does not transfer,
as predicted. Tuned to catch 95% of bad poses, it rejects 99% of the good least squares poses with scattered outliers, and 39% of good
Huber poses at 4 px. A wrong face breaks the threshold rather than the ranking, against the prediction: with a face 10% wider the AUC
stays 0.885 for Huber, but the threshold catches only 26% of 31 bad poses, because the predicted angle grows much less than the error
(1.27 against 2.61 degrees). Condition numbers alone see the geometry, not the noise, and rank poses poorly. At 4 px raw and scaled
$\kappa$ show no detectable difference (AUC difference 0.006, interval −0.058 to 0.067). The scaled $\kappa$ answers a question from the
proposal: turning the head does not degrade the geometry with all points visible (4.8 at yaw 0, 4.5 at yaw 90); hiding the far side does
(8.4 at yaw 90).

For the eigenvalue, Gershgorin's lower bound was positive in 0% of cases, so the preliminary check proposed at the start says nothing
for these matrices; this is a negative result worth stating. Inverse power needs about 23 iterations per start, slightly over the
predicted 20, and is only 1.1 times faster than our SVD; LAPACK is about 70 times faster than both.

**Choice.** Huber with the sandwich covariance angle when outliers are expected, read as a local uncertainty that assumes the right face,
camera and independent noise. Not as a fixed threshold across conditions. Section 4.8 shows that on real landmarks this assumption fails.

## 4.8 A8. The methods on our recordings

**Problem.** Everything above used synthetic landmarks with known truth. A8 asks which conclusions survive on real MediaPipe landmarks
from our own webcam, where no true pose exists.

**Data and methods.** The Mac webcam (1920×1080) was calibrated with our implementation of Zhang's method: homographies by normalized DLT,
closed-form intrinsics from the image of the absolute conic, then a joint LM refinement of intrinsics, five distortion coefficients and
the pose of each view. OpenCV's calibration is the reference. Six takes (two people, three each, about 260 s at 30 fps) follow a guided
protocol: still, screen targets, head turns, nods, hand and phone over the face, looks at a phone. 45 655 frames have a face. On each
frame: LM with 30 landmarks and the calibrated camera, started from the previous frame; Huber and Tukey on occluded frames; the default
camera; the DLT start on every tenth frame; MediaPipe's own transformation matrix converted to our frame
($R = C\,\hat R_{\text{MP}}\,C$ with $C = \mathrm{diag}(1,-1,-1)$ and its isotropic scale removed).

**Prediction** (committed before any recording, 2026-11-26). Calibration within 1% of OpenCV on the focal length, held-out photos within
1 px. Agreement with MediaPipe within 5 degrees in yaw under 45 degrees, worse near the profile. The default camera changes yaw by under 2
degrees but distance by over 20%. Residuals 3 to 10 px, and the covariance angle too small. With the hand or phone over the face, Huber or
Tukey move the pose by over 5 degrees in at least a third of the frames. The previous-pose start needs fewer iterations than the DLT.

![Yaw of one take, our LM fit against MediaPipe's matrix; bottom, their difference.](../results/A8/take.png)

*Table 4.8. Results on the recordings (medians unless stated).*

| Quantity | Value |
|---|---|
| Focal length, ours / OpenCV | 1449.7 / 1449.7 px (RMS 0.734 px both); held-out photos median 0.54, worst 1.51 px |
| Yaw within 5° of MediaPipe, clean frames under 45° | 100% (median difference 0.8°; profile 1.5°) |
| Default camera: yaw change, distance ratio | 0.41°, 1.23 |
| Residual per landmark, clean / occluded | 5.9 / 6.4 px |
| Still frames, frame by frame: yaw sd predicted by the covariance / observed jitter | 0.94° / 0.11° |
| Lag-1 autocorrelation of the yaw second differences (independent noise: −0.67) | −0.46 |
| Landmark jitter while still, tracking (VIDEO) / frame by frame (IMAGE) | 0.05 / 0.34 px |
| Huber or Tukey over 5° from least squares, occluded frames | 0% |
| LM iterations, previous frame / DLT start | 6.18 / 7.47 |

**Verdict.** Our calibration matches OpenCV to the digits shown, as predicted. Held-out photos reproject with median 0.54 px but up to
1.51, so the 1 px bound holds for most photos, not all. Our yaw agrees with MediaPipe's within 5 degrees on all clean frames under 45
degrees. This is not a validation: both fit the same landmarks to the same canonical face. The default camera barely moves the angles but
puts the head 23% farther away, as predicted. The warm start saves 1.3 iterations per frame, as predicted.

Two predictions failed, and both failures matter for the project. The covariance does not describe the frame-to-frame variation: it
predicts a yaw standard deviation of 0.94 degrees on still frames, while the yaw jitters by 0.11. Correlated noise cannot explain the gap.
The second differences have autocorrelation −0.46, and a simulation shows that AR(1) noise never exceeds −0.5 and would bias the jitter
estimate by under 4 times even at correlation 0.9, short of the factor 8 observed. A slow or systematic error remains, visible in the
figure as a stepwise difference from MediaPipe; the data cannot tell which. A plausible hypothesis, not tested, is that MediaPipe's landmarks do not follow a rigid
canonical face. With the hand or phone over the face, the robust fits move the pose by over 5 degrees in none of the frames: they find no
outliers of the kind simulated in A5. Another hypothesis, not checked, is that MediaPipe draws a plausible whole face even when part of it
is covered. Which pose is right cannot be told without a true pose. MediaPipe's tracking also smooths its landmarks seven times, so
consecutive frames are not independent.

**Choice and consequence.** On real MediaPipe landmarks: LM from the previous frame with the calibrated camera. The calibration matters
for distance, hardly for angles. Two synthetic motivations did not carry over: robust losses found no outliers to remove, and the
covariance angle did not describe the variation of the pose. Without a true pose we cannot say whether they would help; we can say that
A5 and A7 rest on a noise model that these landmarks do not follow.

# 5. Project B: the time series of the angles

## 5.1 B1. What the recorded series look like
<!-- Message: gaps are short in number but long in time, and depend on behavior (42.5% missing in distracted vs 15.7%);
dt is correlated; the recovered yaw has 0.39 degrees of noise.
Figure and tables from results/B1. Privacy: aggregates only. -->

## 5.2 B2. The spline system: Thomas, Jacobi, Gauss-Seidel, SOR
<!-- Message: Thomas wins; the iterations behave as non-normal matrices do (GS rate about 1/3, its norm bound, not 1/4,
its radius), so SOR saves 16%, not half; Young's omega is a candidate for not-a-knot ends.
Figure: convergence and cost. Tables: radii and bounds; iterations; time. -->

## 5.3 B3. Filling gaps: Lagrange, Newton, Chebyshev, splines
<!-- Message: Runge as predicted; with 0.4 degrees of noise linear interpolation has the lowest median error, against the
prediction, but cubics have lower tails; beyond 1 s every method errs by degrees.
Figure: error vs gap duration. Tables: errors; noise and tails; Runge; Lagrange vs Newton; error estimate. -->

## 5.4 B4a. The EMA as an ODE: Euler, Heun, RK4, AB2, exact
<!-- Message: orders and stability limits as theory says; a hole is one large step; the fixed alpha = 0.5 hides a
time constant that follows the step (48 to 79 ms).
Figure: stability and a hole. Tables: orders; stability limits; jittered steps; hidden tau. -->

## 5.5 B4b. Local polynomial fits against the EMA
<!-- Message: centering time is necessary even for QR; the centered fit is much closer to the truth than the EMA
(0.26 vs 0.98 degrees) without lag, but known 0.2 s later.
Figure: noise vs delay. Tables: losing digits; noise, delay and error. History: the reused-noise error (Appendix A). -->

## 5.6 B5. The index as an integral: trapezoid, Simpson, Romberg, adaptive
<!-- Message: orders as predicted on smooth pieces; with adaptive Simpson started at the knots all rules agree far within
the effect of the gaps; the gaps decide D/T, and how depends on why frames go missing.
Figure: order and cost. Tables: observed order; corner; Romberg vs adaptive; tails; gap policies; gap-law sensitivity.
Teaching points: the local test of an adaptive rule is not a global guarantee (the trial off by 19 points, Appendix A);
lost order at a corner; pre-asymptotic coarse grids. -->

## 5.7 B6. How uncertain is the index: Monte Carlo, antithetic variates, quasi-Monte Carlo
<!-- Message: N^-1/2 confirmed; antithetic pairs cut the error of the mean 282 times; our shifted Halton lost, scrambled
Sobol won by 2937 times: the dimension alone does not rule out QMC.
Figure: error vs N. Tables: convergence; the window (independent vs shared noise); yaw noise from A.
Must not call the 90th-percentile probability a false alarm rate. -->

## 5.8 B7. The index on the Sigillum sessions
<!-- Message: yaw alone barely separates distracted from safe (AUC 0.55); missing frames and pitch matter more than any
numerical choice; thresholds from two subjects give balanced accuracy 0.58 to 0.70 on the third.
Figure: ROC and D/T histograms. Tables: pipelines (with paired AUC on common runs); quadrature rule.
Must not claim: a reliable alarm; pitch as a finding (exploratory). -->

## 5.9 B8. Head and eyes on our recordings
<!-- Message: on instructed cues yaw and pitch reach 0.88; both eye directions 0.996 over instructions (0.955 over frames);
horizontal eyes alone hurt, vertical help; the vertical iris ratio barely moves when only the eyes look down.
Tables: AUC by score and start cut; per take; eyes vs targets with held-out error; eyes-only vs head.
Figure: results/B8/scores.png (AUC per score, over instructions and frames, per-take points).
Disclosure: gaze predictions 1-2 partly seen before evaluation. Must not claim: a gaze measurement, significance. -->

# 6. Across the two projects

<!-- Message: what the comparisons teach together.
- Validated vs agreement: synthetic truth, OpenCV/LAPACK references, MediaPipe, instructions — four different things.
- Conditioning, stability, uncertainty: kappa(J) and kappa(J)^2 (A3), scaling (A4, A7), covariance (A7, A8).
- What transferred from synthetic to real: starts and solvers yes; outlier models and noise-based uncertainty no (A8);
  gap handling mattered on both (B5, B7).
- The application chain: pose error (A) is small next to gaps and labels in the index (B6, B7). -->

# 7. Limits

<!-- One page, plainly: few people (3 Sigillum, 2 own), labels are scenarios or instructions, no true pose on real data,
synthetic models chosen by us (gap laws, noise), Python timings, landmark-to-index Monte Carlo propagation only partial,
no PINN. List of what the report cannot claim (from the final review). -->

# 8. Conclusions

<!-- Half a page: one line per project on the method to use and when; the three findings of the abstract. -->

# Appendix A. Errors found and corrected

<!-- Table: error, how found (review, test, mutation), effect on results, fix, diary date. Includes: Wolfe stall, DLT sign,
FR without restart, IRLS false convergence, Huber covariance (sandwich), B4b reused noise, biased delay, GS transient,
Halton input, Simpson corner (later corrected again), adaptive Simpson, edge gaps, B8 eye axes, glasses flag.
Shows the process; the professor values honesty about gaps. -->

# Appendix B. Coverage of the course

<!-- Table: syllabus topic -> where (step, file) -> depth. Floating point (A1, A3, B4b); norms, eigenvalues, QR, SVD (A2, A3,
A7); direct methods (A3, B2); Jacobi, GS, SOR (B2); Gershgorin, inverse power (A7, B2); interpolation and Runge (B3);
splines and least squares (B2, B3, B4b, A4, A5, A8); gradient, CG (nonlinear), ADAM (A4); Newton-type methods (A4);
quadrature (B5); Monte Carlo (B6); ODEs, RK, multistep (B4a). Not covered: PINN, dense pivoted LU as a comparison. -->

# Appendix C. Reproducing the results

<!-- Commands (README), seeds, environments (.venv, .venv-capture), which steps need private data (B1, B7, A8, B8),
the UI (NMPROJ_PRIVATE), test and mutation commands. -->

# References

<!-- Hartley (normalized DLT), Zhang (calibration), Nocedal and Wright (LM, CG, Wolfe), Huber; Rousseeuw (MAD), Young
(SOR), Trefethen (non-normal matrices; Runge, Chebyshev), Owen (scrambled QMC), Hairer-Norsett-Wanner (RK, AB2 variable step),
Savitzky-Golay, MediaPipe Face Landmarker, Kingma-Ba (ADAM), course notes. -->
