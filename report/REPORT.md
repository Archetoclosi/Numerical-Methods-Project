---
title: "Head pose and its time series: a comparison of numerical methods"
subtitle: "Numerical Methods for Scientific Computing, LM-18, 2026/27"
---


# Abstract

Two linked projects compare numerical methods on one pipeline. Project A estimates the pose of a head from 2D facial landmarks, a
nonlinear least squares problem in six unknowns; Project B processes the resulting time series of angles into an index of time spent
looking away. About forty methods are compared under equal conditions. The topics include normalized DLT; Cholesky, QR and SVD for the
inner step; Gauss-Newton, Levenberg-Marquardt, gradient, nonlinear conjugate gradients and ADAM; robust losses; reliability scores and
inverse iteration; tridiagonal solvers; interpolation; ODE integrators for a filter; local polynomial fits; quadrature; and Monte Carlo
and quasi-Monte Carlo. Each comparison states its prediction and how it was documented (exceptions to a prediction made in advance are
declared), on synthetic problems with known truth; the results are then checked on real data without truth: 97 recorded sessions of three
people and six takes of two consenting participants recorded for this project. Several expected
winners lost: Levenberg-Marquardt and nonlinear CG reached far beyond the predicted basin, linear interpolation beat splines on noisy
gaps, and the explicit integrators did not blow up after a hole. On six real takes two synthetic motivations did not show: robust
fits never differed from least squares by more than 5 degrees, which does not prove that no landmark was wrong, and the covariance did not
describe the variation of the pose. Independent reviews found real errors, which
were corrected and are reported.

# 1. Introduction

The course proposal describes a system that watches a driver through a camera, estimates where the head points, and turns the
estimates into a measure of distraction. Behind it are two numerical problems of different kinds, and the project treats them as two
projects that share data and infrastructure but use disjoint parts of the syllabus.

**Project A** works on a single frame. Given 2D positions of facial landmarks and a 3D model of a face, it finds the rotation and
translation of the head that best reproduce them: a perspective-n-point problem solved by nonlinear least squares. Its comparisons
concern linear starts, the inner linear step, the iterative solvers, robust losses, warm starts and the reliability of a fitted pose.

**Project B** works on the series of angles that Project A produces, frame after frame. The series has irregular steps, missing
frames and an exponential filter already applied. Its comparisons concern the spline system, gap filling, the filter seen as an ODE, local
polynomial fits, the quadrature of the index and Monte Carlo estimates of its uncertainty.

![The pipeline: Project A turns each frame into a pose, Project B turns the poses into an index.](figures/pipeline.png)

**What the data allow.** The real sessions come from Sigillum, a system that protects a screen from onlookers. They are not
driving data. Sigillum stored features, not images or landmarks: yaw and pitch from MediaPipe's own pose, already filtered, with
scenario labels. The report therefore does not validate a driving system. It compares methods on problems with known truth, and then asks
what the comparisons say on the data that exist. A public head-pose benchmark (BIWI) was planned as ground truth but could not be
obtained. To have landmarks at all, six takes of two consenting participants were recorded with a calibrated webcam.

**What matters most.** The professor's stated priority is the comparison between methods; the application is context. Every
comparison follows the same structure: the problem and why the pipeline needs it, the methods with their cost and assumptions, a
prediction (with its date and how it was documented), the experiment under equal conditions, the results (a figure and a table), and a verdict that
explains any gap from the prediction. Results are reported as they came, including when the expected winner lost.

**Reading guide.** Section 2 describes how the work was done, section 3 the data. Sections 4 and 5 hold the comparisons, synthetic first;
the steps on real data (A8, B7, B8) come last in each project and measure agreement, not accuracy. Section 6 draws lessons across the two
projects, section 7 states the limits. Appendix A lists the errors found and corrected, Appendix B maps the work to the syllabus, and
Appendix C explains how to reproduce it.

# 2. How the work was done

**Predictions before experiments.** Predictions were written in a diary, and each step states how its prediction was documented.
Three cases differ. (1) For A1 to A6 the predictions were written before the code, but the diary was not yet under version control,
so their precedence rests on the diary alone; A1 is a check with no prediction, and A2's expectation on noise was written after the
results, as A2 says. (2) From the corrections of Project A onwards, and for B1 to B8, predictions were committed before the code that
tests them; some corrective predictions had already been suggested by a reviewer's results, and are marked as such. (3) Two gaze
predictions in B8 were written before the evaluation but after part of the data had been seen while checking the takes. The corrections
after the final review had no separate commit of predictions. A refuted prediction is a result; the report summarizes each prediction
and the diary holds the originals and their later corrections.

**Verdicts checked by the code.** Each experiment ends with a verdict made of claims. A claim is a hand-written sentence, the measured
numbers that fill it, and a boolean check that the numbers support it. If a rerun changes the data so that a claim no longer holds, the run
says so and the claim must be rewritten. Recommendations are kept apart and carry no check. The final review noted the limit of this:
the check is written by the same author as the sentence and does not prove it. It guards against silent drift, not against a wrong idea.

**Equal conditions.** Within a comparison every method gets the same data and, where it applies, the same starting points. A4 uses one
stopping rule for all its solvers; where a step departs from this (the inner tolerances of IRLS in A5, the definition of failure in A6),
the section says so.
Hyperparameters, such as ADAM's rate, were tuned on problems separate from the test ones. Seeds are fixed, trials are many, and results are
medians with quantiles. Costs are counted as evaluations of the residual and of the Jacobian as well as time, because times of Python code
say little about compiled implementations.

**Methods from scratch.** Every method being compared is our own code: SVD, QR, Cholesky, the solvers, IRLS, inverse iteration,
the tridiagonal solvers, interpolation, the integrators, quadrature, the Halton sequence, and Zhang's calibration. Libraries serve as
references: LAPACK through NumPy and SciPy, OpenCV's `solvePnP` and calibration, SciPy's scrambled sequences.

**Tests and mutation testing.** 324 tests check identities (exactness of rules on polynomials, agreement with libraries, analytic
Jacobians against finite differences) and the design of the experiments. Their strength was measured by mutation testing: an error is
inserted on purpose, and the tests should fail. A list of 98 known mutations is caught except one that is equivalent (it does not change the behavior); random mutations were caught at 64 to 88%
depending on the round and the files; of the 22 mutations written by the final reviewer, 8 first survived and are now caught. Tests miss what nobody
thought of. The three serious errors that the final review found were not caught by any test (Appendix A).

**Independent reviews.** One author wrote the code, the tests and the verdicts, so five independent reviews were run on copies of the
project without the author's notes. The reviewers were frontier AI models working from a written brief. Two reviewed Project A in parallel,
one reviewed it again, one reviewed B1 to B4, and a final one reviewed B5 to B8, A8 and the whole; a sixth review checked this report
against the saved results. Every review found real errors. Each finding was rechecked before acting on it. After the first four reviews, predictions for the
corrections were committed before the corrected code; after the final one, corrections and their checks went into a single commit.

# 3. Data

Three sources give three different kinds of truth.

**Synthetic data** are the main source, because only they have an exact truth. For Project A, poses of the MediaPipe canonical face
seen by a known camera, with controlled noise and outliers (section 4). For Project B, head-motion signals made of fixations and turns
with small sway. Their frame steps and gaps are drawn from the distributions measured in B1. Consecutive steps are correlated through a
Gaussian copula (latent parameter 0.576, which gives the measured Pearson correlation 0.45); gaps are drawn separately and follow the same
definition as in the data, from the last valid head sample to the next one. B5 studies three other laws for the gaps.

**Sigillum sessions** (B1, B7): 97 sessions of three people, about 152 000 frames, recorded by a screen-privacy system under scripted
scenarios: safe, distracted (a phone), photographing, several viewers. Each frame holds a timestamp, the scenario label, whether a head was
found, and yaw and pitch from MediaPipe's transformation matrix after an exponential moving average with $\alpha = 0.5$. Pitfalls handled by
the reader: the filtered angles must be inverted ($x_k = 2y_k - y_{k-1}$), which amplifies rounding and is valid only between consecutive
frames; angles are placeholders when no head was found; frames go missing far more often when distracted; sessions are split at
restarts, backward steps and breaks of over 1 s between consecutive records, and never interpolated across (a gap of the head, between
two records with a valid head and records without one in between, is a different thing and can be longer); labels describe the scenario, not what happened at each
frame. The data stay in their own repository. Our results contain aggregates only, sessions are numbered, and subjects are never named.

**Our recordings** (A8, B8): six takes of about four minutes, two people (A and B), three takes each, two with glasses and one without,
recorded on a laptop webcam at 1920×1080 and 30 frames per second. A script read by a synthetic voice guides each take: still; nine screen
targets followed with the eyes; head turns, nods and tilts; a hand and a phone over the face; a phone looked at with the eyes only and with
the head; natural use with phone cues at random times; the nine targets again. Every instruction is saved with its start and end. The
camera was calibrated from 35 photos of a printed chessboard (A8). Automatic framing and video effects were switched off and checked
before recording. A pilot take was used only to revise the script; one segment of one take was excluded because the person was still
settling. Both people consented. The videos and photos show faces and never leave the recording computer.

Neither real source is a population: three people in one case, two in the other, with scenario or instruction labels. Real-data results
are demonstrations of what the methods do, not estimates of how they would perform on people in general.

# 4. Project A: head pose from landmarks

**The problem.** A face model gives $n$ points $X_i \in \mathbb{R}^3$ (centimetres) and a frame gives their images
$u_i \in \mathbb{R}^2$ (pixels). The pose $\theta = (\omega, t)$ is a rotation vector $\omega$ and a translation $t$. With the
rotation $R(\omega)$ of Rodrigues' formula and the intrinsic matrix $K$,
$$
\hat u_i(\theta) = \pi\big(K\,(R(\omega) X_i + t)\big), \qquad \pi(x, y, z) = (x/z,\; y/z),
$$
and the pose minimizes $F(\theta) = \tfrac12 \lVert r(\theta) \rVert^2$ with $r = (u_i - \hat u_i)_{i=1..n} \in \mathbb{R}^{2n}$:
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
mean distance $\sqrt2$ in the image and $\sqrt3$ in the model); $K$ removed (normalized image coordinates); $K$ removed plus Hartley. The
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
not an estimate: from it LM reaches the minimizer (A6). The sign of $M$ was first taken from the determinant of its left $3\times3$ block, which flipped the face behind the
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
slope 2 and lose their advantage. Cholesky breaks down near $\kappa = \varepsilon^{-1/2} \approx 10^8$. Scaling the columns changes $\kappa$ but not the errors.
At realistic poses the scaled $\kappa$ is moderate and Cholesky is accurate enough and the cheapest. A seventh prediction, that a flat
face moving away would become degenerate, was refuted on a first look before the experiment; a second family (a face squeezed towards a
line) was added with its own prediction, written before it ran.

**Experiment.** Random matrices of prescribed $\kappa$ from 1 to $10^{14}$, with zero residual and with a residual ratio from
$10^{-6}$ to 10; the two face families; realistic poses. 60 trials per case. Errors are measured in the scaled norm.

![Relative error of the step against the condition number, for the three methods.](../results/A3/errors.png)

*Table 4.3. Median relative error of the step at zero residual, and time per step.*

| $\kappa(J)$ | Cholesky | QR | SVD |
|---|---|---|---|
| $10^2$ | $1.8\times10^{-13}$ | $1.5\times10^{-15}$ | $3.5\times10^{-15}$ |
| $10^4$ | $1.3\times10^{-9}$ | $5.7\times10^{-14}$ | $1.5\times10^{-13}$ |
| $10^6$ | $1.9\times10^{-5}$ | $7.3\times10^{-12}$ | $2.0\times10^{-11}$ |
| $10^8$ | 0.155 | $9.0\times10^{-10}$ | $2.1\times10^{-9}$ |
| $10^9$ | 17 (breakdown in 48%) | $7.0\times10^{-9}$ | $1.0\times10^{-8}$ |
| time, 60 rows, our code | 19 µs | 56 µs | 555 µs |
| time, 60 rows, NumPy/LAPACK | 4 µs | 10 µs | 9 µs |

**Verdict.** At zero residual the slopes are 1.98 for Cholesky, 0.93 for QR and 0.92 for SVD, as predicted. With a large residual
QR and SVD also rise to slope 1.86 and 1.87, as predicted, but they lose only the slope, not the advantage, against the prediction. At $\kappa = 10^6$ with a residual equal
to $\lVert J d\rVert$ they are still 34 times more accurate than Cholesky, and the factor is set by the residual: from $2\times10^6$ at a
residual ratio of $10^{-6}$ down to 1.2 at a ratio of 10. This is the second term of the QR bound in the table above, made visible.
Cholesky breaks down later than predicted: never at $10^8$, where its error is already 15%, and in 48% of cases at $10^9$.

Units alone are harmless. For a flat face moving away, raw $\kappa$ reaches $2\times10^8$ but the scaled $\kappa$ stays 3.7, and Cholesky
keeps an error of $4\times10^{-16}$. Scaling leaves Cholesky and QR unchanged and improves our Jacobi SVD by a factor of 3.8. A real
degeneracy (points near a line) makes the scaled $\kappa$ grow like the inverse width, and there Cholesky loses twice the digits. At
realistic poses the scaled $\kappa$ is about 5 and the median error of every method stays within $2\times10^{-15}$ (single trials up to $7\times10^{-15}$).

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
| Levenberg-Marquardt (LM) | $(J^\top J + \lambda D^2)\,h = -J^\top r$, accepted if $F$ falls | as GN, plus rejected trials | smoothness; a start in the basin of the wanted minimum |
| Gradient descent (GD) | $p = -\nabla F$, strong Wolfe line search | several $r$, some $J$ | scaled variables |
| Nonlinear CG, Fletcher-Reeves (FR) and Polak-Ribière+ (PR) | $p_k = -\nabla F_k + \beta_k p_{k-1}$, same line search, restart every 6 steps | as GD | as GD |
| ADAM | moment estimates of $\nabla F$, fixed rate | one $r$, one $J$ | a tuned rate |

LM uses Marquardt's scaling ($D$ = column norms of $J$) and Nielsen's update of $\lambda$. The first-order methods work on scaled
variables $D\theta$, with $D$ taken at the start: rotation (radians) and translation (centimetres) differ in units, and raw variables are
kept only as an ablation. The line search satisfies the strong Wolfe conditions with $c_1 = 10^{-4}$, $c_2 = 0.1$. ADAM's rate was tuned on
problems separate from the test ones. The common stopping rule is a scaled gradient $\lVert D^{-1} J^\top r \rVert < 10^{-8}$ px, with at
most 1000 iterations. A run succeeds when it ends within $10^{-3}$ degrees of the reference minimizer, which is LM started from the
true pose (a reference, not a certified global minimum).

**Prediction** (diary, 2026-11-25, before the code).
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
residual of landmark $i$ and $s$ a robust scale (1.4826 times the median of the absolute residual components, which assumes they are
centred at zero; updated at every pass). They are solved by
iteratively reweighted least squares (IRLS): weights $w_i = \psi(z_i)/z_i$ from the current residuals, then a weighted LM solve, until
the pose stops changing. Huber's loss ($c = 1.345$) is convex in the residual and grows linearly beyond $c$; Tukey's biweight ($c = 4.685$)
redescends to a constant, so far points get zero weight. The pose problem is not convex in any case, since the projection is nonlinear;
Tukey adds a nonconvex loss and makes the start matter even more. OpenCV's RANSAC, which searches among subsets of points
instead of reweighting them, is a reference outside the comparison. An IRLS pass whose inner LM fails is rejected (a fault found by
review 2, Appendix A).

**Prediction** (diary, 2026-11-25, before the code). Without outliers Huber loses at most 10%. With scattered outliers least squares
degrades at once while Huber stays below 2 degrees up to 20 or 30%, then fails. Clustered outliers break it earlier. Tukey does better at
high fractions but depends on the start. IRLS costs 3 to 6 times the iterations of least squares.

**Experiment.** 150 trials per case, 30 landmarks, 1 px noise, outliers from 0 to 50%, scattered or clustered. Each method starts 10
degrees from the truth and, separately, from the DLT, which has seen the outliers too. Least squares uses LM with the common rule of A4;
IRLS runs at most 5 LM iterations per pass with tolerance $10^{-6}$ and stops when the pose changes little.

![Top: median rotation error against the share of outliers, start 10 degrees from the truth. Bottom: share of errors over 5 degrees.](../results/A5/outliers.png)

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
start decides whether a nonconvex loss finds them. With 20% scattered outliers Huber costs 3.1 times the LM iterations of least squares, at the low end of
the prediction; the inner tolerances differ, so this ratio belongs to these settings, not to IRLS in general. At 20% scattered every loss constant tried, from 0.7 to 2 times the usual one, beats least squares. At 30% clustered the
result depends strongly on the constant (Tukey from 0.8 to 15.5 degrees).

**Choice.** Tukey from a good start when outliers are expected; Huber when the start is uncertain. Neither handles large clustered
occlusions: there RANSAC, a different idea, stays at 1 degree. A previous frame that itself had outliers was not tested as a start.

## 4.6 A6. Where to start: DLT, fixed pose, previous frame

**Problem.** In a video the previous pose is a free and usually close start. Whether it beats the DLT depends on how fast the head moves
and on what the DLT costs.

**Methods.** LM from three starts: the DLT of the frame, the previous pose (warm start), and a fixed frontal pose at 60 cm. When there is
no previous pose (the first frame), the warm start uses the DLT; after missing frames it keeps the last available pose. Only when the DLT
is unusable does it fall back to the fixed pose.

**Prediction** (diary, 2026-11-25, before the code). The warm start needs fewer iterations only for slow motion and ties at high speed.
It always wins on total time, because the DLT costs much more than LM. The fixed start works with more iterations. With 6 points the
DLT fails often and the warm start does not. After 0.5 s of lost frames the warm start needs more iterations but does not fail.

**Experiment.** Smooth head motions at 16 frames per second (the Sigillum median interval is 64 ms), peak speeds from 20 to 600 degrees
per second, 1 px noise; 20 motions of 100 frames per case; in the cases with gaps, three gaps of 8 frames (0.5 s) in each motion. A run fails when
it ends more than 0.1 degrees from the reference pose (A4 used $10^{-3}$ degrees, so the rates of the two steps are not the same measure).

![LM iterations against peak head speed, for the three starts.](../results/A6/iterations.png)

*Table 4.6. Mean LM iterations and median time per frame (30 points unless stated).*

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
needs more iterations (7.0 against 5.0 at 200 deg/s) and never fails in the 60 gaps of each case (20 motions, three gaps each).

**Choice.** The previous pose; when there is none, the DLT, with the fixed pose as its fallback. This is the path measured here, and the
one used on our recordings (A8, where it saves 1.3 iterations per frame).

## 4.7 A7. Knowing when a pose is unreliable

**Problem.** A downstream index should not trust a bad pose. The proposal suggested the condition number of $J$; Sigillum's current idea
is a threshold on the eye width in the image. Which score actually ranks poses by their error?

**Methods.** Scores of a fitted pose: raw and scaled $\kappa(J)$; the smallest singular value of the scaled $J$; the residual scale $s$;
the eye width; and the covariance angle, the root mean square angular error predicted by the local covariance (an RMS angle, not
the standard deviation of yaw),
$\sqrt{\operatorname{tr}\big(J_r C_{\omega\omega} J_r^\top\big)}$ with $C = s^2 (J^\top J)^{-1}$ for least squares. For Huber the
covariance is a sandwich $M^{-1} B M^{-1}$ in the local linearization of the residuals, with the scale and the threshold held fixed:
$M \approx \sum_i J_i^\top D\psi_i J_i$ (second derivatives of the residuals dropped) and $B \approx s_\psi^2 J^\top J$, which also assumes
independent scores with a common isotropic covariance. Its calibration is checked on the synthetic groups below. A bad
pose has a rotation error over 5 degrees; a score is judged by the area under its ROC curve (AUC). For the smallest eigenvalue of
the scaled $J^\top J$: Gershgorin's discs as a cheap bound, inverse power iteration (two starts, residual stopping rule), our SVD, and
LAPACK as reference.

**Prediction** (committed before the redone code, after reviews 1 and 2; the original A7 conclusions were withdrawn, Appendix A).
Two of these predictions had already been seen in the reviewers' results, and the diary marks them so: the AUC of the Huber covariance
(0.95 in review 1) and the iterations of inverse power (12 to 15 under the old rule).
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
camera and independent noise. Not as a fixed threshold across conditions. Section 4.8 shows that on our six takes this assumption does not hold.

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

**Prediction** (committed before any video was recorded, 2026-11-26; the calibration photos had already been taken and checked with
OpenCV, which gave the focal length 1449.7 px). Calibration within 1% of OpenCV on the focal length, held-out photos within
1 px. Agreement with MediaPipe within 5 degrees in yaw under 45 degrees, worse near the profile. The default camera changes yaw by under 2
degrees but distance by over 20%. Residuals 3 to 10 px, and the covariance angle too small. With the hand or phone over the face, Huber or
Tukey move the pose by over 5 degrees in at least a third of the frames. The previous-pose start needs fewer iterations than the DLT.

![Yaw of one take, our LM fit against MediaPipe's matrix; bottom, their difference (LM minus MediaPipe).](../results/A8/take.png)

*Table 4.8. Results on the recordings (medians unless stated).*

| Quantity | Value |
|---|---|
| Focal length, ours / OpenCV | 1449.7 / 1449.7 px (RMS 0.734 px both); held-out photos (camera from the other photos, pose of the left-out photo refitted) median 0.54, worst 1.51 px |
| Yaw within 5° of MediaPipe, clean frames under 45° | 100% (median difference 0.8°; profile 1.5°) |
| Default camera: yaw change, distance ratio | 0.41°, 1.23 |
| Residual per landmark, clean / occluded | 5.9 / 6.4 px |
| Still frames, frame by frame: yaw sd predicted by the covariance / jitter estimated from second differences | 0.94° / 0.11° |
| Lag-1 autocorrelation of the yaw second differences (independent noise: −0.67) | −0.46 |
| Landmark jitter while still, tracking (VIDEO) / frame by frame (IMAGE) | 0.05 / 0.34 px |
| Huber or Tukey over 5° from least squares, occluded frames (rounded share) | 0% |
| LM iterations, previous frame / DLT start (means; medians 6 / 7) | 6.18 / 7.47 |

**Verdict.** Our calibration matches OpenCV to the digits shown, as predicted. Held-out photos reproject with median 0.54 px but up to
1.51, so the 1 px bound holds for most photos, not all. Our yaw agrees with MediaPipe's within 5 degrees on all clean frames under 45
degrees. This is not a validation: both fit the same landmarks to the same canonical face. The default camera barely moves the angles but
puts the head 23% farther away, as predicted. The warm start saves 1.3 iterations per frame, as predicted.

Two predictions failed, and both failures matter for the project. The covariance does not describe the frame-to-frame variation: it
predicts a yaw standard deviation of 0.94 degrees on still frames, while the jitter estimated from second differences is 0.11; that
estimate does not see slow components. AR(1) noise does not explain the gap: the second differences have autocorrelation −0.46, AR(1)
noise never goes above −0.5, and at correlation 0.9 it would bias the jitter estimate by under 4 times, short of the factor 8 observed.
These checks do not rule out more general models of correlated noise. A slow or systematic error remains, visible in the
figure as a stepwise difference from MediaPipe; the data cannot tell which. A plausible hypothesis, not tested, is that MediaPipe's landmarks do not follow a rigid
canonical face. With the hand or phone over the face, the robust fits move the pose by over 5 degrees in none of the frames (to the rounding of
the share): the effect of the outliers simulated in A5 does not show. This does not prove that no landmark was wrong, nor rule out errors
common to all the fits. Another hypothesis, not checked, is that MediaPipe draws a plausible whole face even when part of it
is covered. Which pose is right cannot be told without a true pose. MediaPipe's tracking also smooths its landmarks seven times, so
consecutive frames are not independent.

**Choice and consequence.** On real MediaPipe landmarks: LM from the previous frame with the calibrated camera. The calibration matters
for distance, hardly for angles. Two synthetic motivations did not show on these six takes: robust fits never moved the pose by over
5 degrees, and the covariance angle did not describe the variation of the pose. Without a true pose we cannot say whether they would help; we can say that
A5 and A7 rest on a noise model that these landmarks do not follow.

# 5. Project B: the time series of the angles

**The problem.** Project A gives one pose per frame. Project B works on the resulting series of angles, $\theta(t_k)$, with three
properties that the textbook methods do not assume: the steps $h_k = t_{k+1} - t_k$ vary, frames go missing in runs, and the stored
angles have already been filtered. The end product is a distraction index, a time spent looking away weighted by a smooth score $g$,
$$
D = \int_{t_0}^{t_1} g\big(\theta(t)\big)\,dt, \qquad g(\theta) = \tfrac12\Big(1 + \tanh\frac{\sqrt{\theta^2 + 1} - 20}{2 \cdot 3}\Big),
$$
a smooth step at 20 degrees of $|\theta|$ (rounded by 1 degree so that $g$ has no corner; see B5), reported as $D/T$ with $T$ the time
covered. $D/T$ is the mean of $g$ over the window ($g(0) \approx 0.002$, $g(20) \approx 0.5$): a mean deviation score, not the exact share of
time over 20 degrees, and not a validated measure of distraction. Every step of B is a choice in computing it: how to fill the gaps (B2, B3), how to filter (B4a, B4b), how to integrate (B5), how
uncertain the result is (B6), and what it tells on real sessions (B7, B8).

## 5.1 B1. What the recorded series look like

**Purpose.** No method is compared here. B1 measures the Sigillum sessions so that the synthetic signals of B2 to B6 reproduce their
steps, gaps and noise, and it records the pitfalls of the data.

**Data.** 97 sessions of 3 people, 152 013 frames in 110 segments. Each record holds a timestamp, a scenario label (safe,
distracted, photographing, several viewers, none), whether a head was found, and yaw and pitch from MediaPipe's matrix, already filtered
by an exponential moving average $y_k = \alpha x_k + (1-\alpha) y_{k-1}$ with $\alpha = 0.5$. The raw angle is recovered as
$x_k = 2y_k - y_{k-1}$, which amplifies rounding and is valid only between consecutive frames. Sessions are split at restarts, negative
steps and breaks of over 1 s between consecutive records, and never interpolated across. The gaps measured below are gaps of the head:
from the last record with a valid head to the next one, with records without a head in between; they can be longer than 1 s.

**Prediction** (committed before the code, 2026-11-25). Over half of the gaps last under 0.25 s, but over half of the missing time is
in gaps over 1 s. The recovered yaw has noise under 0.5 degrees in safe frames, 2 to 4 times that of the stored yaw (2.68 for ideal
white noise). Consecutive frame intervals are almost uncorrelated. The session and frame counts and the share of frames without a
head were already known when this was written.

![Distributions of frame intervals and gap durations, all sessions.](../results/B1/distributions.png)

*Table 5.1. What the sessions show.*

| Quantity | Value |
|---|---|
| Frame interval, median (5% to 95%) | 64 ms (48 to 79 ms) |
| Correlation of consecutive intervals, median over sessions | 0.45 |
| Gaps up to 0.25 s: share of gaps / of missing time | 63% / 10% |
| Gaps over 1 s: share of gaps / of missing time | 11% / 76% |
| Yaw noise in safe frames, stored / recovered | 0.145° / 0.391° (median of the per-session ratios 2.58) |
| Frames without a head: safe / distracted / photographing | 15.7% / 42.5% / 34.5% |

**Verdict.** Gaps are short in number and long in time, as predicted: 63% of them last up to 0.25 s, but 76% of the missing time is in
gaps over 1 s. The recovered yaw has 0.39 degrees of noise in safe frames, 2.58 times the stored one, close to the 2.68 of white noise.
Consecutive frame intervals are correlated (0.45), against the prediction, so the synthetic generator correlates them through a
Gaussian copula (latent parameter 0.576, which gives that Pearson correlation). The finding that matters most for B is that missing frames depend on behavior: 42.5% of the frames are
without a head in distracted scenarios against 15.7% in safe ones. An index that ignores gaps will undercount distraction unless its rule
for gaps accounts for this (B5, B7). Scenario labels describe what the person was asked to do, not what they did at each frame.

## 5.2 B2. The spline system: Thomas, Jacobi, Gauss-Seidel, SOR

**Problem.** A cubic spline through $n$ samples, used to fill gaps (B3) and for high-order quadrature (B5), needs its second
derivatives $M_k$ from a tridiagonal system
$$
\tfrac{h_{k-1}}{6} M_{k-1} + \tfrac{h_{k-1}+h_k}{3} M_k + \tfrac{h_k}{6} M_{k+1} = \tfrac{x_{k+1}-x_k}{h_k} - \tfrac{x_k-x_{k-1}}{h_{k-1}},
$$
closed by natural ends ($M = 0$) or not-a-knot ends (continuous third derivative at the second and second-to-last knots).

**Methods.** Thomas' algorithm (Gaussian elimination without pivoting, two $O(n)$ sweeps); Jacobi; Gauss-Seidel; SOR with Young's
$\omega = 2/(1 + \sqrt{1-\rho_J^2})$. LAPACK's banded solver is the reference.

**Prediction** (committed before the code). Gershgorin bounds the Jacobi radius by 1/2 for any spacing, since each diagonal entry is
twice the sum of the off-diagonal ones. With uniform nodes Gauss-Seidel has radius $\rho_J^2 = 1/4$ and SOR with $\omega \approx 1.07$
about 0.07. To a residual of $10^{-12}$ that means about 40, 20 and 11 to 13 iterations: SOR halves Gauss-Seidel, and Thomas wins.
A long gap next to a not-a-knot end loses dominance and slows Jacobi.

**Experiment.** 28 and 298 unknowns; uniform, jittered (steps drawn from B1), with a gap in the middle or at an end; both end
conditions.

![Left: residual against iteration for one system with 300 jittered nodes. Right: time against size.](../results/B2/convergence.png)

*Table 5.2. Iterations to a relative residual of $10^{-12}$ and time per solve (298 unknowns, natural ends unless stated).*

| | Thomas | Jacobi | Gauss-Seidel | SOR | LAPACK |
|---|---|---|---|---|---|
| radius, uniform nodes (theory) | – | 0.500 | 0.250 | about 0.07 | – |
| iterations, uniform / jittered | direct | 39 / 39 | 25 / 25 | 21 / 21 | direct |
| Gauss-Seidel residual ratio per step (infinity-norm bound), uniform | – | – | 0.328 (0.333) | – | – |
| same, jittered | – | – | 0.327 (0.430) | – | – |
| time, 300 jittered unknowns | 135 µs | 245 µs | 2980 µs | 2758 µs | 14 µs |
| not-a-knot, gap at the end: iterations | direct | 39 | 25 | 27 | direct |

**Verdict.** Gershgorin's bound of 1/2 is attained (radius 0.500) and Jacobi takes 39 iterations, as predicted. Gauss-Seidel and SOR
take 25 and 21 instead of about 20 and 12. On uniform nodes Gauss-Seidel shrinks the residual by 0.328 per step, close to its
infinity-norm bound 1/3 and well above its spectral radius 1/4; on jittered nodes the ratio is 0.327 with a bound of 0.430. The iteration
matrices are not normal, so over a finite number of steps the residual can shrink more slowly than the radius says, depending on the
starting error; the radius governs only the asymptotic rate, and the bound does not set the ratio. NumPy's eigenvalues of these matrices even drift from the exact $\rho_J^2$. SOR
therefore saves 16% of Gauss-Seidel's iterations, not half, and the best $\omega$ of a scan gives 22 against 21 (uniform nodes). A long gap next to a
not-a-knot end raises the Gershgorin bound to 0.92, yet the Jacobi radius stays 0.500 and Jacobi still takes 39 iterations. SOR suffers
instead (27 against 21), because Young's formula assumes properties that this matrix does not have: it is only a candidate there. All
iterative solutions agree with Thomas within $10^{-12}$, and Thomas with LAPACK within $2\times10^{-16}$.

**Choice.** Thomas: a direct solution to rounding in two $O(n)$ passes, safe without pivoting because the matrix is strictly diagonally
dominant with both end conditions. The iterative methods are a lesson on non-normal convergence, not a practical option here. Our
vectorized Jacobi is slower than our Thomas up to 300 unknowns and about as fast from 1000 up, with no lasting advantage; LAPACK beats
both by an order of magnitude.

## 5.3 B3. Filling gaps: Lagrange, Newton, Chebyshev, splines

**Problem.** Short gaps can be filled from the samples around them. Which interpolant errs least, and up to what gap length is filling
meaningful at all?

**Methods.** Hold the last value; linear interpolation; polynomials through $k$ samples on each side (cubic $k=2$, degree 5 $k=3$,
degree 7 $k=4$), in Lagrange and Newton form; natural and not-a-knot splines over up to 2 s of context on each side of the gap. Chebyshev nodes illustrate the Runge
phenomenon; they need samples at chosen times, so they are possible only after resampling.

**Prediction** (committed before the code). Lagrange and Newton agree to rounding, and Newton adds a node in $O(n)$.
Equally spaced high degree shows Runge growth, Chebyshev nodes do not. With noise the cubic beats degree 5 and 7 on short gaps. Splines
and the local cubic are within 20% of each other up to 0.5 s; beyond 1 s every method errs by several degrees and linear is no worse
than splines. The next divided difference estimates the error within a factor 10 without noise and is useless with it.

**Experiment.** 300 synthetic head signals per case, one gap each from 0.1 to 4 s; noise 0, 0.05 and 0.4 degrees (white), and 0.4
degrees correlated (AR(1), 0.8) as a sensitivity test.

![Median RMS error inside the gap against gap duration, without noise and with white noise of 0.4 degrees.](../results/B3/gaps.png)

*Table 5.3. Median error in the gap (degrees); 95th percentile in brackets where shown.*

| Gap, noise | Hold | Linear | Cubic | Degree 7 | Natural spline |
|---|---|---|---|---|---|
| 0.4 s, none | 0.52 | 0.17 | 0.07 | 0.01 | 0.05 |
| 0.4 s, 0.4° | 0.72 | 0.43 (2.80) | 0.67 (2.31) | 2.02 | 0.80 |
| 0.4 s, 0.05° | 0.52 | 0.19 | 0.14 | 0.28 | 0.15 |
| 1 s, 0.4° | 1.99 | 1.60 (7.07) | 1.82 (5.89) | 12.4 | 2.25 |
| 2 s, none | 6.86 | 3.87 | 3.49 | 4.23 | 3.46 |
| 2 s, 0.4° | 6.74 | 3.81 | 4.38 | 71.8 | 4.90 |

Runge: with 21 equally spaced nodes the largest error is 60 on the Runge function and 94 degrees on 4 s of head signal; Chebyshev nodes
give 0.015 and 0.22.

**Verdict.** The algebra behaves as predicted. Lagrange and Newton agree to $10^{-14}$ with 8 nodes but only to $2\times10^{-4}$ with
64: on equally spaced nodes both are unstable at high degree. Adding a node costs Newton 23 µs against 48 for recomputing (64 nodes).
Runge's phenomenon appears on the head signal as on the textbook function, and Chebyshev nodes remove it. With noise, higher degree hurts,
as predicted (0.4 s gaps: cubic 0.67, degree 5 1.17, degree 7 2.02).

Not predicted: with white noise of 0.4 degrees, linear interpolation has the lowest median error at every duration tried (0.43 against
0.80 for the spline at 0.4 s). An interpolant through noisy samples reproduces their noise, and a higher degree amplifies it; the linear
one averages the least. The ranking depends on the noise: at 0.05 degrees the cubic wins at 0.4 s (0.14 against 0.19). And medians hide
the tails, where the cubic is better (95th percentile 2.31 against 2.80 at 0.4 s). Without noise the higher-order methods win on short
gaps, but the spline is not within 20% of the cubic, against the prediction. Beyond 1 s every method errs by degrees, because the
turns of the head inside the gap leave no trace in the samples. The divided-difference estimate is within a factor 10 of the actual
error in 96% of short noise-free gaps (median ratio 0.97). Its behavior with noise was not tested. With correlated noise (AR(1), 0.8),
added after review with a prediction partly seen in the reviewer's results, the cubic beats linear at 2 s but not at 1 s.

**Choice.** With noise near 0.4 degrees, linear interpolation for the typical case and a cubic if the worst cases matter; with smaller
noise, a cubic or a spline. Gaps over about 1 s should not be filled; B7 fills only gaps up to 0.5 s.

## 5.4 B4a. The EMA as an ODE: Euler, Heun, RK4, AB2, exact

**Problem.** The stored angles went through $y_k = \alpha x_k + (1-\alpha) y_{k-1}$. Read as a numerical method, this filter solves
the ODE $\tau y' = x - y$ (a first-order low-pass). The reading exposes what a fixed $\alpha$ does on irregular steps and across a hole.

**Methods.** On $\tau y' = x(t) - y$, with input known at the samples: explicit Euler; implicit Euler, which is exactly the EMA with
$\alpha = h/(\tau + h)$; Heun; RK4; Adams-Bashforth 2 with variable steps (started by Heun); and the exact solution for an input held
constant or linear between samples, computed in a form without cancellation.

**Prediction** (committed before the code). Orders 1, 1, 2, 4, 2 with the true input; RK4 falls to 2 when the input is linear between
samples. Stable for $h/\tau$ below 2 (explicit Euler, Heun), 2.79 (RK4) and 1 (AB2, at constant step); implicit Euler and the exact formulas always. A 1 s
hole with $\tau = 92$ ms makes the explicit methods blow up unless the filter restarts. The fixed $\alpha$ is implicit Euler with
$\tau = h$, so its time constant varies by about 25% with the jitter. With jitter the exact solution with linear input is closest to the
continuous filter, and implicit Euler the furthest among the stable ones.

**Experiment.** Orders on $x = \sin 2\pi t$, $\tau = 0.1$ s; stability from the amplification factor of $y' = -y/\tau$; 100 synthetic
signals with the jittered steps of B1, with and without a 1 s hole, against the continuous filter.

![Left: amplification factor against h/tau for each method. Right: one signal through a 1 s hole.](../results/B4a/stability.png)

*Table 5.4. Orders; stability on the negative real axis at constant step; RMS error against the continuous filter and absolute error of the first output after a hole against the noise-free signal (jittered steps, $\tau = 92$ ms).*

| Method | Order (true / linear input) | Stable for $h/\tau$ up to | RMS error, no hole | First output after a 1 s hole |
|---|---|---|---|---|
| explicit Euler | 1.00 / 1.00 | 2 | 0.195° | 7.8° |
| implicit Euler | 1.00 / 1.00 | ∞ | 0.151° | 0.4° |
| Heun | 2.01 / 2.01 | 2 | 0.104° | 40° |
| RK4 | 4.01 / 2.00 | 2.79 | 0.032° | 368° |
| AB2 | 2.00 / 2.00 | 1 | 0.087° | 10.6° |
| exact, linear input | 2.00 / 2.00 | ∞ | 0.028° | 0.4° |
| fixed $\alpha = 0.5$ | – | ∞ | 0.402° | 2.6° |

**Verdict.** Orders and stability limits are as theory gives (for AB2 the limit 1 holds at constant step; with variable steps its
stability also depends on the ratio of consecutive steps), and RK4 drops to order 2 when the input between samples is only linear:
the method cannot be more accurate than its data. A 1 s hole is one step with $h/\tau \approx 11$, not a sequence of steps. The first
output after it is wrong by the amplification factor at that $h/\tau$: 8 degrees for explicit Euler, 40 for Heun and 368 for RK4. The
prediction that the explicit methods blow up was wrong: one step outside the stability region is one amplified error, which then decays.
The RMS error from 1 s after the hole is back to 0.19 degrees. The fixed $\alpha = 0.5$ hides a time constant that follows the step:
48 to 79 ms (5% to 95%) read as implicit Euler, as predicted. With jitter, the exact solution with linear input is closest to the
continuous filter (0.028 degrees), then RK4 (0.032). Implicit Euler is not the worst (0.151): the held input and the fixed $\alpha$ are
(0.404 and 0.402), against the prediction.

**Choice.** The exact formula with linear input and a chosen $\tau$: stable at any step and second order. After long holes a restart
removes the spike but forgets the past; it was not tested with noise.

## 5.5 B4b. Local polynomial fits against the EMA

**Problem.** The EMA trades noise for delay. A local polynomial fit (Savitzky-Golay on irregular steps) can remove noise without delay
if it may wait half a window. How do the two compare, and how should the fit be computed?

**Methods.** Least squares polynomials of degree 2 or 3 over a sliding window of 0.2 to 1 s, centered (offline, output known half a
window later) or causal (up to the newest sample). Each fit is solved by the normal equations (Cholesky) or by QR, on raw or centered
time (centered and scaled by the half-width of the window). The exact filter of B4a with three values of $\tau$ and the fixed-$\alpha$
EMA are the alternatives.

**Prediction** (committed before the code). With raw times the normal equations lose digits after a few minutes; centering fixes it,
and QR does not need it. Centered windows have no delay but wait half a window; causal ones lag. At equal noise reduction a causal
degree-2 fit lags less than the EMA. Degree 3 removes less noise than degree 2 at equal window, with less bias on fast turns.

**Experiment.** 40 synthetic signals with 0.4 degrees of noise; noise left measured on unit white noise, fresh in every trial, and
compared with its expected value from the filter weights; delay by a least squares shift against the truth.

![Noise left against delay (the shift that best aligns the output with the truth, not the time before an output is available): each point is one method and setting.](../results/B4b/tradeoff.png)

*Table 5.5. Selected settings.*

| Method | RMS error against the truth | Noise left | Delay |
|---|---|---|---|
| EMA, fixed $\alpha = 0.5$ | 0.98° | 0.58 (theory 0.577) | 58 ms |
| exact filter, $\tau$ = 184 ms | 2.43° | 0.40 | 161 ms |
| centered, degree 2, 0.4 s | 0.26° | 0.62 | 0 (known 0.2 s later) |
| causal, degree 2, 1 s | 1.26° | 0.67 | 28 ms |

Digits lost with raw time (degree 3, 0.5 s window starting at $t_0$): the condition number of the Vandermonde matrix is
$2.4\times10^9$ at $t_0 = 10$ s and $1.4\times10^{24}$ at one hour. The normal equations err by $2\times10^{-5}$ at 10 s and break down
from 60 s on; QR errs by $3\times10^{-4}$ at one hour; with centered time both agree with NumPy to $5\times10^{-16}$.

**Verdict.** Centering is necessary even for QR, against the prediction: QR has $\varepsilon\,\kappa$ behavior, and $\kappa$ itself
reaches $10^{24}$. The noise left matches the value expected from the weights within 3.6% for every method, slightly more than the 3%
predicted after review. The EMA removes more noise than the centered fit (0.58 against 0.62), yet the fit is much closer to the truth:
0.26 degrees against 0.98 (0.96 on the samples where every method has an output). The EMA's error is
mostly lag (58 ms) on a moving head, not noise. Causal fits lag little (28 ms for degree 2 over 1 s) because they fit up to the newest
sample, but none of those tried removes as much noise as the EMA (best 0.67), so the comparison at equal noise could not be made.
Degree 3 leaves more noise than degree 2 at equal window in all six settings. An earlier version reported 0.47 of noise left for
both the EMA and the fit; it came from one noise realization reused in every trial and was corrected after review (Appendix A).

Short windows often have too few samples: degree 2 over 0.2 s gives an output on only 11% of the samples centered and 63% causal,
and those points appear in the figure; the recommended 0.4 s centered window has an output on 99%.

**Choice.** A candidate, not validated on real data: offline, centered degree-2 fits of about 0.4 s on centered and scaled time; online, a short
exponential filter.

## 5.6 B5. The index as an integral: trapezoid, Simpson, Romberg, adaptive

**Problem.** $D$ is an integral of a function known only at irregular samples, with gaps. How accurate must the rule be, and what decides
the error of $D/T$ in practice?

**Methods.** On the samples: the composite trapezoid and Simpson's rule for irregular steps (the quadratic through each pair of
intervals, with the last interval corrected from the last three points when their number is odd). On the natural cubic spline through
the samples: Romberg (trapezoids on $1, 2, 4, \dots$ intervals with Richardson extrapolation) and adaptive Simpson (recursive halving with
the error estimate $|S_2 - S_1|/15$). Three policies for gaps: ignore them (integrate over the covered time), fill them linearly, or count
them as looking away ($g = 1$). The reference is the integral of $g$ of the synthetic truth to $10^{-12}$.

**Prediction** (committed before the code, 2026-11-26). Trapezoid order 2 and Simpson 4 on uniform steps, Simpson 3 on irregular ones.
Romberg on the spline stalls near order 4, because the spline is only $C^2$ at its knots, and adaptive Simpson reaches $10^{-8}$ with
fewer evaluations. On noisy samples all rules agree within 1% of $D$, while noise changes $D$ by more. Gaps that depend on behavior, if
ignored, make $D$ over 20% too small; linear filling removes at most half of that bias.

**Experiment.** Orders on a smooth integrand over two intervals; Romberg against adaptive Simpson on the spline through one noisy
signal; 200 synthetic 30 s signals with noise of 0, 0.4 and 1 degree; gaps from a two-state chain whose chance of starting rises with
$|\theta|$ (more frames lost with the head turned, as B1 found), plus two other laws as a sensitivity check.

![Left: error of trapezoid and Simpson against the number of intervals, smooth piece. Right: Romberg and adaptive Simpson on the spline, error against the exact integral of the spline (not the synthetic truth) versus evaluations.](../results/B5/quadrature.png)

*Table 5.6a. Rules.*

| Quantity | Trapezoid | Simpson | Romberg (spline) | Adaptive Simpson (spline) |
|---|---|---|---|---|
| order, uniform steps, smooth piece (2.3 to 7.9 s) | 2.00 | 4.00 | – | – |
| order, random irregular steps, same piece | 2.33 | 3.28 | – | – |
| order per level 8 to 12, spline through one noisy 10 s signal | – | – | 5.5, 4.8, 4.3, 3.1 | – |
| evaluations to $10^{-8}$ / $10^{-10}$ | – | – | 4097 / 16385 | 3507 / 11099 |
| largest error of $D/T$ over 200 trials, 1° noise | 0.57 points | 0.67 | 0.59 | 0.59 |

*Table 5.6b. Gap policies: median signed error of $D/T$ (percentage points), trapezoid, noise 0.4°.*

| Law of the gaps (frames missing) | Ignore | Linear fill | Count as away |
|---|---|---|---|
| more likely with the head turned (15%) | −7.11 | −1.00 | +7.20 |
| independent of the yaw (14%) | +0.14 | −0.23 | +12.35 |
| more likely with the head near zero (16%) | +1.92 | −0.17 | +15.19 |

**Verdict on the rules.** On a smooth piece the orders are as predicted, and the $h^2$ term of Euler-Maclaurin,
$\frac{(b-a)^2}{12 n^2}|f'(b) - f'(a)|$, predicts the trapezoid error to within 0.1%. Three results needed more care than the
prediction gave them.

- *Endpoints.* On 0 to 10 s, where $g$ is flat at both ends, the trapezoid error falls 173 times from 80 to 160 intervals (apparent
  order 7.4) and reaches order 2 only on fine grids. The $h^2$ endpoint term there is $3.8\times10^{-6}$ against an actual error of
  $3.4\times10^{-4}$: the coarse grids have not yet resolved the narrow turns of the head, and no single term of the expansion explains
  them.
- *A corner.* With the plain $|\theta|$, Simpson loses its order: its error falls with a fitted slope of 2.6 against 4.4 for the
  rounded form, irregularly (it barely moves from 1280 to 2560 intervals, then drops 200 times), because the zero of $\theta$ falls at a
  different place in each grid. It still converges ($9\times10^{-12}$ at 40 960 intervals). Rounding $|\theta|$ by 1 degree is a choice
  of model that restores a smooth integrand.
- *Romberg* gains a falling order per level (5.5 to 3.1), not the growing order of a smooth integrand: the spline is only $C^2$ at its
  knots. Adaptive Simpson needs fewer evaluations, as predicted, but only slightly.

An error found by the final review belongs here, because it is a lesson about adaptive quadrature. Adaptive Simpson was first started
on the whole run. In one saved trial its first five points all fell on flat parts of the spline, the local test passed at once, and a
whole peak was never sampled: $D/T$ came out 0.24% instead of 19.1%. The local estimate $|S_2 - S_1|/15$ is not a global guarantee; it
only sees what it samples. Started at every knot of the spline, with a share of the tolerance proportional to each piece, it now agrees
with the other rules. Romberg had the same weakness through its early stop, and now tests its tolerance only once its step is below the
mean knot spacing.

On samples, with that fix, the four rules agree closely. At 0.4 degrees of noise the spread among them in one trial is 0.023 percentage
points in the median and 0.18 at worst over 200 trials; at 1 degree the worst is 0.22. Noise of 0.4 degrees moves $D/T$ by 0.034 points (median absolute change), also
small, so the prediction that noise matters more than 1% of $D$ was wrong.

**Verdict on the gaps.** With gaps that come with the head turned, ignoring them makes $D/T$ 7.1 points too small in the median
trial (38% of its average), as predicted. Linear filling brings the median error to −1.0 points, much better than the predicted half, though single trials range from
−5.4 to +1.4 points (5% to 95%).
Counting them as away overshoots by 7.2. The sensitivity check shows that this ranking belongs to the assumed law. With a similar share of
missing frames but gaps independent of the yaw, ignoring them is almost unbiased (+0.14 points), and counting them as away overshoots
by 12. Only linear filling keeps its median error within 1 point under all three laws.

**Choice.** On samples, the trapezoid: every rule is accurate far beyond the effect of the gaps, and it is the simplest. An adaptive
rule needs a start that sees every piece. The effort belongs to the gaps: fill the short ones, and decide on the long ones from why
frames go missing. These tests assume a reason rather than measure it.

## 5.7 B6. How uncertain is the index: Monte Carlo, antithetic variates, quasi-Monte Carlo

**Problem.** Angle noise makes $D/T$ random. Its mean and the probability that it crosses a level are integrals over the noise of every
frame in the window, formally in 148 dimensions. The probability has no simple structure and is a natural task for sampling. The mean
does: since $D/T$ is a fixed weighted sum of $g$ at each frame, its mean is a sum of one-dimensional integrals, which deterministic
quadrature could also compute. Here both serve as a benchmark for the samplers.

**Methods.** Plain Monte Carlo; antithetic variates (pairs $Z$ and $-Z$, same total number of evaluations); our randomized Halton
sequence (radical inverse in the first 148 primes, one Cranley-Patterson random shift per replicate, mapped to normals by the inverse
normal CDF). Scrambled Halton and Sobol sequences from SciPy were added after the final review as references. The noise is white, 0.4
degrees per frame (B1), on one 10 s window whose index sits near a threshold. Errors are root mean square over 100 replicates against
references from $2^{20}$ samples.

**Prediction** (committed before the code). Plain Monte Carlo error falls like $N^{-1/2}$ for the mean and for the probability.
Antithetic variates cut the variance of the mean by over 2 times but help little for the probability. Randomized Halton in about 160
dimensions has a slope between −0.5 and −0.8. The yaw noise produced by Project A at 1 px with 30 landmarks is between 0.4 and 1 degree,
so 0.4 degrees is optimistic.

![RMS error against the number of samples, for the mean of D/T (left) and the probability over its 90th percentile (right).](../results/B6/convergence.png)

*Table 5.7. Convergence (N from 16 to 16 384). Gains are ratios of mean squared errors, median over N; the ratio of RMS errors is
their square root (282 in mean squared error is about 17 in RMS).*

| Method | Slope, mean | Slope, probability | Gain in mean squared error, mean | Gain, probability |
|---|---|---|---|---|
| plain Monte Carlo | −0.51 | −0.49 | 1 | 1 |
| antithetic variates | −0.50 | −0.49 | 282 | 1.1 |
| our randomized Halton (one shift) | −0.77 | −0.48 | 0.08 | 0.1 |
| scrambled Halton, SciPy | −0.83 | −0.54 | 5.8 | 1.2 |
| scrambled Sobol, SciPy | −0.90 | −0.54 | 2937 | 2.1 |

**Verdict.** Plain Monte Carlo falls with slope −0.51 and −0.49, as predicted. Antithetic pairs cut the mean squared error of the mean
282 times, far beyond the predicted 2. A hypothesis consistent with this: at 0.4 degrees $D$ is almost linear in the noise, and opposite
samples cancel the linear term. For the probability, an indicator, the gain is 1.1, as predicted. The gain is not automatic: for an even
integrand the pairs would double the variance.

Our randomized Halton reaches a slope of −0.77, within the predicted range, but from far behind: its mean squared error is 12.5 times
that of plain Monte Carlo (about 3.5 times in RMS) over the range tried. The first verdict of B6 concluded that quasi-random points do not pay in this many dimensions.
The final review showed that the conclusion was wrong. Scrambled sequences in the same 148 dimensions gain 5.8 times (Halton) and 2937
times (Sobol), with slopes −0.83 and −0.90. At the largest $N$ their errors approach that of the reference itself, so these gains are if
anything too low. The dimension alone does not rule out quasi-Monte Carlo. A plausible reason it works here is that the mean of $D$ is a
weighted sum of functions of one coordinate each, an easy case for quasi-random points (and, as noted above, one that one-dimensional
quadrature could handle directly). What failed was our construction with one random
shift. The yaw noise from Project A is 0.35 to 0.45 degrees, so in this synthetic setting 0.4 degrees is not optimistic, against the
prediction. Real bias and correlated errors are not covered (A8 suggests both exist).

At this noise the index barely moves: 11.28% without noise, 11.29% on average with it, with a standard deviation of 0.11 points. With
the same marginal noise shared by the whole window instead of independent per frame, the spread is 0.32 points. The conclusion depends
on the noise model, and over a 10 s window both are small next to the gaps of B5. The "probability over the level" is the chance of
exceeding the 90th percentile of $D/T$ under noise, 10% by construction. It is a benchmark for the samplers, not the false alarm rate of
a real alarm.

**Choice.** For this window: antithetic pairs or a scrambled Sobol sequence for means of the index, plain sampling for probabilities.
One window and one noise model do not make a general ranking.

## 5.8 B7. The index on the Sigillum sessions

**Problem.** Do the choices of B2 to B6 matter on real data? With no true angle, the test is whether $D/T$ separates runs labeled
distracted from runs labeled safe.

**Methods.** A run is a contiguous stretch of one label lasting at least 5 s; 266 safe and 120 distracted runs from 3 subjects. Five
pipelines: (a) stored yaw, trapezoid, gaps ignored; (b) recovered yaw, gaps up to 0.5 s filled linearly, trapezoid; (c) as (b), smoothed
by the centered degree-2 fit and integrated by Simpson; (d) as (b), with missing frames counted as looking away, including at the edges
of a run; (e) exploratory, not predicted: as (d) on the larger of $|\text{yaw}|$ and $|\text{pitch} - \text{session median}|$. Each is
judged by its AUC over all runs, and by its balanced accuracy on each subject with a threshold chosen on the other two.

**Prediction** (committed before the code). With yaw alone the AUC is between 0.6 and 0.75; counting missing frames as looking away
raises it above 0.8; the quadrature rule changes $D/T$ by under 1% and the AUC by under 0.01.

![Left: ROC of the five pipelines. Right: D/T of pipeline (d) for safe and distracted runs.](../results/B7/sessions.png)

*Table 5.8. Separating distracted from safe runs.*

| Pipeline | AUC | AUC on the 342 runs scored by all | Balanced accuracy, threshold from the other subjects |
|---|---|---|---|
| (a) stored yaw | 0.530 | 0.532 | 0.58 |
| (b) recovered yaw, short gaps filled | 0.553 | 0.540 | 0.61 |
| (c) as (b), smoothed, Simpson | 0.553 | 0.538 | 0.61 |
| (d) as (b), missing counted as away | 0.609 | 0.548 | 0.67 |
| (e) as (d), with pitch (exploratory) | 0.665 | 0.624 | 0.70 |
| share of missing frames alone | 0.665 | 0.625 | – |

**Verdict.** With yaw alone the runs are barely separated (AUC 0.53 to 0.55), below the predicted 0.6 to 0.75. In distracted runs the
median index is only 0.5%: the yaw score stays low, so the head is rarely turned far (the index is not the exact share of time over
20 degrees). Counting missing frames raises the AUC to 0.609, not above
0.8. On the runs scored by every pipeline the gain over (b) shrinks to 0.548 against 0.540, so most of it comes from runs where the head
is almost never seen. The share of missing frames alone does better than any yaw pipeline (0.665). Smoothing and the quadrature rule
change nothing that matters: Simpson changes $D/T$ by 0.24% in the median run and the AUC by at most 0.0004, as predicted. These are
agreements between rules, not errors against a truth. Adding the pitch raises the AUC to 0.665, and to 0.624 on the common runs. A hypothesis from labels and angles, not checked on video, is that people
here look down at the phone more than aside. Thresholds chosen on two subjects give a mean balanced accuracy of 0.58 to 0.70 on the
third. With three subjects this is a weak test, and the index is far from a reliable alarm.

**Choice.** On these sessions the numerical variants tried (stored or recovered yaw, one smoothing, three quadrature rules) decide nothing.
What is measured decides: pitch and an explicit rule for missing frames, to be tested on more subjects. Centering the pitch on the median
of the whole session is an offline choice.

## 5.9 B8. Head and eyes on our recordings

**Problem.** B7 suggested that yaw misses how people look at a phone. Our recordings have what Sigillum lacks: full landmarks, including
the irises. Do pitch and the eyes separate phone cues from natural use?

**Methods.** On each of the six takes, LM poses as in A8. Eye direction from the iris position between the eye corners (horizontal) and
between the lids (vertical), averaged over both eyes. Each ratio is mapped to an eye angle by a straight line fitted on the first nine
screen targets, whose directions follow from the screen size and the head distance. The eye angle is the target direction minus the head
angle (yaw for the horizontal axis, pitch for the vertical one). The last nine targets, about four minutes later, measure the held-out
error. Five scores, each the logistic $g$ of an angle: yaw; $\sqrt{\text{yaw}^2 + \text{pitch}^2}$; head plus horizontal eyes; head plus
vertical eyes; head plus both. A score is averaged over each instructed stretch (24 phone cues, 30 natural stretches, the first 1.5 s
skipped) and judged by its AUC.

**Prediction** (A8 prediction 7, committed before any recording; gaze predictions 1 to 3, committed after the pilot take and before
the six takes analyzed here). Adding pitch separates the phone cues with
AUC over 0.8 while yaw alone stays under 0.7. The horizontal iris ratio follows the targets with correlation over 0.9, the vertical one
0.5 to 0.8. With the eyes only, the head pitch changes by under 10 degrees while the vertical ratio moves by over 3 standard deviations;
with the head, the pitch changes by over 20. (The prediction named MediaPipe's pitch; the results below use our LM pitch.) Head plus gaze gains at least 0.1 of AUC over head alone.

**Disclosure.** Gaze predictions 1 and 2 were partly seen before this evaluation, while checking the quality and compliance of the takes;
prediction 3 and A8 prediction 7 were not. No method or threshold was changed after those looks. After the final review the eye fit was
corrected, since yaw and pitch had been subtracted from the wrong axes, and the analysis was extended. The numbers here are those after
the correction.

![AUC of each score: over all instructions (filled), over frames (open), and per take (grey).](../results/B8/scores.png)

*Table 5.9. Phone cues against natural use, the same 54 stretches for every score.*

| Score | AUC over instructions | AUC over frames | AUC, first 1.0 / 2.5 s skipped |
|---|---|---|---|
| yaw only | 0.808 | 0.808 | 0.760 / 0.794 |
| yaw and pitch | 0.879 | 0.879 | 0.850 / 0.878 |
| head and horizontal eyes | 0.786 | 0.803 | 0.771 / 0.775 |
| head and vertical eyes | 0.958 | 0.958 | 0.951 / 0.967 |
| head and both eyes | 0.996 | 0.955 | 0.997 / 0.997 |

Eyes against the targets: horizontal correlation 0.926 to 0.992 in every take, vertical 0.11 to 0.72. Held-out error of head plus eyes,
horizontal: 1.0 to 3.5 degrees in five takes (head alone about 10), but 14.9 in take B 2 where the fit fails; vertical: 4.8 to 10.7
degrees, with a gain over head alone that varies by take, from 0.5 degrees (B 1) and 0.6 (B 2) to 7.3 (A 3).

**Verdict.** Yaw and pitch reach 0.879, over the predicted 0.8. Yaw alone already reaches 0.808, against the predicted under 0.7:
here people turned their heads towards the phone, unlike in the Sigillum sessions, and our cues were instructed, not spontaneous. Both
eye directions give 0.996 over instructions, a gain of 0.117 that meets the predicted 0.1. Over frames the gain is 0.076, below it. Per
take most scores already reach 1.00, and with two people and stretches that are not independent, a gain of this size cannot be told from
chance.

The two eye axes act differently, which was not predicted. The horizontal direction alone lowers the AUC to 0.786; the vertical one
alone raises it to 0.958. A hypothesis, not tested: in natural use the eyes move across the screen, which a horizontal angle counts as
looking away. The horizontal iris ratio follows the targets well, as predicted. The vertical one is weaker (under 0.5 in five takes of six),
perhaps because the lids move with the eyes. Asked to look at the phone with the eyes only, person A kept the head pitch still (−0.3 to
+2.7 degrees) and person B did not (+9.6 to +13.9). Even for A the vertical ratio moved by under one standard deviation, not over three:
on these takes it does not pick up eyes looking down. Looking with the head changed the pitch by 10 to 21 degrees, over 20 in only one
take.

**Choice.** Candidates for a phone cue on our takes: yaw and pitch, with both eye directions as a candidate addition; the horizontal
one alone does not help. The vertical iris ratio needs a better eye model, an eyeball fitted by least squares being a plausible next step,
not a tested one. Two people and instructed cues make this a demonstration, not a validation.

# 6. Across the two projects

**Validated against what.** Four kinds of reference appear in this report, and they support different claims. A synthetic truth
validates accuracy, but only for the model that generated it. A library (LAPACK, SciPy, OpenCV) validates an implementation, not a choice
of method: our calibration equals OpenCV's, which says our code is right, not that the camera model is. MediaPipe's own pose shares our
landmarks and face model, so agreeing with it (A8) shows consistency, not accuracy. Instructions and scenario labels (B7, B8) say what a
person was asked to do, not what they did. The strongest statements in this report are the synthetic ones; the real-data ones are
deliberately weaker.

**Conditioning, stability, uncertainty.** Three ideas that are easy to merge recur on both sides. Conditioning belongs to the
problem: Hartley's normalization (A2) and the scaling of $J$ (A3, A4, A7) change the numbers we compute, and A3 shows that units alone can
inflate $\kappa$ by seven orders of magnitude without making anything harder. Stability belongs to the algorithm: the normal equations
square $\kappa$, QR does not (A3), and centering time is needed even for QR when $\kappa$ itself reaches $10^{24}$ (B4b). Uncertainty
belongs to the data: a covariance turns noise into an error bar, and it is right only when the noise model is (A7 on synthetic data, A8
on real data, where it failed).

**What transferred to real data.** Some synthetic conclusions held on our recordings: LM from the previous frame is fast (6.2
iterations per frame on average), the calibration matters for distance and not for angles, and gaps matter more than quadrature (B5 and
B7). Two motivations did not show on the six takes (A8): robust fits never moved the pose much, and the covariance did not describe the
frame-to-frame variation. A comparison under a model is only as useful as the model.

**Where the error of the index comes from.** The pipeline was not measured end to end (section 7); the steps were tested separately,
each under its own conditions. In those tests the numerical errors are small: the inner step loses no digits at realistic poses (A3),
the solvers reach the reference minimizer from all but far starts (A4), and the quadrature rules agree within a fraction of a percentage
point (B5, B7). Angle noise moves the index by about a tenth of a point in one synthetic window (B6). Missing frames move it by several
points, and how depends on why they are missing (B5); on real sessions, what is measured (pitch, missing frames) decides far more than
any numerical choice (B7, B8). In these experiments the numerical methods are not where the application fails; they are what makes
that visible.

# 7. Limits

- **People.** Three people in the Sigillum sessions, two in our recordings. No real-data result is a population estimate, and per-person
  differences (B8, eyes only) cannot be separated from per-person habits.
- **Labels.** Scenario labels and instruction times, not annotations of behavior. The delay between an instruction and the movement was
  not measured; a fixed cut of 1.5 s was used and its sensitivity reported.
- **No true pose on real data.** Accuracy is established only on synthetic problems; on recordings we measure agreement, residuals and
  jitter.
- **Synthetic models are ours.** The noise and outlier models (A), the signal generator and the laws of the gaps (B) were chosen by us,
  partly from measured statistics. B5 shows how much a conclusion can depend on such a choice.
- **Timings** are of Python code on one machine. Counts of evaluations are the comparable measure.
- **Not covered.** The proposal planned a Monte Carlo propagation from landmark noise through the pose to the index; B6 propagates
  angle noise and checks the landmark-to-angle step separately, but not end to end. No neural networks or PINNs. Dense LU with pivoting
  is present only through the tridiagonal and rational reference solvers.
- **What the report cannot claim:** a validated accuracy of pose or gaze on real people; false alarm rates of any real system;
  thresholds that transfer between people, cameras or conditions; a general ranking of methods beyond the cases tried; that
  quasi-Monte Carlo is useless in high dimension; that MediaPipe's errors are systematic or free of outliers; independence of frames or of
  instructed stretches; blind confirmation of predictions that were partly seen.

# 8. Conclusions

**Project A.** For the pose of a head from 30 landmarks, the methods to use are LM with Marquardt scaling, started from the previous
frame or from a normalized DLT, with Cholesky for the inner step at realistic poses. In these experiments LM costs what Gauss-Newton costs near the
solution and reaches as far as the line-search methods from 150 degrees away. When outliers are expected, Tukey from a good start or Huber
otherwise; the sandwich covariance of a Huber fit ranks poses by their error on synthetic data, but no fixed threshold transfers, and on
the six real takes its noise model did not hold (A8).

**Project B.** For the index, Thomas' algorithm for the spline system, linear filling of short gaps at the noise level of the data, a
filter computed by the exact formula of its ODE, and the trapezoid on the samples. In the synthetic tests every rule integrates far more
accurately than the data allow, while the treatment of missing frames changes the index by several points. Antithetic pairs or a scrambled Sobol sequence estimate
its mean; our shifted Halton does not. On real sessions, pitch and missing frames carry more information than any numerical refinement
of a yaw-only index.

**Three findings** stand out. Expected winners lost in instructive ways: LM and nonlinear CG reached far beyond the predicted basin,
linear interpolation beat splines on noisy gaps, and an explicit integrator after a hole makes one amplified error rather than blowing up.
Synthetic conclusions transfer only as far as their models: on six real takes, the motivations for robust losses and the covariance did not show.
And the review process mattered: independent reviews found real errors in code, tests and claims, among them a trial where adaptive
quadrature missed a whole peak and a swap of axes in the eye model, and correcting them changed conclusions, not only numbers.

# Appendix A. Errors found and corrected

Each row was found, checked and corrected as recorded in the diary on the date given. Results in the main text are those after the
corrections.

| Step | Error | Found by | Effect | Correction | Date |
|---|---|---|---|---|---|
| A2 | Sign of the DLT matrix from the determinant of its left $3\times3$ block flipped faces behind the camera | author, while testing | 14% of noisy cases | sign from positive depth | 2026-11-25 |
| A4 | Line search stalled near the minimum with noise | author | first-order methods seemed to stall | decrease test tolerates $1000\,\varepsilon F$ | 2026-11-25 |
| A4 | FR without restart | reviews 1 and 2 | FR failed from 150° (47%) | restart every 6 steps | 2026-11-25 |
| A5 | IRLS reported convergence after a failed inner solve | reviews 1 and 2 | false successes | failed inner solves rejected | 2026-11-25 |
| A7 | Covariance without the right Jacobian of the rotation | review 2 | small bias at large yaw | right Jacobian | 2026-11-25 |
| A7 | Threshold and AUC mixed outlier groups | review 1 | the 0.965 mostly measured the presence of outliers | groups reported separately; conclusions redone | 2026-11-25 |
| A7 | Inverse power stopped without certifying accuracy | review 2 | worst error $4\times10^{-3}$ | residual rule, two starts | 2026-11-25 |
| A7 | "Huber covariance" was not that estimator's covariance | review 3 | calibration ratio 3.06 clustered | sandwich formula | 2026-11-25 |
| tests | 9 of 45 mutations caught | review 1 | weak tests | identity tests; 73 of 74 known mutations, later 97 of 98 (the last is equivalent) | 2026-11-25 to 26 |
| B4b | One noise realization reused in every trial | review of B1–B4 | noise left 0.47 instead of 0.58 | fresh noise, check from the weights | 2026-11-26 |
| B1 | Generator correlation and gap definition differed from the data | review of B1–B4 | gaps too long | latent correlation 0.576; measured definition | 2026-11-26 |
| B2 | Gauss-Seidel rate stated as a law; Young's ω stated too generally | review of B1–B4 | wording | measured rate; ω a candidate | 2026-11-26 |
| B5 | Adaptive Simpson missed a whole peak of the spline | final review | one trial 0.24% instead of 19.1% | start at every knot; Romberg's early stop guarded | 2026-11-27 |
| B5 | "Simpson stalls with \|yaw\|" and the $h^4$ explanation | final review | false explanations | lost order; pre-asymptotic grids | 2026-11-27 |
| B6 | Halton conclusion generalized to all quasi-Monte Carlo | final review | wrong recommendation | scrambled sequences added | 2026-11-27 |
| B7 | Holes at the edges of a run not counted as away | final review | AUC (d) 0.591 → 0.609 | window spans the whole run | 2026-11-27 |
| B7 | Pitch masked before filling | final review | (e) and (d) saw different holes | fill first, one mask | 2026-11-27 |
| B8 | Yaw and pitch subtracted from the wrong eye axes | final review | AUC head and eyes 0.950 → 0.996 | axes swapped back; ideal-sensor test | 2026-11-27 |
| A8 | Calibration LM ran to its limit at rounding level | final review | 100 iterations, overflow | stopping rules | 2026-11-27 |
| app | Private session angles served without names but without a switch | final review | exposure risk on a shared screen | off unless enabled | 2026-11-27 |
| B2, B4a | Measured correlation 0.45 passed where the generator expects the latent parameter | review of the report | jittered steps slightly less correlated; Gauss-Seidel bound 0.433 → 0.430, iterations unchanged | latent parameter 0.576 | 2026-11-27 |

# Appendix B. Coverage of the course

| Topic | Where | Depth |
|---|---|---|
| Floating point, truncation, cancellation | A1 (finite differences, Rodrigues), A3, B4b | measured optima and digit loss |
| Norms, condition numbers | A2, A3, A7, B4b | scaled against raw $\kappa$; $\kappa^2$ of the normal equations |
| QR, SVD, eigenvalues | A2 (our SVD), A3, A7 | implemented; checked against LAPACK |
| Direct methods: Cholesky, tridiagonal elimination | A3, B2 | implemented; dense pivoted LU not compared |
| Jacobi, Gauss-Seidel, SOR | B2 | radii, bounds, non-normal transients |
| Gershgorin, inverse power iteration | A7, B2 | a negative result for Gershgorin |
| Interpolation: Lagrange, Newton, Runge, Chebyshev | B3 | stability, cost, noise |
| Splines and least squares | B2, B3, B4b, A4, A5, A8 | natural and not-a-knot; linear and nonlinear LS; IRLS |
| Gradient methods, CG, ADAM | A4 | nonlinear CG with Wolfe search; scaling; restarts |
| Newton-type methods for nonlinear problems | A4 | Gauss-Newton and LM (not full Newton) |
| Quadrature: composite, Romberg, adaptive | B5 | orders, corners, endpoint effects, a failure of adaptivity |
| Monte Carlo, variance reduction, quasi-Monte Carlo | B6 | slopes, antithetic variates, Halton and scrambled sequences |
| ODEs: Euler, Runge-Kutta, multistep | B4a | orders, stability regions, variable steps, a hole |
| Neural networks, PINNs | – | not covered |

# Appendix C. Reproducing the results

```
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
.venv/bin/python -m pytest                        # 324 tests
.venv/bin/python -m nmproj run A4                 # any of A1-A8, B1, B2, B3, B4a, B4b, B5-B8, A4_tune
.venv/bin/python tools/mutations.py               # the 98 known mutations
.venv/bin/python -m uvicorn app.server:app        # the interactive pages, synthetic data only
```

A run overwrites `results/<step>/`; to compare with the saved results, run on a copy. Every experiment fixes its seed; all but A1 save
`report.json` (prediction, claims, tables, figures, recommendation) next to their data, and A1 saves a table and figures only.
B1 and B7 need the Sigillum sessions, whose folder is given in a local file that is not distributed. A8 and B8 need the recordings,
which never leave the recording computer; their capture uses a separate environment (`tools/requirements-capture.lock.txt`). The pages
show the private sessions only when the server is started with `NMPROJ_PRIVATE=1`. The full history of decisions, predictions and results
is in `DIARY.md`.

# References

- Hartley, R. (1997). In defense of the eight-point algorithm. *IEEE TPAMI* 19(6).
- Hartley, R., Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press.
- Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE TPAMI* 22(11).
- Nocedal, J., Wright, S. J. (2006). *Numerical Optimization*, 2nd ed. Springer.
- Madsen, K., Nielsen, H. B., Tingleff, O. (2004). *Methods for Non-Linear Least Squares Problems*. DTU.
- Kingma, D. P., Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR*.
- Huber, P. J., Ronchetti, E. M. (2009). *Robust Statistics*, 2nd ed. Wiley.
- Golub, G. H., Van Loan, C. F. (2013). *Matrix Computations*, 4th ed. Johns Hopkins.
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM.
- Trefethen, L. N., Embree, M. (2005). *Spectra and Pseudospectra*. Princeton.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice*. SIAM.
- Young, D. M. (1971). *Iterative Solution of Large Linear Systems*. Academic Press.
- Hairer, E., Nørsett, S. P., Wanner, G. (1993). *Solving Ordinary Differential Equations I*, 2nd ed. Springer.
- Savitzky, A., Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry* 36(8).
- Davis, P. J., Rabinowitz, P. (1984). *Methods of Numerical Integration*, 2nd ed. Academic Press.
- Owen, A. B. (2013). *Monte Carlo Theory, Methods and Examples*. Online book.
- Lugaresi, C. et al. (2019). MediaPipe: a framework for building perception pipelines. arXiv:1906.08172.
- Course notes, Numerical Methods for Scientific Computing, 2026/27.
