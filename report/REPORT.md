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

<!-- 4.0 The problem in one page: projection model, Rodrigues, residual r(theta), J analytic with the right Jacobian.
     Scaling of the columns of J (rotation vs translation units). -->

## 4.1 A1. The model and its Jacobian
<!-- Message: the analytic Jacobian is right, and finite differences show the truncation/rounding trade-off.
Figure: results/A1/jacobian_check.png (error vs h: forward slope 1, central slope 2, optimum near sqrt(eps) and eps^(1/3)).
No comparison of methods; it is the floating-point section of the syllabus. -->

## 4.2 A2. A linear start: DLT with and without Hartley normalization
<!-- Message: normalization fixes conditioning (sigma1/sigma11 1.3e4 -> 7.1) but not the noise error at 30 points;
it helps translation and at 100 points; 6 points are hopeless for a linear method (SQPnP as reference).
Figure: results/A2/noise.png. Table: to build from summary.csv.
Note: expectation, not prediction (A2 was run before the rule). -->

## 4.3 A3. The inner step: normal equations, QR, SVD
<!-- Message: kappa squared for Cholesky confirmed (slope 1.98 vs 0.93); the residual sets how much QR gains; at
realistic poses scaled kappa about 5 and Cholesky is the cheapest. Different units were harmless; true degeneracy is not.
Figure: results/A3/errors.png. Table: times (ours vs LAPACK). Hedge: timings are Python. -->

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
<!-- Message: Huber holds to 40% scattered outliers, not clustered ones; Tukey is better but depends on the start;
none handles 40% clustered from 10 degrees off (RANSAC as reference).
Figure: error vs share of outliers. Tables: every case; Tukey by start; constants of the losses. -->

## 4.6 A6. Where to start: DLT, fixed pose, previous frame
<!-- Message: the warm start saves iterations only for slow motion; most of its time gain came from our slow SVD.
Figure: iterations vs head speed. Tables: iterations and failures; time per frame; fixed start on hard frames. -->

## 4.7 A7. Knowing when a pose is unreliable
<!-- Message: the covariance angle of a Huber fit ranks poses well (AUC about 0.96), condition numbers do not; one
threshold does not transfer; a wrong face breaks the threshold, not the ranking. Inverse power and Gershgorin.
Figures: catching bad poses; what turning the head does. Tables: calibration of the predicted angle; scores' AUC;
smallest eigenvalue (inverse power 23 iterations, Gershgorin lower bound positive in 0% of cases).
History: conclusions withdrawn and redone after reviews (sandwich covariance) — Appendix A. -->

## 4.8 A8. The methods on our recordings
<!-- Message: our Zhang calibration equals OpenCV's; on MediaPipe landmarks LM from the previous frame works, but the two
synthetic motivations for robust losses and the covariance did not carry over: no outliers seen, covariance unrelated to
the frame-to-frame variation (0.94 vs 0.11 degrees).
Tables: calibration; pose vs MediaPipe by yaw (not a validation); default camera (distance +23%); residuals and jitter
(VIDEO tracking smooths 7 times; autocorrelation -0.46 and the AR(1) check); robust fits; starts.
Figure: results/A8/take.png (yaw of take A_1, ours vs MediaPipe, with instruction bands; the difference is slow and stepwise, not noise).
Must not claim: absolute accuracy, that the error is systematic (a hypothesis), that robust fits are useless. -->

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
