# Project Diary

Chronological log of decisions, results and changes. Source material for the report.

## 2026-11-25 - Planning

**Scope.** Both projects, one at a time: A, then B. Python. Scoped for one person, no deadline for now.

**Focus on comparisons.** The professor said that comparisons between methods are what matters.
Consequence: every comparison gets the same structure (prediction, experiment, verdict), and synthetic data becomes the main source.

**Sigillum inspected.** 97 sessions, 3 subjects, 152,013 frames; median dt 64 ms; head missing in 22.3% of frames
(42.5% in `distracted`, 15.7% in `safe`). Findings that differ from the proposal:
- Only features are stored, no landmarks or video: Project A cannot use these sessions.
- Pose is the MediaPipe matrix, not a PnP solution; the eye-width threshold affects gaze only.
- Stored yaw and pitch are already EMA-filtered (alpha = 0.5), so they are not raw measurements.
- The repository targets screen privacy, not driving.

Consequence: B uses the sessions with these limits; A uses synthetic data and new recordings.

**Why synthetic data.** Real data has no known true pose, so convergence order, error and outlier sweeps cannot be controlled.
Real data is used to choose realistic noise, jitter and gaps, and for final verification.

**BIWI dropped.** The official ETH archive and page returned 403 (the user also could not open them), the homepage 404.
The Hugging Face repository contains only a loader script pointing to ETH, and 10 same-named copies contain the same 3 files. The Kaggle copy returned 404.
Alternatives not adopted: fiducial markers (first proposed, then dropped as unnecessary given the focus on comparisons) and a phone IMU.
Consequence: no public benchmark and less variety of faces; numerical comparisons are unaffected.

**Recordings.** Planned, not yet made: 6 minimum by 2 people. First proposal was 12-16, reduced after the focus on comparisons.

**References.** OpenCV `solvePnP` validates our implementations; the MediaPipe matrix is a comparison in the final step of A. Neither is ground truth.

**Libraries.** Any allowed; compared methods still implemented from scratch, as stated in the proposal.

**Order of work.** Defined for A and B, see `CLAUDE.md`.

**Open points.** 3D face model and landmark subset; camera and calibration; experiment parameters for A; slides.

## 2026-11-25 - Documentation split

The comparison plan moved from `CLAUDE.md` to `PLAN.md` (more detail, one place to update). `TODO.md` added for the user's manual tasks.
This supersedes the pointer to `CLAUDE.md` under "Order of work" above.

## 2026-11-25 - Recording setup

Two computers with webcams are available (Mac and Windows), and both people consented to the recordings.
Preferred: both people on the same computer, so that a single calibration is enough. If each person uses their own,
each camera needs its own K, and person and camera effects cannot be separated. Comparisons between algorithms stay valid,
because all methods run on the same frames. Choice still open. Automatic framing must be off, since cropping changes K.

## 2026-11-25 - Camera choice

All recordings will use the Mac webcam, for both people: one calibration. Closes the choice left open above.

## 2026-11-25 - User interface

A UI is wanted both for our own exploration and for showing the work to the professor.
- Local web app (FastAPI, plain HTML/JS, Plotly, Three.js, KaTeX). Streamlit considered first, then dropped: limited visual control.
- Dark laboratory look, English. One page per step, built together with the step, not at the end.
- Two modes: Explore (single live case) and Results (saved experiments). Numbers in the report come only from command-line experiments.
- Final step of A uses recorded videos, so every method sees the same frames.
- Style mockup in `mockups/a4.html`, with invented values; awaiting approval.

## 2026-11-25 - UI style approved

The user approved the direction of `mockups/a4.html` for now; it can still change.

## 2026-11-25 - A1 done: projection, Jacobian, synthetic generator

**Model.** MediaPipe canonical face (468 vertices, cm), rotated by diag(1, -1, -1) so that omega = 0 is a frontal face.
Rigid landmarks only (no eyelids, brows, face oval, nothing below the nose). Nested sets of 6, 30 and 100 points, by farthest-point sampling.

**Parameters.** 640x480, focal 600 px. Sampled poses: yaw +-90, pitch +-40, roll +-30 degrees, distance 40-100 cm.
Noise 0-4 px, outliers 0-50%, scattered or clustered (a hand shifts nearby points together).

**Design remark.** The proposal expects degeneracy from large yaw. The face has depth, so this is not guaranteed with all points visible;
the loss may come from hidden points. The generator supports both cases, and the yaw sweep will use both. Not tested yet.
For A3, degeneracy will be built with few points, a flattened face and large distance.

**Cancellation.** (1 - cos t)/t^2 uses the half-angle form and (t - sin t)/t^3 a Taylor series for t < 0.3.

**Result.** Analytic Jacobian against finite differences, 200 poses: observed slopes 1.000 (forward) and 2.000 (central).
Best median difference 3.5e-8 at h = 5.6e-8 (forward) and 6.5e-11 at h = 1.0e-5 (central),
consistent with eps^(1/2) and eps^(1/3) for the best step. Rotation and projection agree with OpenCV.

**Limits.** Visibility is a back-face test; the nose hiding the cheek is ignored.

**UI.** First page (A1) built. Plots are static images for now, Plotly not needed yet. Three.js is vendored, the font is loaded online with a fallback.

## 2026-11-25 - A1 page: scene view replaces the rotatable head

The user asked what the rotatable head was for: it duplicated the image and looked like a pose control.
Replaced by a scene with the camera, the image plane, the head at its true distance and the projection rays.
Pixels on the plane are the observed ones, so noise and outliers show up as an offset from their ray. Drawing only, no change to the math.

## 2026-11-25 - A2 done: DLT with and without normalization

**Variants.** Pixels, pixels + Hartley, K removed, K removed + Hartley. Removing the known K is itself a normalization, so it was added.
SVD written from scratch (Householder QR + one-sided Jacobi), checked against LAPACK. OpenCV SQPnP as reference.

**Condition number.** sigma_1 / sigma_11: sigma_12 belongs to the solution and vanishes without noise.

**Results** (300 poses per case, same data for all variants):
- Conditioning: 1.3e4 to 7.1 with Hartley, 49 with K removed (30 points).
- Rounding, no noise, LAPACK, 30 points: median error 7.8e-11 deg (pixels) to 2.1e-13 (Hartley). As predicted.
  Our Jacobi SVD: 4.2e-13 to 1.4e-13. It is insensitive to column scaling, so the bad scaling of the raw data hardly hurts it.
- Noise: **prediction not confirmed at 30 points** (1 px: 4.48 vs 4.48 deg; Hartley better in 50% of trials).
  With 100 points Hartley wins (2 px: 10.8 vs 6.2 deg, better in 76% of trials). K removed does not help (better in 35%).
- 6 points: at 1 px about 95% of errors exceed 30 deg for every variant; SQPnP stays at 1.8 deg. So 6 points carry enough information,
  and the failure belongs to the 12-parameter linear formulation. Likely cause (not tested): it ignores the rotation constraints
  and minimizes an algebraic error on a shallow face.
- Hartley on pixels and on K-removed data give the same noise results: with equal focal lengths and no skew, the two differ by a similarity, which Hartley undoes.

**Bug-like choice fixed.** The sign of M was first taken from det(M). With noise it flipped the face behind the camera (14% of cases, 30 points, 4 px, Hartley).
Replaced by positive depth; experiment rerun. Failures fell from 28.0% to 25.7% in that case. Median results barely changed for 30 points.

**Consequences.** Default start for A4 and A6: K removed + Hartley, 30 or 100 points. With 6 points another start is needed.

**UI.** Page A2 added, shared code moved to `common.js`.

## 2026-11-25 - Correction to A2: what was predicted in advance

Before the experiment, `PLAN.md` only predicted "normalized much better conditioned". The prediction that the pose would be
less sensitive to noise, shown on the A2 page, was written after seeing the results. So "prediction not confirmed" at 30 points
refers to a common expectation, not to one recorded beforehand. The measured results are unchanged.

## 2026-11-25 - Verdicts checked by the code

Verdicts were typed by hand, so a rerun could silently make them false. Now sentences stay hand-written, numbers come from the data,
and each claim has a check that fails loudly. A2 converted, `verdict.txt` removed. The Results tab hides the sliders and shows date, seed and trials.

## 2026-11-25 - A3 predictions (written before any A3 code or run)

Step: min ||J d + r||. Methods: Cholesky on the normal equations, Householder QR, Jacobi SVD, all ours. Reference: exact rational arithmetic.

1. Consistent right-hand side: Cholesky error grows like eps kappa^2 (slope 2), QR and SVD like eps kappa (slope 1).
2. Cholesky breaks down (non-positive pivot) around kappa = eps^(-1/2), about 1e8.
3. Large residual: the least squares problem itself has sensitivity kappa^2, so QR and SVD also show slope 2 and lose their advantage.
4. Scaling the columns of J barely changes the error of any method, measured in the scaled norm; kappa(J) does change, so it overstates the difficulty.
5. At realistic head poses kappa (scaled) is moderate and Cholesky is accurate enough.
6. Operation count: Cholesky about half of QR, SVD the most expensive.
7. Degenerate family: flat frontal face, moving away while the focal length keeps the image size fixed. kappa should grow with distance,
   because perspective fades and the two out-of-plane rotations become invisible at first order.

## 2026-11-25 - A3 prediction 7 refuted, second family added

First look at the telephoto family, before the experiment: kappa(J) grows from 7e1 to 1e8 with distance, but the scaled kappa stays between 1.4 and 3.8,
even for a flat face. The growth comes only from the units of the columns. The initial argument was wrong: at first order around a tilted pose
the out-of-plane rotations remain visible.

New family, with a real degeneracy: landmarks squeezed towards an oblique line. **Prediction, written before running it:**
the rotation about the line becomes invisible, the scaled kappa grows like 1/width, and errors follow predictions 1 and 2 in terms of the scaled kappa.
The telephoto family is kept as a test of prediction 4.

## 2026-11-25 - A3 done: Cholesky, QR and SVD for the Gauss-Newton step

All methods ours, errors in the scaled norm against exact rational arithmetic, 60 trials per case. Against the predictions:

1. Confirmed. Zero residual slopes: Cholesky 1.98, QR 0.93, SVD 0.92.
2. Partly. No breakdown at kappa 1e8 (but error already about 15%), 48% at 1e9. The estimate was one order early.
3. Partly. With residual equal to ||J d||, QR and SVD slopes rise to 1.86 and 1.87, but they stay 34 times more accurate than Cholesky at 1e6.
   They lose the slope advantage, not all of the accuracy advantage.
4. Mostly confirmed: Cholesky and QR unchanged, but scaling improves Jacobi SVD about 4 times. Units alone are harmless (kappa 2e8, error 4e-16 for Cholesky).
5. Confirmed. Realistic poses have scaled kappa near 5 and errors of a few 1e-15 at most.
6. Confirmed in order. 60 rows: about 19, 50 and 550 microseconds in our Python code (implementation dependent).
7. Refuted, see above. The second family (line) behaves as predicted: scaled kappa grows like 1/width below width 0.1.

**Consequences.** Cholesky for realistic poses, QR near degeneracy; A4 uses Cholesky. A7 must use the scaled kappa.
Realistic poses here use all points; the effect of hidden points is left to A7.

**Note on checks.** The thresholds in the A3 and A2 verdicts were set after seeing the data: they guard reruns, they are not tests of the predictions.

## 2026-11-25 - A4 design and predictions (written before any A4 code or run)

The user asked to continue alone up to the point where they are needed (A8 at the latest).

**Design.** Pure Gauss-Newton, LM (Marquardt scaling), gradient descent, CG-FR and CG-PR+ (same strong Wolfe line search), ADAM.
First-order methods work on scaled variables D theta, D = column norms of J at the start; raw variables are an ablation.
One stopping rule for all: scaled gradient D^-1 J^T r below 1e-8 px, at most 1000 iterations.
ADAM learning rate tuned on separate problems. Success: within 1e-3 deg of the minimizer (LM from the true pose).
Starts: truth rotated by 5 to 150 degrees about a random axis, translation perturbed by up to 10% of the distance. Points behind the camera give F = infinity.

**Predictions.**
1. Zero residual: GN and LM have order about 2. First-order methods are linear.
2. With noise GN becomes linear, with a small ratio that grows with the residual (largest with outliers).
3. Scaled variables, kappa about 5: GD needs a few hundred iterations. Raw variables, kappa about 90: GD does not converge in 1000.
4. CG takes a few tens of iterations; PR+ at most as many as FR.
5. ADAM with a constant rate does not reach 1e-8 px in 1000 iterations.
6. Basin: LM at least as large as GN for starts beyond 45 degrees; line-search methods comparable to LM; nobody is reliable beyond 90.
7. The relative change of F is the worst stopping criterion for GD: it stops early.
8. GN and LM need at least 10 times fewer evaluations than first-order methods.

## 2026-11-25 - A4 done: solver comparison

100 trials per case, same pose and axis across angles and noise. Numbers and checked claims in `results/A4/report.json`. Against the predictions:

1. Partly. GN order 2.03. LM only 1.14: Nielsen's damping falls by at most 3 per step, so its ratio falls like 3^-k.
   Tested: dividing the damping by 100 on success gives order 2.04.
2. Confirmed. GN ratio 0.009 (1 px), 0.019 (4 px), 0.088 (20% outliers).
3. Confirmed. GD: 199 iterations scaled; raw variables 1% success.
4. Confirmed. FR 45, PR 37.
5. Refuted. After tuning, ADAM stops by the rule in 99% of runs (432 iterations). The constant rate does not prevent it here; why was not studied.
6. Refuted in part. LM (99%) and PR (100%) still succeed from 150 degrees. GN drops to 19% (failures are divergence), FR to 36%
   (all failures hit the iteration limit). GN is fine up to 90 degrees.
7. Confirmed for all first-order methods: the relative F rule stops GD 4e-3 degrees away, against 6e-7 with the gradient rule.
8. Confirmed: 12 evaluations for GN and LM, 214 for the best first-order method (factor 18).

**Fixes on the way.** (a) With noise the first-order methods first seemed to stall: below sqrt(eps F) the cost is flat to rounding and the line search
failed. Now the decrease test tolerates 1000 eps F and trusts the slope. (b) ADAM's rate was tuned on separate problems (10 px scaled, 0.3 raw).

**Consequence.** LM is the default solver for A5 to A8.

**Limit.** 30 points and all visible. The order estimate uses few points per run (median over 100 runs).

## 2026-11-25 - A5 and A6 predictions (written before their code)

**A5, LS against Huber (IRLS).** Weight per landmark min(1, c s / |r_i|) with c = 1.345 and s from the MAD of the residual components, updated each pass; LM inside.
To separate robustness from the start, both begin 10 degrees from the truth, and again from the DLT (which sees the outliers too).
1. No outliers: Huber loses little, median error within 10% of LS.
2. Scattered outliers: LS degrades at once; Huber stays below 2 degrees up to 20 or 30%, then fails.
3. Clustered outliers: Huber breaks earlier than with scattered ones, because the displaced points agree with each other.
4. A redescending loss (Tukey) would do better at high fractions but depends on the start. Added as a third method.
5. IRLS costs 3 to 6 times the iterations of LS.

**A6, warm start.** 16 fps (Sigillum median 64 ms), smooth motions with peak speed 20 to 600 deg/s, 1 px noise, LM. Starts: DLT, previous pose, fixed frontal pose.
1. Warm start needs fewer LM iterations than DLT only for slow motion; at high speed they are equal.
2. Total time favours warm start always, because the DLT itself costs much more than LM.
3. The fixed frontal start also works thanks to LM's large basin (A4), with more iterations.
4. With 6 points the DLT start fails often; the warm start does not.
5. After lost frames (0.5 s) the warm start needs more iterations but does not fail.

## 2026-11-25 - A5 done: LS, Huber and Tukey

150 trials per case, 30 landmarks, 1 px noise. Against the predictions:
1. Confirmed: without outliers Huber is 1.4% worse than LS (0.61 vs 0.60 degrees).
2. Confirmed, slightly pessimistic: LS is at 4.9 degrees with 5% outliers; Huber stays at 1.1 at 30% and 2.0 at 40%, fails at 50% (61% over 5 degrees).
3. Confirmed: clustered outliers break Huber at 30% (75% over 5 degrees).
4. Confirmed: Tukey is better at high fractions, and with clustered outliers at 30% it depends on the start (1.4 degrees near, 10.6 from the DLT).
5. Confirmed at the low end: Huber needs 3.1 times the LM iterations of LS (20% scattered).
Not predicted: OpenCV RANSAC beats all of them from 30% clustered on. RANSAC is a different idea (search among subsets), not part of the comparison.
The DLT start matters little for LS and Huber, despite having seen the outliers.

## 2026-11-25 - A7 predictions (written before its code)

Bad estimate: rotation error over 5 degrees. Poses with yaw from 0 to 90, all points or only visible ones, noise 0.5 to 4 px, 0 or 20% outliers. LM solution.
Scores: raw kappa, scaled kappa, sigma_min of the scaled J, residual scale s, covariance angle (s times the root of the trace of the rotation block
of (J^T J)^-1), eye width in the image (current Sigillum idea, applied to pose as a comparison).
1. The covariance angle is the best, because it uses both geometry and residuals. Any kappa alone misses the noise and the outliers.
2. Raw kappa is worse than scaled kappa.
3. Eye width has an AUC near 0.5 to 0.6 for pose: it follows yaw and distance, not the actual error.
4. Yaw alone with all points visible does not degrade the scaled kappa much; hidden points increase it.
5. Inverse power iteration reaches 1e-8 relative accuracy on lambda_min in under 20 iterations in most cases.
6. The Gershgorin lower bound on the scaled J^T J is positive (informative) in under 20% of cases.

## 2026-11-25 - A6 done: warm start

20 motions of 100 frames per case. Against the predictions:
1. Partly. Warm start has fewer iterations than DLT at 20 deg/s (4.46 vs 4.85), but more at high speed (5.91 vs 4.85 at 600), where equality was predicted.
2. Confirmed: 0.46 ms per frame against 2.94. The DLT costs more than LM in our code (its Jacobi SVD is in Python loops).
3. Confirmed: fixed frontal start, about 6.1 iterations at any speed, no failures.
4. Refuted: with 6 points the DLT start fails in only 1.5% of frames. The DLT poses are bad (A2), but LM's basin recovers most of them, with 2 times the iterations.
5. Confirmed: after a 0.5 s gap more iterations, no failures.
Failure here means ending away from the minimizer. It is not a tracking test with outliers.

## 2026-11-25 - A7 done: reliability

6400 cases. Against the predictions:
1. Confirmed over all cases: covariance angle AUC 0.965, residual scale 0.939, kappa alone about 0.54. At fixed noise the residual scale is useless.
   The covariance is weaker with outliers (0.731). Without outliers its rms ratio to the actual error is 0.98.
2. Not confirmed. Raw kappa is ahead at 2 px (0.971 vs 0.933, but only 9 bad poses), scaled ahead at 4 px (0.775 vs 0.758).
   Raw kappa also carries distance, which matters for the error: a possible reason, not tested.
3. Confirmed over all cases (0.53), but at fixed noise it reaches 0.91 (2 px, 9 bad poses) and 0.65 (4 px).
   Sigillum uses the eye width for gaze, so this is a comparison of ideas, not an evaluation of Sigillum.
4. Confirmed: scaled kappa 4.0 at yaw 0 and 2.9 at 90 with all points; 7.5 with only visible points. This answers the question left open in A1.
5. Refuted: inverse power needs a median of 41 iterations.
6. Confirmed, beyond expectation: Gershgorin's lower bound was never positive. The preliminary check in the proposal says nothing for these matrices.

**Consequences for the proposal.** The reliability criterion should be the covariance angle, not kappa; Gershgorin is worth reporting as a negative result.

**Stop.** A8 needs recordings from the user. B was not started, so that A can be reviewed first.

**Note.** A verdict claim with no numerical check ("Covariance angle for the reliability test", "Huber for moderate occlusions") is a recommendation, not a result.

## 2026-11-25 - Independent review planned

The user cannot validate the theory alone, and one author wrote code, tests and verdicts. `REVIEW_BRIEF.md` is the assignment for a separate reviewer, who writes `REVIEW.md`. Not yet run.

## 2026-11-25 - Two independent reviews started

Reviewer 1: a separate agent started by the author agent, on a copy. Reviewer 2: an external AI chosen by the user, on another copy.
The copies leave out `CLAUDE.md` and `TODO.md`, and the reviewers do not see each other. Reviewer 1 belongs to the same model family as the author.

## 2026-11-25 - Review 1 received (not yet acted on)

Report in `reviews/REVIEW_1.md`, scripts in `reviews/evidence_1/`. Formulas and solvers recomputed and found correct; experiment design and some
verdicts criticized, A7 judged not reliable. Two serious or medium points confirmed by the author so far:
- A7: the rule "covariance above 2.5 degrees" rejects 382 of 382 good poses when outliers are present. The reported 29% hid this.
  The outlier flag alone has AUC 0.925, so the 0.965 mostly measures the presence of outliers.
- Tests: with `step_qr` and `step_svd` both replaced by Cholesky, all 98 tests still pass.
The A7 recommendation is suspended. Nothing is changed until review 2 arrives, so that both reviewers judge the same code.

## 2026-11-25 - Review 2 received (not yet acted on)

`reviews/REVIEW_2.md`, by an external AI (GPT, chosen by the user), scripts in `reviews/evidence_2/`. Both reviews find the formulas of the solvers correct and
the saved numbers reproducible, and both criticize A7 and the tests. Review 1 calls A7 "not reliable", review 2 "reliable with reservations".
Points rechecked by the author with new scripts, all confirmed unless noted:
- IRLS reports convergence when its inner LM diverged at the start (both Huber and Tukey).
- The "covariance angle" misses the right Jacobian of the rotation: at yaw 90, observed 0.0916, code 0.0995, corrected 0.0919 degrees.
- Inverse power: 61 median iterations with a centered head, 12 off axis. The stopping rule does not certify accuracy: worst relative error 4.2e-3, 14 cases at the limit.
- FR with a restart every 6 steps: 100% success from 150 degrees, against 32% without (60 cases).
- Tukey started from Huber, clustered 30%: 9.5 degrees against 1.2. Tukey from the truth at 40%: 0.9.
- DLT time 2.3 ms with our SVD, 0.09 ms with LAPACK.
- A face 20% wider than the model: 5.8 degrees of error, 0.7 predicted. The score is blind to model errors.
Conclusions withdrawn until redone: A7 threshold and recommendation, A7 "inverse power refuted", A5 final advice, A4 claim on FR, A6 time advantage as a general result.
Not reproduced to the same extent: LM with translation off by up to 50%. Review 1 reports 90% for LM and 99% for PR at 150 degrees (100 cases);
the author finds 98% for both (150 cases, other seed), and 100% at 15 and 90 degrees. To be settled with more cases.
Not rechecked yet: the remaining points of both reviews.

## 2026-11-25 - Corrections after the reviews: plan and predictions (committed before the code)

The user agreed to local commits; predictions are now committed before the code they concern. Reviewers' results already seen are marked (seen).

**Code.** Wolfe search reports when it falls back to an Armijo step and evaluates gradients only when needed; CG restarts every 6 steps
(no restart kept as ablation); IRLS rejects failed inner solves; covariance uses the right Jacobian; inverse power stops on the residual,
uses several starts and reports whether it converged. Claims without a check become separate "recommendations".

**A2.** The quantity is renamed "sigma_1 / sigma_11". Translation errors added (seen: Hartley halves them at 30 points, 4 px).

**A3.** Residual ratio varied from 1e-6 to 10 (seen: the advantage of QR goes from 5e6 to 2). LAPACK timings added.

**A4.** (a) FR with restart succeeds from 150 degrees (seen). Prediction: FR and PR then need similar iterations at 15 degrees.
(b) Translation off by up to 50%, 300 cases: LM between 90 and 100% at 150 degrees, PR at least as good.
(c) With lazy gradients GN and LM still need at least 10 times fewer evaluations than the best first-order method.

**A5.** Added: Tukey from Huber (seen: worse), Tukey from the truth, constants varied by factors 0.7 to 2.
Prediction: the ranking LS < robust methods survives every constant at 20% scattered; clustered 30% depends strongly on it.

**A6.** DLT timed with LAPACK (seen: 0.09 ms). Harder independent frames: yaw up to 85, 40 to 100 cm, off axis.
Prediction: the fixed start fails in under 1% of frames with 30 points and in up to 5% with 6.

**A7, redone.** Off-axis heads; LS and Huber with weighted covariance; groups reported separately; threshold chosen on separate seeds;
faces 0, 5 and 10% wider than the model; bootstrap intervals over trials.
1. With Huber the covariance reaches AUC at least 0.85 inside the outlier group (seen: 0.95 for review 1).
2. One fixed threshold does not transfer: chosen on a mix, it rejects over 50% of good poses in at least one group.
3. The score barely changes with a wrong face while the error grows: with a 10% wider face AUC drops below 0.8.
4. Off axis the inverse power has a median under 20 iterations to a residual of 1e-6 (seen: 12 to 15 to the old rule).
5. Its speed advantage over our SVD, averaged over the same matrices with the cost of forming S, is under 5.

**Tests.** The 45 mutations of review 1 and the 4 of review 2 become a script. Target: every non-equivalent one caught.

## 2026-11-25 - Corrections done (A2 to A7), results against the committed predictions

**Tests.** 161 tests. Of 51 injected errors (both reviews plus a few of ours, `tools/mutations.py`) 50 are caught; the last one changes nothing.
Before: 9 of 45 according to review 1. Caveat: the tests were written knowing the list, so this does not measure unknown errors.

**A2.** Wording: sigma_1/sigma_11, rotation apart from translation. **A3.** Advantage of QR from 2e6 (ratio 1e-6) to 1.2 (ratio 10); LAPACK timings added.
**A4.** (a) Confirmed: FR and PR both take 31 iterations with restart. (b) Confirmed: with translation off by 50%, LM 93.7% and PR 98.7% from 150 degrees.
Review 1 was right in direction; the earlier 98% of the author was a smaller sample. (c) Confirmed: 152 evaluations against 12 (factor 13; it was 18).
Scope of the Wolfe defect: 0 fallback steps in the checked runs.
**A5.** Confirmed: every constant beats LS at 20% scattered; clustered 30% spans 0.8 to 15.5 degrees for Tukey. Advice rewritten.
**A6.** Refuted, in the good direction: on hard frames the fixed start fails in 0% (30 points) and 0.05% (6 points), well below the predicted bounds.
The bound was not tested with outliers.
**A7.** 1 confirmed (0.947 and 0.938). 2 confirmed (99% and 53%). 3 refuted: the AUC stays at 0.90 and above, it is the threshold that fails
(0% and 42% of 25 and 31 bad poses). 4 refuted narrowly: 23 iterations per start. 5 confirmed: 1.2 times faster, and LAPACK beats both by far.
The old A7 conclusions (2.5 degree threshold, 0.965, "6 times faster") are withdrawn.

**Open.** Landmark rigidity, wrong intrinsics, real data (A8). Predictions of A1 to A6 cannot be proven to precede their results; A7's are in the commit before its code.

## 2026-11-25 - Second review by the external AI prepared

`REVIEW_BRIEF_2.md`: checks the corrections, with its own new errors injected. Not yet run.

## 2026-11-25 - Second external review (reviews/REVIEW_3.md) and predictions for its corrections

No serious problem. Of its 8 earlier findings: 5 fixed, 3 partly. New ones: the "Huber covariance" s^2 (J^T W J)^-1 is not the covariance of that
estimator (R1); 15 of its 20 new injected errors survive our tests, mostly in the experiments (R2); some claim checks are weaker than their
sentences (R3); the eigenvalue timing uses other matrices than the sweep (R4). The earlier 50 of 51 was on a list known to the author.

Planned: sandwich covariance M^-1 B M^-1, with M the derivative of the Huber estimating equation and B = s_psi^2 J^T J; calibration per group;
timing on matrices of the sweep; stronger claims; tests for each survivor. Predictions, committed before the code:
1. Sandwich: rms(error)/rms(predicted) between 0.9 and 1.15 without outliers and with scattered ones.
2. Clustered: above 1.3 anyway, because the displaced points bias the fit.
3. The AUC of the sandwich stays within 0.03 of the old score in every outlier group.

## 2026-11-25 - Corrections after the second external review

**R1.** Sandwich covariance for Huber, checked against finite differences of the estimating equation and by simulation. Committed predictions, all confirmed:
rms(error)/rms(predicted) 0.94 without outliers, 1.08 scattered, 2.00 clustered (former score 1.03, 1.18, 3.06; least squares 0.95, 1.10, 2.08).
AUC 0.955 and 0.963 (former 0.947 and 0.938). A wrong face 10% wider: 1.80. So the number is calibrated only for independent errors and the right face.
The ratio here is rms over rms; review 3 used the rms of single ratios for some figures.
**R2.** All 20 of its errors are now caught; with the earlier ones 73 of 74, the last being equivalent. Again a known list.
To measure the rest, random errors in methods and problems (seeds fixed before looking): 77 of 120 caught; after adding tests for what
that run showed, a new seed gives 92 of 120 (77%). Many survivors are scenario values or rare branches. The tests are not complete.
**R3.** Checks now cover the clauses listed by the reviewer. One sentence became false on rerun and was caught by its check (53% to 39%).
**R4.** Eigenvalue timing on 100 matrices drawn from the sweep.

## 2026-11-25 - Project B starts

The user decided to continue with B without asking the professor first. Rules learned from A apply from the start: predictions committed before code,
identity tests at each step, library timings next to ours, no unchecked advice in verdicts, external review after B4.

**B1 design.** Reader for the Sigillum sessions (read-only, aggregates only in our results, sessions numbered, no names). Segments split at `resume`,
at dt <= 0 and at dt > 1 s. A gap is the time from the last valid sample to the next valid one inside a segment, frames without head in between.
Raw angles recovered by x_k = 2 y_k - y_(k-1) on consecutive valid frames; noise from the MAD of second differences divided by sqrt(6).
Synthetic signal: fixations joined by smooth transitions plus a small sway, known at every t; dt and gaps drawn from the measured distributions.

**Predictions.** Already seen: dt median 64 ms, 22.3% of frames without head, 42.5% in `distracted`.
1. Over half of the gaps last under 0.25 s, but over half of the missing time is in gaps longer than 1 s.
2. The noise of the recovered raw yaw is under 0.5 degrees (median over sessions, `safe` frames), larger than that of the stored yaw.
3. Consecutive dt are almost uncorrelated (|correlation| under 0.3, median over sessions).
4. Second differences assume independent noise: if dropped frames or tracking smoothing break it, stored and recovered noise will differ from the ideal ratio
   (for EMA with alpha 0.5 and white input, the second-difference MAD of the output is sqrt(1/9) of that of the input). Expected ratio recovered/stored between 2 and 4.

Correction before the code: the ideal recovered/stored ratio for second differences is 2.68 (simulated on white noise), not 3. The predicted range 2 to 4 stands.

## 2026-11-25 - B1 done: the recorded signal

97 sessions, 110 segments, 2069 gaps. Against the committed predictions:
1. Confirmed: 63% of the gaps last up to 0.25 s; 76% of the missing time is in gaps over 1 s.
2. Confirmed: recovered yaw noise 0.39 degrees in `safe`, stored 0.15.
3. Refuted: consecutive intervals are correlated (0.45 in the median session, 5% to 95% from -0.24 to 0.77). The generator now draws correlated intervals.
4. Confirmed: ratio 2.58, close to the 2.68 of ideal white noise. This is compatible with white noise and few dropped frames; it does not prove it.

**Choices.** Synthetic gaps use the measured durations, capped, because long gaps will be left unknown. Default noise 0.4 degrees.
**Limits.** Intervals are pooled over sessions (medians 47 to 97 ms), so one synthetic recording mixes paces that a real session does not. Synthetic gaps are
random in time, while real ones depend on behavior. The noise includes small head movements.

**Random errors** in the two new files: 41 of 60 caught at first, then tests added and the tool fixed (it skipped the check of the constants). With a new seed: 51 of 60; the survivors are scenario values and harmless margins.

## 2026-11-26 - B2 to B4 design and predictions (committed before any of their code)

The user asked to continue alone up to B4, then stop for the external review.

**B2, spline system.** Cubic spline on the sample times, moments M_i. Natural ends give a tridiagonal system with diagonal 2(h_(i-1)+h_i) and off-diagonals h.
Not-a-knot ends, after eliminating M_0 and M_n, stay tridiagonal. Thomas, Jacobi, Gauss-Seidel, SOR (all ours) against SciPy `solve_banded` and `CubicSpline`.
Stop: relative residual 1e-12. Nodes: uniform, measured jitter, and a long gap. Sizes 10 to 10^4.
1. Natural ends: dividing each row by its diagonal gives off-diagonal sums of 1/2, so Gershgorin bounds the Jacobi radius by 1/2 for any spacing.
   With uniform nodes rho_J = cos(pi/(n+1))/2, near 0.5; Gauss-Seidel rho_J^2, near 0.25; optimal omega = 2/(1+sqrt(1-rho_J^2)), about 1.07, rho = 0.07.
   Iterations to 1e-12: about 40 (Jacobi), 20 (GS), 11 to 13 (SOR). Jitter and gaps lower the radius slightly.
2. The note in PLAN ("SOR helps little") is revised: SOR should halve the iterations of GS. Thomas still wins, being exact in one O(n) pass.
3. Not-a-knot: the first and last rows lose strict dominance when the end gap is much longer than its neighbour (ratio |h1-h0|/(h0+2h1) tends to 1),
   so Jacobi slows down with a long gap next to an end; Thomas is not affected.
4. All iterative methods reach the Thomas solution within 1e-11 relative error; Thomas agrees with SciPy within 1e-13.

**B3, gap reconstruction.** Hold, linear, local polynomials through k samples on each side (degree 2k-1) in the Lagrange and Newton forms, natural and not-a-knot splines.
Runge and Chebyshev on resampled windows. Error estimate from the next divided difference.
1. Lagrange and Newton give the same values to rounding (1e-12 relative for up to 10 nodes); Newton adds a node in O(n), Lagrange restarts.
2. Equally spaced high degree on a 4 s window shows Runge growth near the ends; Chebyshev nodes stay bounded.
3. With 0.4 degrees of noise the cubic (k = 2) beats k = 3 and 4 on short gaps, and higher degrees amplify noise more.
4. Splines and the local cubic are within 20% of each other up to 0.5 s. Beyond 1 s every method has errors of several degrees, and linear interpolation is
   no worse than splines in the median.
5. The divided-difference estimate has the right order of magnitude (within a factor 10) for short gaps without noise, and is useless with noise.

**B4a, EMA as an ODE.** tau y' = x - y. Explicit and implicit Euler, Heun, RK4, AB2, exact exponential, and the stored EMA (fixed alpha 0.5).
1. Orders 1, 1, 2, 4, 2 with the true x(t); with x known only at samples (linear between them) RK4 falls to order 2.
2. Stability for h/tau: explicit Euler and Heun below 2, RK4 below about 2.79, AB2 below 1; implicit and exact always. A 1 s gap with tau = 92 ms
   (the exact equivalent of alpha 0.5 at 64 ms) makes explicit methods blow up unless the gap is skipped.
3. The fixed-alpha EMA is implicit Euler with tau = h; with jittered steps its effective time constant varies by about +-25%.
4. With jitter the exact exponential with linear input has the smallest error against the continuous filter, implicit Euler the largest among stable ones.

**B4b, local least squares (Savitzky-Golay type) against the EMA.** Windows of 0.2 to 1 s, degree 2 and 3, normal equations against our QR,
centered and causal. Measures: noise left, delay by cross-correlation, error on the synthetic truth.
1. With raw times (seconds since the start) the normal equations lose digits after a few minutes; centering and scaling time fixes it and QR does not need it.
2. Centered windows have no delay but wait half a window; causal ones lag. At equal noise reduction a causal degree-2 fit lags less than the EMA.
3. Degree 3 removes less noise than degree 2 at equal window, with less bias on fast transitions.

## 2026-11-26 - B2 done: spline system

1. Partly. Gershgorin bounds the Jacobi radius by 1/2 at any spacing and the radius is 0.500; Jacobi needs 39 iterations as predicted.
   Gauss-Seidel needs 25 and SOR 21, not about 20 and 12.
2. Refuted: SOR saves about 15% of the Gauss-Seidel iterations, not half; the best omega of a scan does no better.
   Reason, found while testing: the Gauss-Seidel and SOR iteration matrices are not normal. For about n steps Gauss-Seidel shrinks the residual by its
   infinity-norm bound max beta/(1 - alpha) = 1/3, not by its radius 1/4; the radius takes over only later. NumPy's eigenvalues of these matrices
   also drift (0.309 instead of 0.250 at 300 unknowns), so the radius is taken as rho_J^2, exact for tridiagonal matrices.
3. Refuted: a long gap next to a not-a-knot end raises the Gershgorin bound to 0.91, but the Jacobi radius stays 0.500 and Jacobi is not slower. SOR is (27 against 21).
4. Confirmed: iterative solutions within 1e-12 of Thomas, Thomas within 2e-16 of LAPACK.
Timing: our vectorized Jacobi beats our Python-loop Thomas above a few hundred unknowns; LAPACK beats both. Implementation, not algorithm.

## 2026-11-26 - B3 done: gap reconstruction

1. Partly. Lagrange and Newton agree to 1e-14 with 8 nodes, 2e-4 with 64 (both unstable at high degree on equally spaced nodes). Adding a node is cheap in Newton form.
2. Confirmed: Runge growth (error 60 with 21 equally spaced nodes on the Runge function) and Chebyshev nodes bounded (0.015).
3. Confirmed: with noise the cubic beats degree 5 and 7; degree 7 reaches 78 degrees of error on 2 s gaps.
4. Partly, and the main surprise: with 0.4 degrees of noise linear interpolation is the best method at every duration tried. Without noise higher order wins
   on short gaps, and the spline is not within 20% of the cubic. Beyond 1 s every method errs by degrees.
5. Confirmed without noise: the divided-difference estimate is within a factor 10 in 96% of short gaps. Not tested with noise.
A test failure found a bug in the experiment: a 0.1 s window can contain no sample. Now the nearest sample is removed.

## 2026-11-26 - B4a done: the exponential filter as an ODE

1. Confirmed: orders 1.00, 1.00, 2.01, 4.01, 2.00; RK4 falls to 2.00 with linear input between samples.
2. Partly. Stability limits as predicted (2, 2, 2.79, 1). But a 1 s hole does not make explicit methods blow up: it is one large step, amplified once
   (first sample after the hole: explicit Euler 6, Heun 33, RK4 299 degrees), then the error decays. Restarting after holes removes it.
3. Confirmed: the fixed alpha hides a time constant of 48 to 79 ms (implicit Euler reading).
4. Partly. The exact formula with linear input is closest to the continuous filter (0.029 degrees); the worst are the held input and the fixed alpha, not implicit Euler.

## 2026-11-26 - B4b done: local least squares against the EMA

1. Partly. Raw time breaks the normal equations from 60 s and costs digits already at 10 s; centering fixes it. But QR needs centering too:
   the Vandermonde matrix in raw time has condition 1e24 after an hour, and QR loses digits like cond(V), the normal equations like its square.
2. Partly. A centered degree-2 fit over 0.4 s has error 0.26 degrees against 0.95 for the stored EMA, with no lag in its output but a 0.2 s wait.
   No causal fit tried removes as much noise as the EMA, so the comparison at equal noise could not be made.
3. Confirmed for causal windows; for centered ones degree 2 and 3 are within 0.02.
A test exposed a biased delay estimate: cross-correlating series interpolated from the samples pulled the result towards multiples of the sample step.
The delay is now the shift that best matches the samples to the shifted truth.

**UI.** Pages B1 to B4 (B4 shows both B4a and B4b results). **Stop.** External review of B1 to B4 next, as agreed.

**Random errors** in tridiag, interp, ode and smooth (seed 909): 85 of 100 caught. Survivors include the first AB2 step and a few defaults.

## 2026-11-26 - External review of B1 to B4 prepared

`REVIEW_BRIEF_B.md`; folder without the private sessions. Not yet run.

**Privacy fix before the review.** The session folder had a default location next to the project, so a copy on the Desktop would have found it. Now it must be given explicitly (local `sigillum_path.txt`, gitignored, or an environment variable).

## 2026-11-26 - External review of B1 to B4 (reviews/REVIEW_B1.md) and predictions for the corrections

One serious finding: B4b measured the noise left by each method on the same noise realization in all 40 trials (a fresh `default_rng(1)` each time),
which happens to be favorable (EMA 0.47 against 0.53 to 0.62 over 1000 seeds, theory 0.577). Medium: coverage of the windows not shown (F2); the
generator's correlation is a latent parameter (Pearson 0.33, not 0.45) and its gaps come out longer than measured (F3); Young's formula stated too
generally (F4); the 1/3 rate of Gauss-Seidel presented as a law (F5); iterative solvers fail when the right side is zero (F6); the B3 page plotted
values at wrong indices (F7); free-text labels and exceptions could carry private data (F8); B3's advice broader than its design (F9); the restart
benefit shown with an error zero by construction (F10). Minor: cancellation in the exact formula for tiny steps (F11), wording (F12), 4 surviving mutations.

Predictions, committed before the corrections:
1. With fresh noise per trial, the EMA leaves about 0.58 of the noise (theory 0.577), the centered degree-2 fit over 0.4 s about 0.61: the EMA removes more noise,
   the fit has much smaller error against the truth. The analytic value from the weights agrees with the simulation within 3%.
2. The latent correlation that gives a Pearson correlation of 0.45 after the transform lies between 0.5 and 0.65.
3. With gaps generated by the measured definition (last valid to next valid), the median generated gap is within 10% of 0.19 s.
4. Against the continuous filter, the first output after a restart errs by between 0.1 and 2 degrees; restarting still beats explicit Euler without restart.
5. B3 with correlated noise (AR(1), 0.8) changes the ranking at 1 s (seen in the review: cubic and spline ahead of linear).

## 2026-11-26 - Corrections after the review of B1 to B4

Against the committed predictions:
1. Confirmed in substance: with fresh noise the EMA leaves 0.584 of the noise (theory 0.577), the centered 0.4 s fit 0.617, so the EMA removes more noise
   and the fit stays much closer to the truth (0.26 against 0.98 degrees, also on common samples). The simulation matches the weights within 3.6%,
   slightly more than the 3% predicted (the check was not loosened to hide it).
2. Confirmed: latent correlation 0.576 for a Pearson correlation of 0.45.
3. Confirmed by a test: gaps now follow the measured definition, median within 10% of 0.19 s.
4. Confirmed: against the continuous filter the first output after a restart errs by 0.2 degrees (explicit Euler without restart: 7).
5. Partly: with our AR(1) noise the cubic beats linear at 2 s but not at 1 s, unlike the reviewer's own generator. New and relevant: with white noise,
   the 95th percentile favors the cubic at 0.4 and 1 s, so linear wins only on the median.

Also fixed: zero right side in the iterative solvers, B3 page indices, closed list of labels and errors without paths, cancellation in the exact formula,
delay at the edge of its search, wording (Young as a candidate for not-a-knot ends, Gauss-Seidel rate measured instead of stated as a law,
"direct" instead of "exact", nodes against unknowns, fit at the edge instead of extrapolation, barycentric Lagrange).
Tests: 268. Known errors: 97 of 98 caught (the last is equivalent). Random errors in the B files, new seed: 53 of 60.

## 2026-11-26 - B5 to B7 design and predictions (committed before any of their code)

The user asked to continue alone up to B7, then stop for the final review.

**B5, distraction index.** D(T) = integral of g(theta(t)) dt, g a logistic of |yaw| with threshold 20 degrees and width 3; reported as D/T, the share of time
looking away. Composite trapezoid and Simpson on the (irregular) samples; Romberg and adaptive Simpson on the cubic spline through the samples.
Reference: the integral of g of the synthetic truth, to 1e-12.
1. On a smooth function with uniform steps: trapezoid order 2, Simpson 4; on irregular steps Simpson pairs of unequal intervals give order 3.
2. Romberg on the spline stalls near order 4: the spline is only C2 at the knots, so the Euler-Maclaurin expansion behind extrapolation stops there.
   Adaptive Simpson reaches 1e-8 with fewer evaluations than Romberg.
3. On noisy samples the quadrature error is far below the data error: all rules agree within 1% of D, while noise of 0.4 degrees changes D by more.
4. With gaps that depend on behavior (more likely when looking away), ignoring them underestimates D by over 20%; linear filling halves that bias at most,
   because the samples around a gap do not show the head turned away.

**B6, Monte Carlo.** The uncertainty of D over a 10 s window from noise on the angles (white, 0.4 degrees, from B1), and a small check of that noise
through Project A (landmarks with 1 px noise, LM fit). Plain Monte Carlo against antithetic variates and randomized Halton points (ours, Box-Muller),
for the mean of D and for the probability that D crosses a threshold (false alarm).
1. Plain Monte Carlo error falls like N^-1/2 for both quantities.
2. Antithetic variates cut the variance of the mean of D by over 2 times (D is nearly linear in small noise), but help little for the threshold probability.
3. Randomized Halton in about 160 dimensions does not reach N^-1: its slope is between -0.5 and -0.8.
4. The yaw noise from Project A at 1 px with 30 landmarks is between 0.4 and 1 degree, so 0.4 degrees is optimistic for webcams of that quality.

**B7, Sigillum sessions.** Pipelines on the 97 sessions, scored by how well D/T over contiguous runs of one label separates `distracted` from `safe`
(AUC), with thresholds chosen on two subjects and tested on the third (subjects numbered internally, never named):
(a) stored yaw, trapezoid, gaps ignored; (b) recovered yaw, linear fill of short gaps, trapezoid; (c) as (b) with the 0.4 s centered fit and Simpson;
(d) as (b) with frames without a head counted as looking away.
1. With yaw alone the AUC is modest (0.6 to 0.75), because many distracted frames have no head at all.
2. Counting missing frames as looking away (d) raises the AUC above 0.8.
3. The quadrature rule changes D/T by under 1% and the AUC by under 0.01: on real data the modeling choices matter, the numerics do not.

## 2026-11-26 - B5 done: the distraction index as an integral

1. Partly, and instructive. On a generic interval the trapezoid has order 2.00 and Simpson 4.00 (last halving); the h^2 term of Euler-Maclaurin predicts the
   trapezoid error within 3%. On 0 to 10 s, where the integrand is flat at both ends, the trapezoid first behaves like order 4 and reaches 2 only on fine grids.
   Random irregular steps: Simpson about 3.3 (noisy fits), trapezoid about 2.3 to 2.6.
   Found while testing: with the plain |yaw| Simpson stalls at 2e-8, because |yaw| has a corner where the yaw crosses zero. The index now uses
   sqrt(yaw^2 + 1) (1 degree of rounding, irrelevant for distraction) and Simpson then goes on to 2e-13.
2. Partly. Romberg on the spline gains order about 4 to 5 per level, not more (C2 knots). Adaptive Simpson needs fewer evaluations, but only slightly.
3. Partly. All rules agree within 0.02 points of D/T. But noise of 0.4 degrees also barely moves D/T: the prediction that it matters more than 1% was wrong.
4. Partly. Ignoring gaps that depend on behavior makes D/T 7 points too small (37% of it), as predicted; linear filling removes 86% of that bias, not at most half.
   Counting gaps as looking away overshoots by 7 points.

## 2026-11-26 - B6 done: Monte Carlo

1. Confirmed: plain Monte Carlo slopes -0.50 and -0.49.
2. Partly: antithetic variates reduce the variance of the mean by about 290 times (far more than 2, D is almost linear in small noise), and by 1.2 for the probability.
   A first run showed a slope of -0.33 for them: the reference mean, from plain samples, was less accurate than the antithetic estimates. Now it comes from antithetic pairs.
3. Confirmed in slope (-0.78 for the mean) but randomized Halton starts far behind plain Monte Carlo in 148 dimensions.
   A test found a bug first: the radical inverse divided its input array in place, so all dimensions after the first were zero.
4. Refuted mildly: Project A gives 0.35 to 0.43 degrees of yaw noise, at or below the low end of the prediction; 0.4 is not optimistic.
The spread of D/T over noise is 0.1 points for a 10 s window: angle noise is a minor source of false alarms next to gaps.

## 2026-11-26 - B7 done: the index on the Sigillum sessions

266 safe and 120 distracted runs of at least 5 s, three subjects (numbered, never named).
1. Refuted: yaw alone gives AUC 0.53 (stored) and 0.55 (recovered), below the predicted 0.6 to 0.75. In distracted runs the median share of time beyond 20 degrees is 0.5%.
2. Refuted: counting missing frames as looking away reaches 0.59, not over 0.8; the share of missing frames alone gives 0.665.
3. Confirmed: Simpson or Romberg instead of the trapezoid change D/T by 0.24% in the median run and the AUC by 0.0004.
Exploratory, not predicted: adding the pitch gives AUC 0.65 and a median D/T of 54% in distracted runs: people here look down at the phone more than aside.
Thresholds from two subjects applied to the third: balanced accuracy 0.58 to 0.66. The index as defined in the proposal is not a reliable alarm on these data.

**Main lesson of B.** The numerical comparisons are clean on synthetic data, but on the recordings the choices of what to measure (pitch, missing frames)
matter far more than any numerical method. This should be said plainly in the report.

**Random errors** in quadrature, index and montecarlo: 47 of 60 at first, 54 of 60 with a new seed after adding tests. Tests: 293.

**Stop.** B1 to B7 done. A8 still needs recordings. Final external review next, if the user agrees.

Correction: the test count above is 294, not 293.

## 2026-11-26 - Calibration material for A8

A4 chessboard (`calibration/chessboard_A4.pdf`, from `tools/chessboard.py`): 10 x 7 squares of 25 mm, 9 x 6 inner corners, a 100 mm line to check the print scale.
`tools/calibration_capture.py` takes the photos with the camera opened as Sigillum opens it (no size requested), without a window because our OpenCV
is headless; photos stay out of git. The calibration itself is part of A8.

The user found photographing without seeing too hard. The capture tool now shows a live window (OpenCV with windows in a separate `.venv-capture`), the corners found and the part of the image already covered.

## 2026-11-26 - First calibration photos checked

25 photos at 1920 x 1080, board found in all. Trial calibration with OpenCV: RMS reprojection error 0.53 px (worst photo 0.90), all 48 cells of an 8 x 6 grid
covered, distances 31 to 48 cm, but tilts only up to 18 degrees (median 6). The focal length (about 1485 px, 66 degrees horizontal field) varies by about
15 px over random subsets of 20 photos. Advised: 8 to 10 more photos tilted 30 to 45 degrees. The capture tool now accepts a total count.

## 2026-11-26 - Calibration photos completed

35 photos, board found in all; 5 tilted over 25 degrees (up to 39). Trial calibration with OpenCV: focal 1449.7 px (was 1485 with the first 25),
standard error 3.0 px (was 7.7), spread over random subsets 2.2 px (was 15). RMS 0.73 px, worst photo 1.5: tilted views are harder to measure.
The first estimate was off by 35 px, more than four times its own standard error: frontal views alone left focal length and distance entangled.
Our own calibration and the comparison with OpenCV belong to A8.

## 2026-11-26 - Final external review prepared

`REVIEW_BRIEF_FINAL.md`: B5 to B7 in depth, then the whole project. Folder without private data, calibration photos or earlier reviews.

**Privacy slip found while preparing the folder.** `tests/test_b7.py` listed the three subject names to check that they never leave the API. Now the names are read from the folders at test time. They remain in the local git history of commit e171383 and later; nothing was pushed.

## 2026-11-26 - A8 design and predictions (committed before any recording)

The user agreed to a guided recording of our own instead of Sigillum's recorder, and to keep the videos this time.

**Recording.** `tools/record_session.py`: the Mac webcam at its default 1920 x 1080 (the calibrated size), an Italian voice (macOS `say`) and on-screen text
give the instructions; every frame is saved with its time, and every instruction with its start and end. Script, about 3 minutes: still 15 s; slow yaw to
both profiles; pitch up and down; roll; hand in front of the face; phone in front of the face; natural use with "look at the phone" cues at random times.
Two takes per person, people identified by a letter only. Videos stay in `recordings/` (ignored by git, never copied to reviewers), deleted after the exam.
**Landmarks.** MediaPipe FaceLandmarker (the model file of Sigillum) run offline on the saved videos; landmarks and its own transformation matrix per frame.

**Predictions for A8** (no ground truth: we compare methods with each other, with the MediaPipe matrix and with the instructions):
1. Our calibration (Zhang, ours) agrees with OpenCV within 1% on the focal length; on photos left out it reprojects within 1 px RMS.
2. On frames with a face and no occlusion, LM with 30 landmarks and the calibrated K agrees with the MediaPipe matrix within 5 degrees in yaw for |yaw| under 45.
   The difference grows near the profile.
3. The default K (focal 600 at 640 px, scaled) instead of the calibrated one changes the estimated yaw by under 2 degrees but the distance by over 20%.
4. Residuals are larger than the 1 px of the synthetic tests (3 to 10 px at 1920 x 1080), because MediaPipe landmarks are not a rigid face; the covariance angle of A7
   is then too small, as A7 found for a wrong face.
5. With the hand or the phone in front of the face, Huber or Tukey change the pose by more than 5 degrees from least squares in at least a third of the frames.
6. The previous-pose start (A6) needs fewer LM iterations than the DLT start on these videos.
7. On our own takes, adding the pitch separates the "look at the phone" cues from the rest with AUC over 0.8, while yaw alone stays under 0.7 (as in B7).

Tools for A8 written: `tools/record_session.py` (guided recording) and `tools/extract_landmarks.py` (MediaPipe, offline). The capture environment now pins
OpenCV and OpenCV-contrib at the same version, as Sigillum does, because MediaPipe pulls in the second one (`tools/requirements-capture.lock.txt`).
The recorder could not be tried with the camera from here; the landmark extractor passed a smoke test on a video without a face.
Note on labels: a "phone_look" segment starts when the voice starts, so the head moves a second or two later; A8 will measure that lag rather than assume it.

The Mac is a MacBook Pro (M5 Pro) whose camera has Center Stage. The recorder now asks to confirm (key E) that the macOS video effects are off before starting; whether they were off during the calibration photos is unknown, to be checked in A8.

Read through AVFoundation from the capture environment (before the user changed anything): Center Stage, Portrait and Studio Light off, Reactions on. Reactions can add animations to the video on hand gestures; the user was told to turn them off.

## 2026-11-26 - Why gaze enters the project now, and recording script version 2

**What happened.** The first take (A 1, script version 1) is technically sound (5607 frames at 30 fps, 1920 x 1080, face found in 89%), but in the
"look at the phone" cues the head moved only 6 to 16 degrees: the phone was held near the screen and the eyes did the work. A head-pose index cannot see that.
B7 had already pointed the same way from the other side: on Sigillum's sessions yaw alone barely separates distracted from safe runs.
The roll segment also contained turning (yaw up to 56 degrees), and the phone held in front of the face covered too little for MediaPipe to notice.

**Why include gaze now, and how far.** The proposal mentions gaze, but the work so far only used head pose. The recordings are the one chance to capture
gaze under control, and doing it costs little: MediaPipe already returns the 10 iris landmarks. So:
- in the recordings, gaze is captured on purpose (targets on the screen with known positions; phone looked at with the eyes only and with the head);
- in the analysis, a step B8 compares an index from head pose alone with one from head pose plus gaze, on our takes where the cue times are known;
- an iris-based eye model (a least squares fit) would be a further numerical comparison, kept as an extension only if time allows, so as not to widen the project.
Project A is unchanged: its subject stays head pose.

**Script version 2.** Clearer roll ("without turning"), phone covering an eye and then the mouth, a 9-point target sequence followed with the eyes and the head
still (at the start and at the end, to see drift), phone looked at with the eyes only and with the head, then natural use with cues that do not say how to look.
About 4 minutes. Take A 1 of version 1 is kept as a pilot and will be recorded again with version 2, so that the four takes share one protocol.
Changing the instructions after seeing one take does not tune any result: no method has been run on the recordings yet; the change only makes the takes
contain the movements the script is meant to test.

**Predictions for gaze and B8** (committed before the new script is written):
1. A horizontal iris ratio (iris position between the eye corners) follows the horizontal target position with correlation above 0.9 per take;
   the vertical one is weaker (0.5 to 0.8), because eyelids move with the eyes.
2. In "phone with the eyes only" the head pitch from MediaPipe changes by under 10 degrees, while the vertical iris ratio moves by more than 3 standard deviations
   of its value while looking at the screen; in "phone with the head" the pitch changes by over 20 degrees.
3. On our takes, an index from head pose plus gaze separates the phone cues from natural use with an AUC at least 0.1 higher than head pose alone.

Script version 2 written (39 steps, about 4.3 minutes, full screen). The pilot take was renamed `pilot_A_1_...` so that analyses skip it.

Person A wears glasses. Advice: keep them (realistic; all methods see the same frames), screen at half brightness, no lamps reflected in the lenses. Lenses scale the apparent iris movement by a constant factor, which the 9 screen targets measure per person; frames can hide the lower eye when looking down with the eyes only. The recorder now requires glasses or no-glasses as an argument and saves it. An optional take without glasses would isolate their effect on gaze.

## 2026-11-26 - Take A 1 (script version 2) checked

7813 frames at 30 fps, no gap over 100 ms, 39 instructions; face found in 97% of frames (pilot: 89%). The take was started before the glasses argument
existed, so `glasses: true` was added to its meta.json afterwards, with a note, from the user's statement.
The quality check looked at per-segment medians of MediaPipe's pose and of simple iris ratios. **Disclosure:** this touched gaze predictions 1 and 2 on this
take before their evaluation (the horizontal iris ratio follows the targets closely, the vertical one less; in "phone with the eyes only" the head stays still).
They will be judged in A8 on all takes; this take was not used to change any method or threshold.
Content as intended: roll without turning (yaw within 13 degrees), phone with the head gives pitch about 20 degrees, natural phone cues move head and eyes.

Correction: for take A 1 the user did pass `glasses` on the command line. The recorder read it but did not save it: an edit of mine meant to add it to
meta.json did not apply, and I had not checked. Fixed, with a test that the meta data contain every command line choice; the note in A 1's meta.json now says so.

Image quality of A 1: eye corners 230 px apart, no clipped pixels on the face, no glare on the glasses near the eyes, 5.3 Mbit/s. The face is darker than the
background (mean gray 101 against 154) and 25% brighter on its left half: advised light in front for the next takes.
Landmark jitter while still is only 0.16 px, suspiciously low: in VIDEO mode MediaPipe tracks and smooths landmarks over time, so single-frame noise is hidden
and consecutive frames are correlated. A8 will also extract landmarks frame by frame (IMAGE mode) to measure this, since A7's covariance assumes independent errors.

Take B 1 (glasses, script 2): 7873 frames, face found in 97%; three frame gaps over 100 ms (sizes logged in A8); roll now clean (+-45 degrees, yaw within 10); eye corners 180 px apart (farther than A); face darker than the image (102 against 130), no clipping, no glare. Only pose ranges were looked at, no gaze numbers.

Landmark check (`tools/check_landmarks.py`) on A 1 and B 1: face found 97% and 97%, irises inside both eyes 91% and 99.5% (glasses and downward glances
explain A's lower value), shape of the face while still varies by 4% and 2.5%. Sudden jumps of rigid landmarks (over 8% of the eye-corner distance in one frame):
95 and 177 frames, almost all during fast yaw near the profile and with the hand or phone over the face, where landmark errors are expected and are what A5 needs.
Both takes are usable. The check also writes pictures with landmarks for the user to look at; they show faces, stay in recordings/, and were not viewed by the agent.

Takes A 2 and B 2 (both with glasses, script 2) checked: face found 97% and 96%, irises inside both eyes 93% and 98%, one frame gap of about 140 ms each.
In B 2 the first "still" segment was not still (yaw -7 to 26, pitch -17 to 23 degrees, distance changing): the person was settling. The landmarks are right;
the segment is excluded through `notes.json` in the take's folder, and the second "still" segment is used instead. All four takes are usable.
Optional takes A 3 and B 3 without glasses were suggested, to isolate the effect of lenses on gaze; being recorded last, they carry more practice with the script.

Takes A 3 and B 3 (no glasses) checked: face found 98% and 96%, irises inside both eyes 86% and 97%, shape while still 5.6% and 4.9%; both usable.
**Compliance with the script, all six takes.** Yaw, pitch and roll reach the requested ranges in every take, and roll comes without turning. During the screen
targets the head stays within 5 to 8 degrees, except B 2 (15). A separates "phone with the eyes only" (head pitch unchanged) from "phone with the head"
(pitch +16 to +20); B lowers the head in both (B 3: 10 against 11 degrees). So the eyes-only/head contrast will be measured from what the head actually did,
not from the instruction. **Disclosure:** answering the user's question about compliance looked at eye movement during targets and at head pitch in the phone
segments, which touches gaze prediction 2 before its evaluation.
Usable takes: A 1, A 2, A 3, B 1, B 2 (first still excluded), B 3; the pilot is kept out.

## 2026-11-26 - A8 done: the methods of A on our recordings

Six takes, 45,655 frames with a face. Our calibration (Zhang, ours) on the 35 photos. Against the predictions committed before the recordings:
1. Confirmed: our calibration equals OpenCV's to the digits shown (focal 1449.7 px, RMS 0.734). Held-out photos: median 0.54 px, worst 1.51, so the 1 px bound holds for most.
2. Confirmed in numbers, but weaker than it looks: LM agrees with MediaPipe's matrix within 5 degrees in yaw on 100% of clean frames under 45 degrees (median 0.8),
   1.5 near the profile. Not a validation: both fit the same landmarks to the same canonical face; they differ only in the camera model.
3. Confirmed: the default camera changes yaw by 0.41 degrees but distance by 23%.
4. Half refuted. Residuals 5.9 px, inside 3 to 10. But the covariance angle (about 1.5 degrees) is far larger than the frame-to-frame yaw jitter of landmarks
   processed one by one (0.11 degrees): the residual is mostly a systematic misfit between MediaPipe's landmarks and the rigid canonical face, which the covariance
   treats as noise. The true error of a pose is this bias, which no repetition can show.
5. Refuted: Huber and Tukey move the pose by over 5 degrees in 0% of occluded frames; checked further, Huber moves it about 0.5 degrees in every segment, occluded
   or not. MediaPipe draws a plausible whole face even when the hand covers part of it, so it does not produce the outliers simulated in A5.
6. Confirmed: 6.18 iterations from the previous frame against 7.47 from the DLT, same final pose.
Also measured: VIDEO-mode tracking smooths landmarks about 7 times (0.05 against 0.34 px jitter while still).

**What this means for the project.** The synthetic comparisons of A hold as numerical results, but two of their practical motivations (outliers from occlusion,
reliability from the covariance) do not carry over to MediaPipe's output, which hides occlusions and errs systematically. This belongs in the report.

## 2026-11-26 - B8 done: head pose and gaze on our recordings

24 phone cues and 30 natural stretches in six takes (first 1.5 s of each skipped). Against the committed predictions (two of them partly seen while checking takes):
- A8 prediction 7, partly: yaw and pitch reach AUC 0.879 (over 0.8, as predicted), but yaw alone already 0.808 (predicted under 0.7). Here people turned the head
  towards the phone, unlike in Sigillum's sessions (B7, 0.55); our cues were instructed.
- Gaze 1, partly: the horizontal iris ratio follows the targets in every take (0.926 to 0.992); the vertical one is weak (0.11 to 0.72, under 0.5 in five takes).
- Gaze 2, refuted: with "eyes only" A keeps the head still but B does not; the vertical iris ratio barely moves when the eyes look down (under 1 standard deviation for A).
  With the head, pitch changes by 10 to 21 degrees, over 20 in two takes only.
- Gaze 3, refuted in size: head and eyes reach 0.950 (0.928 over frames), a gain of 0.07 (0.05) over head pose, less than 0.1.
Exploratory, no prediction: without glasses A's vertical correlation is higher (0.72 against 0.43 and 0.30); B shows no such pattern. Two people: no conclusion.
Limits: two people, instructed cues, segment-level AUC on 54 stretches, frames of a take not independent. A demonstration, not a validation.
**Main lesson.** The vertical iris ratio between the lids is a poor measure of looking down; an eyeball model fitted by least squares would be the numerical next step.

The final review brief now covers A8 and B8 too; their videos and landmarks are not shared, so the reviewer checks code, tests and aggregates.

## 2026-11-27 - Final review (GPT) and the corrections

The final independent review covered B5 to B8, A8 and the whole project. It reproduced three real errors, several overstated claims, and 8 of its
22 injected mutations survived the 304 tests. Each finding below was checked here before acting on it. A test that fails on the old code was written
first for every error.

**Errors.**
- **B5, adaptive Simpson (serious).** Started from the two ends of a run, its first five points could all fall in flat parts of the spline, the local test
  passed, and whole peaks were never sampled: one saved trial gave D/T 0.24% instead of 19.1%. Romberg's early stop had the same weakness in principle.
  Fix: adaptive Simpson starts at every knot of the spline, with a share of the tolerance proportional to each piece; Romberg tests its tolerance only once
  its step is below the mean knot spacing. After the fix the largest |error| over 200 trials is 0.67 points at 1 degree of noise and the largest spread
  among rules 0.23 points (B5 now reports these tails, not only medians).
- **B7, holes at the edges (serious).** "Missing counted as away" added only holes between valid samples: a run that started or ended without the head
  lost that time from both numerator and denominator. Fix in `index.rate`: the window spans t[0] to t[-1]. Pipeline (d) moves from AUC 0.591 to 0.609,
  (e) from 0.652 to 0.665.
- **B7, pitch and filling.** In (e) the mask came from the unfilled pitch, so short holes that (d) filled counted as away in (e). Both are now filled first,
  with one common mask.
- **B8, eye fit (serious).** Yaw had been subtracted from the vertical eye angle and pitch from the horizontal one. An ideal-sensor test now recovers the
  known slopes. A stale bytecode file briefly hid the fix during a mutation check (same file size, same second); caches were cleared and every result
  here comes from a clean run.

**After the corrections (all re-run, all verdicts hold).**
- B8, same 24 phone cues and 30 natural stretches for every score: yaw 0.808, yaw and pitch 0.879, head and both eyes **0.996** over instructions
  (+0.117, meeting the predicted 0.1) but 0.955 over frames (+0.076, below it). New ablation: horizontal eyes alone lower the AUC (0.786), vertical alone
  raise it (0.958). This reverses the earlier recommendation to use the horizontal direction; the new one keeps both as a candidate. Eyes are now calibrated
  on the first nine targets and checked on the last nine: horizontal held-out error 1.0 to 3.5 degrees (head alone about 10) except take B 2, where the
  fit fails (14.9); vertical 4.8 to 10.7, close to head alone. Correction of the B8 entry of 2026-11-26: pitch with the head was over 20 degrees in **one**
  take (21.2), not two. The 1.5 s cut is a fixed choice, not the measured delay announced on 2026-11-26; B8 now reports 1.0 and 2.5 s too.
- B7 on the runs scored by every pipeline: (b) 0.540, (d) 0.548, (e) 0.624. Counting missing frames helps mostly through runs where the head is almost
  never seen; pitch helps on the common runs too.
- B5: the "stall" of Simpson with the plain |yaw| was wrong: refined to 40960 intervals it converges (9e-12), only with lost and irregular order (fitted
  slope 2.6 against 4.4 with the rounded form). The h^4 explanation of the 0 to 10 s grid was wrong as well: the h^2 endpoint term at 80 intervals is 3.8e-6 against an
  error of 3.4e-4; the coarse grids do not resolve the narrow turns. Sensitivity to the law of the gaps added: with gaps independent of yaw, ignoring them
  is almost unbiased (+0.14 points); with gaps near zero yaw it overshoots (+1.92). Linear filling stays within 1 point in all three laws.
- B6: our shifted Halton loses to plain Monte Carlo, but SciPy's scrambled Halton and Sobol, added as references, cut the error of the mean by 5.8 and
  2937 times in the same 148 dimensions. The earlier recommendation ("quasi-random points do not pay in this many dimensions") was wrong and is withdrawn.
  The "false alarm probability" was the probability over a 90th percentile chosen by construction; it is now named so. A window-wide shared error gives
  a spread 2.8 times larger than independent noise. Correction of the B6 prediction entry (2026-11-26): the normals come from the inverse normal CDF (`ndtri`),
  not Box-Muller.
- A8: the covariance is now projected on the yaw (0.94 degrees predicted on still frames, 0.11 observed). The second differences have autocorrelation
  -0.46, not the -0.67 of independent noise; a simulation shows that AR(1) noise cannot give this and would bias the jitter by under 4 times even at
  correlation 0.9, so a slow or systematic error remains, without saying which. "Mostly systematic misfit" and "MediaPipe draws a plausible face" are now
  labeled hypotheses. Full no-calibration comparison (raw landmarks, default camera) gives the same as before: distortion is small where the face is.
  Calibration LM now stops at rounding level (12 iterations on exact views instead of 100 with overflows).

**Tests.** New tests catch every surviving mutation of the review (B5 gap law and reference, B6 rates, noise and level, B7 threshold, positive class and
missing head) and the three errors; 7 functions were extracted from experiment runners to make that possible.

**Other.** The app no longer serves the Sigillum sessions unless started with NMPROJ_PRIVATE=1 (the review showed that angles and labels of a session
could be read without names). A8 and B8 have result pages and the B8 report carries its disclosure. The A6 recommendation now describes the start that
was measured (DLT when there is no previous pose).

**Not done, and why.** No measurement of the reaction delay after a cue, no annotation of the behavior independent of the instructions, no new subjects:
they need new recordings. No full landmark-to-index Monte Carlo propagation (planned in the proposal, still partial).

## 2026-11-27 - Report: structure

`report/REPORT.md` holds the outline: introduction, method of work, data, one section per step (A1 to A8, B1 to B8) in the
comparison structure, a cross-project section, limits, conclusions, and appendices on the errors found, the coverage of the
course and reproduction. Markdown with LaTeX math, PDF through pandoc; about 30 pages of main text. Missing material
noted in the outline: figures for A8 and B8, a pipeline diagram, and the A2 and A3 figures, which exist but are not listed
in their reports.
Figures added for the report: A8 (yaw of one take against MediaPipe, with instruction bands; the difference is slow and stepwise),
B8 (AUC per score with per-take points), the pipeline diagram (tools/pipeline_figure.py); the A2 and A3 figures are now listed
in their reports. A8 and B8 re-run for this; their verdicts hold and their numbers did not change.

## 2026-11-27 - Report: first section written (A4)

Section 4.4 written in the comparison structure from results/A4/report.json and the diary; it states that the A4 prediction predates
the rule of committing predictions. pandoc and LaTeX are not installed on this computer: the PDF build is still to be set up.

## 2026-11-27 - Report: first complete draft

The user chose to keep the report in Markdown (no PDF). `report/REPORT.md` now has every section: abstract, introduction, method of work,
data, A1 to A8, B1 to B8, the cross-project section, limits, conclusions, the table of errors found and corrected, the coverage of the course,
reproduction and references; about 16 000 words. Numbers come from the saved reports. Read-through corrections before committing: the random
mutation rates are 64 to 88% (not 77 to 92), units inflate kappa by seven orders of magnitude (not eight), and no experiment measured whether
LM lost the pose on the recordings, so that phrase was removed. The B8 prediction is attributed correctly: the gaze predictions were committed
after the pilot take, before the six analyzed takes.

## 2026-11-27 - Review of the report (GPT) and predictions for the corrections

A review of `report/REPORT.md` against the saved results (`../nm-review-report/REVIEW.md`, not in the repository) found 24 groups of
findings, none serious; each was rechecked on the files before acting. One is a code error: B2 and B4a pass the measured Pearson
correlation 0.45 to `signal.draw`, which expects the latent copula parameter (0.576); the other steps use the latent one. Two saved claims
say more than their tables: B2's "vectorized Jacobi faster above a few hundred unknowns" (true at 1000 only, slower at 3000 and 10000)
and B8's "vertical error close to head alone" (A_3 drops from 12.1 to 4.8 degrees). The rest are wording, missing conditions and
attributions in the report. The review also found that the corrections after the final review were not preceded by a separate commit of
predictions (they are in 2195722 together with the code); section 2 claimed otherwise.

Predictions for the rerun, committed before the code change:
1. The copula changes only the correlation of consecutive steps, not their marginal distribution. B4a's quantiles of the effective time
   constant change by sampling noise only (under 1%).
2. B2 on jittered nodes: Jacobi radius still 0.500 and Jacobi iterations within 2 of 39; Gauss-Seidel and SOR within 2 of 25 and 21;
   every other B2 claim keeps its verdict.
Results of the rerun, against the predictions: both confirmed. B4a's quantiles of the effective time constant are unchanged to the printed
digits. B2: Jacobi radius 0.500, iterations identical (39, 25, 21); the infinity-norm bound of Gauss-Seidel on the jittered nodes moves
from 0.433 to 0.430 and the Gershgorin bound with a gap at a not-a-knot end from 0.91 to 0.92; every claim holds. B2's timing claim now
says what the table shows (Jacobi slower up to 300 unknowns, about as fast as Thomas from 1000 up, no lasting advantage); B8's vertical
claim gives the gain per take (0.5 degrees for B 1 to 7.3 for A 3). Tests: 324 pass.

## 2026-11-27 - Report corrected after its review

All findings of the report review were applied, after checking each on the files. Section 2 now separates the three cases of
predictions (diary only for A1 to A6; committed before the code from the corrections of A onwards; B8 partly seen) and states that the
corrections after the final review had no separate commit of predictions. Facts corrected: 97 of 98 known mutations (one equivalent),
Hartley scales the model to sqrt(3), residual r = u - u_hat as in the code, A3 sweep to 1e14 and the median 0.155, A3's prediction that
QR and SVD would lose their advantage (they did not), A6 has three gaps per motion and fails at 0.1 degrees, mean and median labels in A6
and A8, B2 cases (uniform and jittered) kept apart, B6 gains are ratios of mean squared errors (12.5 is about 3.5 in RMS), B5 Romberg
orders belong to the noisy spline, Appendix C step names. Conditions restored: IRLS inner tolerances, AB2's limit at constant step, B4b
coverage, B5 quantiles of linear filling, sandwich as a local approximation with the scale fixed, AR(1) as the only correlated model
checked, A7 and B3 predictions partly seen in reviewers' results, A8 calibration photos already checked before the predictions, B8's
prediction named MediaPipe's pitch. Claims softened: robust fits on the recordings show no large change, which does not prove there were
no outliers; the end-to-end error budget was not measured; the mean of D/T is a sum of one-dimensional integrals, so it is not true that
only sampling can reach it; D/T is a mean deviation score, not the share of time over 20 degrees. The recordings are now described as
takes of two consenting participants (user's choice), not of the authors. The A8 summary was shortened in sections 6 and 8.
Not done: the B2 figure places the labels of the two steepest lines outside the plot; fixing it means rerunning B2, whose timings
would change again, so it is left for the final run.

## 2026-11-27 - Study guide for the oral exam

`report/GUIDA_ORALE.md`, in Italian for the user (like TODO.md): the two-minute summary, what each data source can show, the three cases
of predictions, one card per step (idea, theory, key numbers, verdict), 14 derivations to do at the board, 17 likely questions with
outlines of answers (from the two last reviews and the report), weak points to state first, and a short glossary. Numbers are taken
from the corrected report, which stays the authority.

## 2026-11-27 - Wording on the reviewers

At the user's request, section 2 now says only that the reviewers were frontier AI models; "one of the same family as the author"
was removed as vague. It also mentions the sixth review, of the report itself. The study guide follows.

## 2026-11-27 - Slides for the oral exam

The user will present the project rather than repeat the course, so the slides tell its story: the problem, the two projects, the data
and what each source can show, the method of work, then for each project one map of its steps (one line each) and the comparisons that
are easiest to tell, chosen where the prediction failed (A4 basin and LM order, A8 on the recordings, B3 linear against splines, B5 the
missed peak, B7 and B8 on real data), then three lessons, limits and the final choices. 17 slides in Italian, with speaker notes that say
what to say. Built as a claude.ai Slides artifact (private); its sources are kept in `report/slides/project/`. Figures come from
results/ and contain no faces.

## 2026-12-01 - Second version of the slides (frontend-slides)

At the user's request the deck was redone with the frontend-slides skill: three styles were shown as three-slide samples (cover,
the A4 comparison, the table of A) and the user chose the light editorial one (cream paper, Cormorant Garamond and Source Serif 4,
crimson accent). `report/slides/orale.html` is a single self-contained file on a fixed 1920x1080 stage, with the same 17 slides and
the same speaker notes as the first version (taken from `report/slides/project/slides/` by `report/slides/build_orale.py`, which
rebuilds it). Keys: arrows or space to move, N shows the notes, F full screen, E edits text in place. Figures are copied to
`report/slides/orale-assets/`. All slides were checked in rendered screenshots for overflow and overlap.

## 2026-12-01 - Thank-you slide and an editable PowerPoint

A closing slide ("Grazie per l’attenzione / Domande?") was added to the HTML deck (18 slides). The user needs a file they can edit, so
`report/slides/orale.pptx` rebuilds the same 18 slides as a structured PowerPoint deck (pptxgenjs, `report/slides/build_orale_pptx.js`):
theme colours and fonts (Georgia, available on macOS and Windows; the HTML fonts are not installed on most machines), one layout per
slide frame, titles in placeholders, native tables, figures as images with alt text, speaker notes on every slide (from
`report/slides/orale-notes.json`, extracted from the HTML). It passes the pptx validator; every slide was rendered through Keynote and
checked for overflow and overlap.

## 2026-12-01 - Script of the oral presentation

`report/slides/esposizione-orale.md` (Italian, for the user): the spoken text to go with the 18 slides, one section per slide in
order, with an estimated duration per slide (about 17-18 minutes in all), parts that can be cut when time is short, and short answers
to the most likely question on some slides. Numbers follow the corrected report.
