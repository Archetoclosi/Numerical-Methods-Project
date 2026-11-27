# Numerical Methods Project

Exam project for *Numerical Methods for Scientific Computing* (LM-18, 2026/27).
Spec: `proposta_progetti_NMSC.md` (Italian). Its section 6 is no longer relevant.

- **Project A**: head pose from 2D landmarks (PnP, nonlinear least squares), single frame.
- **Project B**: processing of the resulting angle time series.

A first, then B. Scope the work for one person. No deadline for now.

## What matters most

The professor's stated priority: **comparisons between methods**. The application is context.
Every comparison follows the same structure:

1. Problem and why the application needs it
2. Methods: cost and assumptions
3. Theoretical prediction
4. Experiment, same conditions for every method
5. Results: at least one plot and one table
6. Verdict: which method, when, and why, explaining any gap from the prediction

Report results as they are, including when the expected winner loses.

## Rules

- Code, comments, diary and report in **English**. Chat with the user in Italian.
- Python. Any library is allowed, but **the methods being compared are implemented from scratch**;
  library versions (LAPACK/SciPy, OpenCV `solvePnP`) serve as reference and validation.
- Methods of one family share one interface, so one benchmark runs them all.
- Same problem, starting point, tolerance and stopping criterion for every method.
- Tune hyperparameters on problems separate from the test ones.
- Fixed seeds, many trials, report median and quantiles.
- Count F and J evaluations as well as time.
- Check analytic Jacobians against finite differences.
- **Scale the columns of J** before using kappa(J) or sigma_min: rotation and translation have different units.

## Predictions and verdicts

- Write the prediction in `DIARY.md` **before** running the experiment. Never present a later one as made in advance.
- Verdicts go through `nmproj/experiments/report.py`: hand-written sentences, numbers from the data, one check per claim.
- Explanations not tested by an experiment are labeled as hypotheses.

## Diary

`DIARY.md` is the source for the report. Update it whenever a decision is made or changed,
a result is obtained, or something fails. Append dated entries in chronological order: what, why, alternatives, consequences.
Never rewrite past entries; correct them with a new one. Slides will be decided later.

## Data

- **Synthetic** (A, B): main source, exact ground truth.
- **Own recordings** (A, planned): 6 minimum (2 people, 3 each: slow yaw, occlusions, natural use).
  Both people on the Mac webcam, one calibrated K.
  Automatic framing off (it changes K). Both people consented.
- **Sigillum** (B): sibling repo `../adaptive-visual-privacy`, **read-only**, 97 JSONL sessions. Its path is in the local `sigillum_path.txt` (gitignored); never copy that file to reviewers.
- **BIWI**: not available, do not rely on it.

Never commit face videos or images.

### Sigillum JSONL pitfalls

- Features only: no landmarks, no video, no roll, no gaze direction, no `gaze_valid`.
- Pose comes from the MediaPipe matrix, not from PnP. The eye-width threshold applies to gaze only.
- `yaw`, `pitch`, `gaze_score` are **already EMA-filtered** (alpha = 0.5), although a comment calls them raw.
  The EMA resets when the face is lost. Inversion `x_k = 2 y_k - y_{k-1}` amplifies rounding and breaks on dropped frames.
- When `head_present` is false, yaw and pitch are placeholders (0), not measurements.
- Missing frames are not random: far more frequent in `distracted`.
- Split at `resume` markers, at large gaps and at negative dt. Never interpolate across them.
- Scenario labels are not instantaneous ground truth.

## Where things are

- `PLAN.md`: steps A1-A8 and B1-B8, comparisons, metrics, expected outcomes. Update the status as work proceeds.
- `DIARY.md`: decisions and results over time.
- `TODO.md`: manual tasks for the user, in Italian. Add an item when something needs the user.

## UI

Spec in `PLAN.md`. The app serves the Sigillum sessions only with `NMPROJ_PRIVATE=1`; demos use synthetic data. Official numbers, especially timings, come from CLI experiments, never from the UI.

## Theory notes

- The EMA uses `x_k`; textbook explicit Euler uses `x_{k-1}`. The EMA is also implicit Euler with `alpha = h/(tau+h)`.
- The Gershgorin lower bound on J^T J can be <= 0, hence uninformative; apply it after scaling.
- The spline matrix is strongly diagonally dominant. Gauss-Seidel and SOR iteration matrices are not normal: early rates follow norm bounds, not radii.
