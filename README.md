# Head pose and its time series: a comparison of numerical methods

Exam project for *Numerical Methods for Scientific Computing* (LM-18, 2026/27).

A camera watches a person. Two numerical problems stand between the video and a measure of how long the person looks away:

- **Project A, one frame.** Recover the rotation and translation of the head from 2D facial landmarks and a 3D face model
  (perspective-n-point, nonlinear least squares in six unknowns).
- **Project B, the series.** Turn the resulting angles, with irregular steps, missing frames and a filter already applied,
  into an index of time spent looking away.

The application is context. The point is the **comparison between methods**: about forty of them, all implemented from scratch,
compared under equal conditions against a prediction written before the experiment.

![Pipeline: Project A turns each frame into a pose, Project B turns the poses into an index](report/figures/pipeline.png)

## The comparisons

| Step | Question | Methods compared |
|------|----------|------------------|
| A1 | Is the analytic Jacobian right? | analytic vs finite differences |
| A2 | A linear starting pose | DLT with and without Hartley normalization |
| A3 | The inner linear step | normal equations (Cholesky), QR, SVD |
| A4 | The nonlinear solver | Gauss-Newton, Levenberg-Marquardt, gradient descent, nonlinear CG, ADAM |
| A5 | Wrong landmarks | least squares, Huber and Tukey by IRLS |
| A6 | Where to start on a video | DLT, fixed pose, previous frame |
| A7 | Is this pose reliable? | scores: kappa(J), sigma_min, residual scale, eye width, covariance; Gershgorin vs inverse iteration vs SVD |
| A8 | The methods on real recordings | all of the above, with a calibrated camera (Zhang) |
| B1 | What the real series look like | measurement only, feeds the synthetic signals |
| B2 | The spline system | Thomas, Jacobi, Gauss-Seidel, SOR |
| B3 | Filling gaps | Lagrange, Newton, Chebyshev, cubic splines, linear |
| B4a | The EMA filter as an ODE | explicit Euler, Heun, RK4, AB2, exact solution |
| B4b | Smoothing | local polynomial fits (Cholesky vs QR) vs EMA |
| B5 | The index as an integral | trapezoid, Simpson, Romberg, adaptive quadrature |
| B6 | Uncertainty of the index | Monte Carlo, antithetic variates, Halton, scrambled Sobol |
| B7 | The index on 97 recorded sessions | |
| B8 | Head and eyes on our recordings | |

Each comparison follows the same structure: problem, methods with cost and assumptions, prediction, experiment, a figure and a table,
verdict. Verdicts are claims checked by the code against the data (`nmproj/experiments/report.py`), so a rerun that contradicts a
sentence fails loudly.

## Main findings

- **Pose:** Levenberg-Marquardt with Marquardt scaling, started from the previous frame or a normalized DLT, Cholesky for the inner step.
  It costs what Gauss-Newton costs near the solution and converges from 150 degrees away.
- **Index:** Thomas for the spline system, linear filling of short gaps, the exact formula for the filter, the trapezoid on the samples.
  Every quadrature rule is far more accurate than the data; how missing frames are treated moves the index by several points.
- **Expected winners that lost:** LM and nonlinear CG reached far beyond the predicted basin; linear interpolation beat splines on
  noisy gaps; explicit integrators did not blow up after a hole.
- **Real data:** on six real takes, robust fits never differed from least squares by more than 5 degrees, and the covariance did not
  describe the variation of the pose. Synthetic conclusions transfer only as far as their models.

Full discussion in the [report](report/REPORT.md) ([PDF](report/slides/Head%20pose%20report.pdf)); slides in
[`PresentazionePPT.pdf`](report/slides/PresentazionePPT.pdf) (Italian).

## Repository

```
nmproj/methods/      the methods (SVD, QR, Cholesky, solvers, IRLS, splines, integrators, quadrature, QMC, calibration)
nmproj/problems/     synthetic problems, face model, camera, metrics, loaders for real data
nmproj/experiments/  one module per step (a1.py ... b8.py) and the verdict checker
results/<step>/      saved data, figures and report.json of each experiment
tests/               unit and experiment tests, plus mutation scripts in tools/
app/                 interactive pages (FastAPI + Three.js)
report/              final technical report (REPORT.md, PDF in slides/) and the presentation (slides/PresentazionePPT.pdf)
DIARY.md             dated log of decisions, predictions and results
PLAN.md              steps, metrics and expected outcomes
reviews/             independent reviews and the evidence behind them
```

Libraries (NumPy/LAPACK, SciPy, OpenCV `solvePnP` and calibration) are used only as references to validate our own implementations.

## Running it

Python 3.11, with [uv](https://github.com/astral-sh/uv):

```
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
.venv/bin/python -m pytest                        # tests
.venv/bin/python -m nmproj run A4                 # an experiment: A1-A8, B1, B2, B3, B4a, B4b, B5-B8, A4_tune (ADAM tuning)
.venv/bin/python tools/mutations.py               # known errors: do the tests notice?
.venv/bin/python tools/random_mutations.py 120 1  # the same with random errors
.venv/bin/python -m uvicorn app.server:app        # UI at http://127.0.0.1:8000, synthetic data only
```

A run overwrites `results/<step>/`: to compare with the saved results, run on a copy. Seeds are fixed.
Timings in the report come from the command line, never from the UI.

### Private data

B1 and B7 use the Sigillum sessions, B8 and A8 use recordings of two consenting participants. Neither is in the repository:
the sessions' folder is read from a local, gitignored `sigillum_path.txt`, and the recordings never leave the recording computer.
`NMPROJ_PRIVATE=1 .venv/bin/python -m uvicorn app.server:app` also serves the Sigillum sessions: on that computer only, never on a
shared screen.

Recording for A8 uses a separate environment (OpenCV with windows, MediaPipe):

```
uv venv --python 3.11 .venv-capture
uv pip install --python .venv-capture/bin/python -r tools/requirements-capture.lock.txt
.venv-capture/bin/python tools/calibration_capture.py 35        # chessboard photos
.venv-capture/bin/python tools/record_session.py A 1 glasses    # guided recording: person A, take 1, with glasses
.venv-capture/bin/python tools/extract_landmarks.py recordings/sessions/<folder>
```

Everything under `recordings/` shows faces: never commit or share it.

## Third party

- `nmproj/data/canonical_face_model.obj`: MediaPipe canonical face model, Apache 2.0.
- `app/static/vendor`: Three.js 0.160.0, MIT.
