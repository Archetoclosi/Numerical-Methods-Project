# Plan

Status: A1 to A8 and B1 to B8 done, final review corrected, first complete draft of the report in report/REPORT.md (2026-11-27). Rules and data notes are in `CLAUDE.md`, history in `DIARY.md`,
the user's manual tasks in `TODO.md`. Expected outcomes are predictions to test, not results.

## Project A

Order: A1 to A8. Reference for validation: OpenCV `solvePnP`.

| Step | Comparison | Measures | Expected |
|---|---|---|---|
| A1 | none: projection, analytic Jacobian, synthetic generator | finite-difference check | - |
| A2 | DLT with / without Hartley | kappa(A), pose error | normalized much better conditioned |
| A3 | Cholesky / QR / SVD for the GN step | step error as kappa(J) grows, time | Cholesky loses digits first (kappa squared); cheapest when kappa is small |
| A4 (main) | GN / LM / gradient / NCG (FR, PR) / ADAM | iterations, F and J evaluations, time, order, basin of convergence, stopping criteria | GN and LM fast near the solution, LM more robust far away; gradient and ADAM slow |
| A5 | LS vs Huber (IRLS) | pose error vs outlier fraction | Huber holds longer, not at every fraction |
| A6 | DLT vs warm start | iterations, failures | warm start better for small motion |
| A7 | kappa(J), sigma_min, covariance vs eye-width threshold | ROC against actual error | open question |
| A8 | Our calibration against OpenCV; LM, robust losses, starts and default camera on our recordings, plus the MediaPipe matrix | agreement, residuals, jitter, iterations | no ground truth; MediaPipe is not independent |

A7 also covers inverse power iteration for the smallest eigenvalue of J^T J, with Gershgorin as a preliminary check.

Synthetic sweeps: noise variance, outlier fraction, yaw 0 to 90 degrees. Metrics also include angular error and convergence rate.

## Project B

Order: B1 to B7.

| Step | Comparison | Measures | Expected |
|---|---|---|---|
| B1 | none: synthetic generator, JSONL reader, segmentation | dt and gap statistics from Sigillum | - |
| B2 | Thomas / Jacobi / Gauss-Seidel / SOR | iterations, time, theoretical vs observed spectral radius | Thomas wins; SOR saves about 15% (non-normal iteration matrices) |
| B3 | Lagrange / Newton / Chebyshev / cubic splines (natural, not-a-knot) | error vs gap length, cost, Runge phenomenon | splines safer on long gaps |
| B4a | explicit Euler / implicit Euler / Heun / RK4 / exact, for the EMA as ODE | order, stability, variable step | explicit Euler stable only for h < 2 tau |
| B4b | Savitzky-Golay (normal equations vs QR) vs EMA | residual noise vs delay | trade-off, to be measured |
| B5 | trapezoid / Simpson / Romberg / adaptive | error vs evaluations of g | order visible on smooth pieces; non-uniform Simpson may lose order |
| B6 | Monte Carlo on the index | log-log slope, false alarm probability | -1/2 |
| B7 | Best methods on Sigillum sessions | false alarms, cost, residual jitter | no angle ground truth |

| B8 | Index from yaw, yaw and pitch, head and eyes, on our recordings | AUC phone cues against natural use | two people, instructed cues |

Not planned: PINNs.

## User interface

Local web app: FastAPI over `nmproj`, plain HTML/JS, Plotly, Three.js, KaTeX. Dark, English, no math in JS.
One page per step with Explore (live case) and Results (saved CLI experiments). A method keeps its color and dash everywhere.
A step is done when it has methods, tests, experiment, UI page and diary entry. Style: `mockups/a4.html` (approved, may still change).

## Open design points

- 3D face model and rigid landmark subset
- Intrinsics K for synthetic data
- Noise levels, outlier model, number of trials, stopping tolerances
- Maximum gap length to reconstruct; longer gaps stay unknown
