# Engineering Case Study: Nonlinear Uncertainty Propagation — EKF vs UKF vs Monte Carlo

## One-Line Summary
The same initial Gaussian propagated three ways through large-amplitude pendulum dynamics — 5,000-sample Monte Carlo ground truth vs Jacobian linearization (EKF) vs a 5-point unscented transform (UKF) — with measured, not claimed, error traces.

https://github.com/rahulsoni0361/uncertainty-propagation/raw/main/code/02_uncertainty_propagation.mp4

## System Architecture & Engineering Constraints
- **Experiment Design**: Isolated the *prediction* step (no measurements, no process noise) because that is the only step where EKF and UKF differ; adding updates or Q would mask the divergence being measured.
- **Verification Method**: All three propagators share an identical RK4 integrator, so the measured gap is purely linearization error, not integration error. Errors are computed against the empirical MC mean/covariance every step and plotted live in the animation.
- **Boundary Failure Analysis**: UKF beats EKF on mean error 4.6x throughout, and on covariance error until t ≈ 4.5s — after which the true distribution is so banana-shaped that *both* Gaussian approximations fail together (final cov error: EKF 0.46, UKF 0.72). Reported in full rather than truncating the time window where both methods degrade.
- **Implementation Constraints**: Recursive sigma-point regeneration (Cholesky every step) as in a real UKF, not a one-shot propagation of five trajectories; sigma spread α = 1 chosen deliberately over the literature-default 1e-3, which is too timid to sample curvature in 2D.

## Measurement Results
- Time-averaged mean error: EKF 0.095, UKF 0.021 (4.6x)
- Final mean error: EKF 0.131, UKF 0.040
- Covariance error: UKF better until t ≈ 4.5 s; both diverge as the distribution goes non-Gaussian
- MC ground truth: 5,000 samples, vectorized RK4, dt = 0.01 s, T = 6 s

## Time Investment & Scale
~6 hours: dynamics and three propagators, integrator-consistency verification, and understanding why the final covariance number contradicted the expected "UKF wins everything" story.

## Repository Structure
- `code/02_uncertainty_propagation.py` — dynamics, three propagators, error metrics, animation
- `code/02_uncertainty_propagation.mp4` — rendered animation (white theme)
- `README.md` — technical case study

## How to Reproduce
1. Install requirements: `numpy`, `matplotlib` (+ ffmpeg on PATH).
2. Run `python code/02_uncertainty_propagation.py`.
3. Change `mu0` to 0.3 rad and re-run: small swings are locally linear and the EKF/UKF gap closes — the fastest way to see the regime boundary.

---
Built by **Rahul Soni** — [elexResearch](https://elexresearch.com/) · [Control & Estimation Case Study](https://elexresearch.com/extended-kalman-filter-ekf-inverted-pendulum/)
