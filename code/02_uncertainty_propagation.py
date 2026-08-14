"""
Project 2: Nonlinear Uncertainty Propagation — EKF vs UKF vs Monte Carlo truth

Setup:
  - Large-amplitude (hanging) pendulum: theta_ddot = -(g/L) sin(theta) - b*theta_dot
    Strongly nonlinear because the oscillation period depends on amplitude,
    so an initial Gaussian cloud in phase space shears into a "banana".
  - We propagate the SAME initial Gaussian three ways:
      1. Monte Carlo (5000 samples through the true nonlinear dynamics) = ground truth
      2. EKF-style: mean through nonlinear f, covariance through the Jacobian (linearization)
      3. UKF-style: 5 sigma points through nonlinear f, recombined (unscented transform)
  - No measurements, no process noise: this isolates the PREDICTION step,
    which is where EKF and UKF actually differ.
  - Punchline: the EKF ellipse stays honest only while the cloud is still
    locally linear; the UKF tracks the true mean and covariance far longer
    at the cost of 5 function evaluations instead of 1 + a Jacobian.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ---------------------------------------------------------------------------
# Physical / simulation parameters
# ---------------------------------------------------------------------------
g = 9.81
L = 1.0
b = 0.05           # light damping so the shear develops over several swings

dt = 0.01
T = 6.0
N = int(T / dt)

# Initial Gaussian: large swing amplitude -> strongly amplitude-dependent period
mu0 = np.array([1.8, 0.0])                 # mean: released from 1.8 rad
P0 = np.diag([0.10**2, 0.25**2])           # uncertainty in angle and rate

N_MC = 5000
rng = np.random.default_rng(11)

def f_cont(x):
    """Continuous-time dynamics of the (hanging) pendulum. x = [theta, theta_dot]."""
    return np.array([x[1], -(g / L) * np.sin(x[0]) - b * x[1]])

def rk4_step(x):
    """One RK4 integration step of the true nonlinear dynamics."""
    k1 = f_cont(x)
    k2 = f_cont(x + 0.5 * dt * k1)
    k3 = f_cont(x + 0.5 * dt * k2)
    k4 = f_cont(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def A_jacobian(x):
    """
    Continuous-time Jacobian of the dynamics, evaluated at x.
    A = d(f_cont)/dx = [[0, 1], [-(g/L) cos(theta), -b]]
    This is the linearization the EKF trusts.
    """
    return np.array([
        [0.0, 1.0],
        [-(g / L) * np.cos(x[0]), -b]
    ])

# ---------------------------------------------------------------------------
# 1) Monte Carlo ground truth
# ---------------------------------------------------------------------------
samples = rng.multivariate_normal(mu0, P0, size=N_MC)
mc_hist = np.zeros((N, N_MC, 2))
for k in range(N):
    # vectorized RK4 over all samples
    x = samples
    k1 = np.column_stack([x[:, 1], -(g / L) * np.sin(x[:, 0]) - b * x[:, 1]])
    xk = x + 0.5 * dt * k1
    k2 = np.column_stack([xk[:, 1], -(g / L) * np.sin(xk[:, 0]) - b * xk[:, 1]])
    xk = x + 0.5 * dt * k2
    k3 = np.column_stack([xk[:, 1], -(g / L) * np.sin(xk[:, 0]) - b * xk[:, 1]])
    xk = x + dt * k3
    k4 = np.column_stack([xk[:, 1], -(g / L) * np.sin(xk[:, 0]) - b * xk[:, 1]])
    samples = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    mc_hist[k] = samples

mc_mean = mc_hist.mean(axis=1)                                   # (N, 2)
mc_cov = np.array([np.cov(mc_hist[k].T) for k in range(N)])      # (N, 2, 2)

# ---------------------------------------------------------------------------
# 2) EKF-style propagation (linearized covariance)
# ---------------------------------------------------------------------------
ekf_mean = np.zeros((N, 2))
ekf_cov = np.zeros((N, 2, 2))
x_e, P_e = mu0.copy(), P0.copy()
for k in range(N):
    # Mean propagates through the full nonlinear dynamics (standard EKF)
    x_e = rk4_step(x_e)
    # Covariance propagates through the LINEARIZATION: Phi ~= I + A*dt
    Phi = np.eye(2) + A_jacobian(x_e) * dt
    P_e = Phi @ P_e @ Phi.T
    ekf_mean[k] = x_e
    ekf_cov[k] = P_e

# ---------------------------------------------------------------------------
# 3) UKF-style propagation (unscented transform, recursive)
# ---------------------------------------------------------------------------
n = 2
alpha, kappa, beta = 1.0, 1.0, 2.0
lam = alpha**2 * (n + kappa) - n
Wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
Wc = Wm.copy()
Wm[0] = lam / (n + lam)
Wc[0] = lam / (n + lam) + (1 - alpha**2 + beta)

ukf_mean = np.zeros((N, 2))
ukf_cov = np.zeros((N, 2, 2))
sig_hist = np.zeros((N, 2 * n + 1, 2))
x_u, P_u = mu0.copy(), P0.copy()
for k in range(N):
    # Draw sigma points from the current mean/covariance
    S = np.linalg.cholesky((n + lam) * P_u)
    sig = np.vstack([x_u, x_u + S.T, x_u - S.T])      # (5, 2)
    # Push every sigma point through the FULL nonlinear dynamics — no Jacobian anywhere
    sig = np.array([rk4_step(s) for s in sig])
    # Recombine into mean and covariance
    x_u = Wm @ sig
    d = sig - x_u
    P_u = sum(Wc[i] * np.outer(d[i], d[i]) for i in range(2 * n + 1))
    ukf_mean[k] = x_u
    ukf_cov[k] = P_u
    sig_hist[k] = sig

# ---------------------------------------------------------------------------
# Error metrics vs Monte Carlo truth
# ---------------------------------------------------------------------------
time = np.arange(N) * dt
ekf_mean_err = np.linalg.norm(ekf_mean - mc_mean, axis=1)
ukf_mean_err = np.linalg.norm(ukf_mean - mc_mean, axis=1)
ekf_cov_err = np.linalg.norm(ekf_cov - mc_cov, axis=(1, 2))
ukf_cov_err = np.linalg.norm(ukf_cov - mc_cov, axis=(1, 2))

print(f"Final mean error   EKF: {ekf_mean_err[-1]:.4f}   UKF: {ukf_mean_err[-1]:.4f}")
print(f"Final cov error    EKF: {ekf_cov_err[-1]:.4f}   UKF: {ukf_cov_err[-1]:.4f}")

# ---------------------------------------------------------------------------
# Rendering (white theme, series palette)
# ---------------------------------------------------------------------------
plt.rcParams["font.family"] = "DejaVu Sans"
BG = "#ffffff"
PANEL = "#fafafa"
GRID = "#e0e0e0"
CYAN = "#0277bd"      # UKF
ORANGE = "#f57c00"    # EKF
GRAY = "#616161"
GREEN = "#2e7d32"     # Monte Carlo truth
MAGENTA = "#c2185b"

fig = plt.figure(figsize=(14, 8), facecolor=BG)
gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0], height_ratios=[1, 1],
                       left=0.06, right=0.97, top=0.82, bottom=0.09,
                       wspace=0.28, hspace=0.38)

ax_phase = fig.add_subplot(gs[:, 0])
ax_merr = fig.add_subplot(gs[0, 1])
ax_cerr = fig.add_subplot(gs[1, 1])

for ax in [ax_phase, ax_merr, ax_cerr]:
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)

fig.suptitle("Nonlinear Uncertainty Propagation — Linearization (EKF) vs Sigma Points (UKF)",
             color="#212121", fontsize=15, fontweight="bold", y=0.975)
fig.text(0.5, 0.925,
         "Same initial Gaussian, propagated 3 ways through large-swing pendulum dynamics  ·  5000-sample Monte Carlo = ground truth",
         color=GRAY, fontsize=10, ha="center")

# --- Phase-space panel ---
ax_phase.set_xlim(-2.6, 2.6)
ax_phase.set_ylim(-6.5, 6.5)
ax_phase.set_title("Phase space  (θ, θ̇)  —  cloud shears into a banana; which ellipse stays honest?",
                   color="#212121", fontsize=10)
ax_phase.set_xlabel("θ (rad)", color=GRAY, fontsize=9)
ax_phase.set_ylabel("θ̇ (rad/s)", color=GRAY, fontsize=9)

cloud = ax_phase.scatter([], [], s=2, color=GRAY, alpha=0.15, zorder=2)
ell_mc = patches.Ellipse((0, 0), 0, 0, angle=0, edgecolor=GREEN, facecolor="none",
                          linewidth=2.2, linestyle="-", zorder=5)
ell_ekf = patches.Ellipse((0, 0), 0, 0, angle=0, edgecolor=ORANGE, facecolor="none",
                           linewidth=2.2, linestyle="--", zorder=6)
ell_ukf = patches.Ellipse((0, 0), 0, 0, angle=0, edgecolor=CYAN, facecolor="none",
                           linewidth=2.2, linestyle="-.", zorder=6)
for e in (ell_mc, ell_ekf, ell_ukf):
    ax_phase.add_patch(e)
sig_pts, = ax_phase.plot([], [], "o", color=CYAN, markersize=5, zorder=7,
                          markerfacecolor="none", markeredgewidth=1.6)

legend_elems = [
    plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY, alpha=0.5,
               markersize=6, label="Monte Carlo cloud (truth)"),
    plt.Line2D([0], [0], color=GREEN, lw=2.2, label="MC covariance (2σ)"),
    plt.Line2D([0], [0], color=ORANGE, lw=2.2, ls="--", label="EKF (Jacobian) 2σ"),
    plt.Line2D([0], [0], color=CYAN, lw=2.2, ls="-.", label="UKF (sigma points) 2σ"),
    plt.Line2D([0], [0], marker="o", color=CYAN, lw=0, markerfacecolor="none",
               markersize=6, label="sigma points (only 5!)"),
]
ax_phase.legend(handles=legend_elems, loc="upper right", frameon=False,
                labelcolor="#212121", fontsize=8)

# --- Mean-error panel ---
ax_merr.set_xlim(0, T)
ax_merr.set_ylim(0, max(ekf_mean_err.max(), ukf_mean_err.max()) * 1.15)
ax_merr.set_title("‖mean − MC mean‖ — where linearization bias shows up", color="#212121", fontsize=10)
ax_merr.set_ylabel("error", color=GRAY, fontsize=9)
l_me, = ax_merr.plot([], [], color=ORANGE, linewidth=2.2, linestyle="--", label="EKF")
l_mu, = ax_merr.plot([], [], color=CYAN, linewidth=2.2, linestyle="-.", label="UKF")
ax_merr.legend(loc="upper left", frameon=False, labelcolor="#212121", fontsize=8)

# --- Covariance-error panel ---
ax_cerr.set_xlim(0, T)
ax_cerr.set_ylim(0, max(ekf_cov_err.max(), ukf_cov_err.max()) * 1.15)
ax_cerr.set_title("‖P − MC covariance‖_F — is the filter's confidence honest?", color="#212121", fontsize=10)
ax_cerr.set_xlabel("time (s)", color=GRAY, fontsize=9)
ax_cerr.set_ylabel("error", color=GRAY, fontsize=9)
l_ce, = ax_cerr.plot([], [], color=ORANGE, linewidth=2.2, linestyle="--", label="EKF")
l_cu, = ax_cerr.plot([], [], color=CYAN, linewidth=2.2, linestyle="-.", label="UKF")
ax_cerr.legend(loc="upper left", frameon=False, labelcolor="#212121", fontsize=8)

time_text = fig.text(0.06, 0.02, "", color="#212121", fontsize=10, family="monospace")

def cov_ellipse_params(P2):
    """Width, height, angle for a 2-sigma covariance ellipse via eigendecomposition."""
    vals, vecs = np.linalg.eigh(P2)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * 2 * np.sqrt(vals)
    return width, height, angle

STRIDE = 3
frame_idx = list(range(0, N, STRIDE))
CLOUD_SHOW = 1500   # plot a subset of the 5000 samples for rendering speed

def init():
    return []

def animate(i):
    k = frame_idx[i]

    # Monte Carlo cloud (subset) + its empirical ellipse
    cloud.set_offsets(mc_hist[k, :CLOUD_SHOW])
    w, h, a = cov_ellipse_params(mc_cov[k])
    ell_mc.set_center(mc_mean[k]); ell_mc.width, ell_mc.height, ell_mc.angle = w, h, a

    # EKF ellipse
    w, h, a = cov_ellipse_params(ekf_cov[k])
    ell_ekf.set_center(ekf_mean[k]); ell_ekf.width, ell_ekf.height, ell_ekf.angle = w, h, a

    # UKF ellipse + its 5 sigma points
    w, h, a = cov_ellipse_params(ukf_cov[k])
    ell_ukf.set_center(ukf_mean[k]); ell_ukf.width, ell_ukf.height, ell_ukf.angle = w, h, a
    sig_pts.set_data(sig_hist[k, :, 0], sig_hist[k, :, 1])

    # Error traces
    t_slice = time[:k+1]
    l_me.set_data(t_slice, ekf_mean_err[:k+1])
    l_mu.set_data(t_slice, ukf_mean_err[:k+1])
    l_ce.set_data(t_slice, ekf_cov_err[:k+1])
    l_cu.set_data(t_slice, ukf_cov_err[:k+1])

    time_text.set_text(
        f"t = {time[k]:4.2f}s   |   mean err  EKF {ekf_mean_err[k]:.3f}  UKF {ukf_mean_err[k]:.3f}"
        f"   |   cov err  EKF {ekf_cov_err[k]:.3f}  UKF {ukf_cov_err[k]:.3f}")
    return []

writer = FFMpegWriter(fps=30, bitrate=4000)
anim = FuncAnimation(fig, animate, init_func=init, frames=len(frame_idx), blit=False)
temp_path = "/tmp/02_uncertainty_propagation.mp4"
anim.save(temp_path, writer=writer, dpi=150)
print(f"Animation saved to temp: {temp_path}")
