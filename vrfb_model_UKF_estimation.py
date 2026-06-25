"""
VRFB model simulation and UKF state estimation.
"""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# SELECT DATASET
# ============================================================
# Use "FR60" or "FR75"
DATASET = "FR75"

# Folder where this Python file is stored
BASE_DIR = Path(__file__).resolve().parent


# ============================================================
# DATA LOADING
# ============================================================
def time_to_seconds(t_abs):
    """Convert t_abs column to seconds starting from zero, like MATLAB seconds(...)."""

    # If t_abs is already numeric
    t_num = pd.to_numeric(t_abs, errors="coerce")
    if t_num.notna().all():
        t = t_num.to_numpy(dtype=float)
        return t - t[0]

    # If t_abs is datetime
    t_datetime = pd.to_datetime(t_abs, errors="coerce")
    if t_datetime.notna().all():
        return (t_datetime - t_datetime.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    raise ValueError("Could not convert t_abs column to seconds.")


def load_dataset(dataset):
    """Load FR60 or FR75 measurement data."""

    if dataset == "FR60":
        filename = "20250822_CYCLE-no-pause_15x10_i100_i150_FR60_gamry_data.csv"
        row_start = 9877      # MATLAB 9878 becomes Python 9877
        row_end = 109878      # Python stop index is exclusive
        q_value = 0.060 / 60  # L/s, flow rate
        T_cell = 303.15       # K

    elif dataset == "FR75":
        filename = "20250811_CYCLE-no-pause_15x10_i100_i150_FR75_gamry_data.csv"
        row_start = 0
        row_end = 100000
        q_value = 0.075 / 60  # L/s, flow rate
        T_cell = 305.15       # K

    else:
        raise ValueError("DATASET must be 'FR60' or 'FR75'.")

    file_path = BASE_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"CSV file not found:\n{file_path}\n\n"
            "Make sure the CSV file is in the same folder as this Python script."
        )

    data = pd.read_csv(file_path)
    data = data.iloc[row_start:row_end, :].reset_index(drop=True)

    t = time_to_seconds(data["t_abs"])
    I = data["I_kl"].to_numpy(dtype=float)
    OCV = data["U_CH2"].to_numpy(dtype=float)
    ocp_neg = data["U_CH3"].to_numpy(dtype=float)
    ocp_pos = data["U_CH4"].to_numpy(dtype=float)

    q = q_value * np.ones_like(t)

    return data, t, I, OCV, ocp_neg, ocp_pos, q, T_cell


# ============================================================
# MODEL PARAMETERS AND MATRICES
# ============================================================
def create_model_matrices():
    """Create VRFB model parameters, A1/A2 matrices, and input vector."""

    # Physical constants
    R_u = 8.314          # J/(mol*K), universal gas constant
    F = 96485.33        # C/mol, Faraday constant

    # Crossover / diffusion coefficients
    k2 = 1.30e-11
    k3 = 1.25e-11
    k4 = 3.81e-12
    k5 = 3.10e-12
    k_ox = 0.0          # oxidation coefficient, set to zero here

    # Cell and stack geometry
    n = 1               # number of cells
    S_elec = 0.2 * 0.1  # m^2, electrode area
    d_mem = 50e-6       # m, membrane thickness
    d_e = 0.0018        # m, electrode thickness
    V_total = 3.0       # L, total electrolyte volume

    # Volume calculation
    v_c = d_e * S_elec * n * 1000       # L, cell volume
    v_t = (V_total - 2 * n * v_c) / 2   # L, tank volume per half-cell

    # Flow-exchange matrix
    A1 = np.array([
        [-1/(n*v_c), 0, 0, 0,  1/(n*v_c), 0, 0, 0],
        [0, -1/(n*v_c), 0, 0,  0, 1/(n*v_c), 0, 0],
        [0, 0, -1/(n*v_c), 0,  0, 0, 1/(n*v_c), 0],
        [0, 0, 0, -1/(n*v_c),  0, 0, 0, 1/(n*v_c)],
        [1/v_t, 0, 0, 0, -1/v_t, 0, 0, 0],
        [0, 1/v_t, 0, 0, 0, -1/v_t, 0, 0],
        [0, 0, 1/v_t, 0, 0, 0, -1/v_t, 0],
        [0, 0, 0, 1/v_t, 0, 0, 0, -1/v_t],
    ], dtype=float)

    # Crossover / diffusion matrix
    A2 = np.array([
        [-k2, 0, -k4, -2*k5, 0, 0, 0, 0],
        [0, -k3, 2*k4, 3*k5, 0, 0, 0, 0],
        [3*k2, 2*k3, -k4, 0, 0, 0, 0, 0],
        [-2*k2, -k3, 0, -k5, 0, 0, 0, 0],
        [0, 0, 0, 0, -k_ox*d_mem*S_elec*(v_t/v_c), 0, 0, 0],
        [0, 0, 0, 0, 0, -k_ox*d_mem*S_elec*(v_t/v_c), 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=float)

    # Current input vector
    b = np.array([1, -1, -1, 1, 0, 0, 0, 0], dtype=float)
    B_const = b / (F * v_c)

    # Constant multiplier used in A_k
    A2_factor = S_elec / d_mem / v_c

    params = {
        "R_u": R_u,
        "F": F,
        "n": n,
        "S_elec": S_elec,
        "d_mem": d_mem,
        "d_e": d_e,
        "V_total": V_total,
        "v_c": v_c,
        "v_t": v_t,
        "A2_factor": A2_factor,
    }

    return A1, A2, B_const, params


# ============================================================
# FORWARD EULER MODEL SIMULATION
# ============================================================
def apply_coulomb_efficiency(I, eta_coul=0.98):
    """Apply Coulomb-efficiency correction to charge and discharge current."""

    I_eff = I.copy()

    idx_chg = I >= 0
    idx_dch = I < 0

    I_eff[idx_chg] = eta_coul * I[idx_chg]
    I_eff[idx_dch] = (1 / eta_coul) * I[idx_dch]

    return I_eff


def simulate_model(t, q, I_eff, A1, A2, B_const, A2_factor):
    """Simulate the 8-state VRFB concentration model using Forward Euler."""

    N = len(t)
    X = np.zeros((8, N))

    # Initial concentrations
    x = np.array([0.18, 1.42, 1.42, 0.18, 0.18, 1.42, 1.42, 0.18], dtype=float)
    X[:, 0] = x

    for k in range(N - 1):
        dt = t[k + 1] - t[k]
        A_k = q[k] * A1 + A2_factor * A2

        x = x + dt * (A_k @ x + B_const * I_eff[k])
        X[:, k + 1] = x

    return X


# ============================================================
# UKF FUNCTIONS
# ============================================================
def unscented_transform(chi, Wm, Wc, noise_cov):
    """Compute weighted mean and covariance from sigma points."""

    m = chi @ Wm
    Xc = chi - m[:, None]
    P = (Xc * Wc) @ Xc.T + noise_cov

    return m, P


def safe_cholesky(P):
    """Cholesky decomposition with small numerical jitter for stability."""

    P = 0.5 * (P + P.T)
    jitter = 1e-12

    for _ in range(10):
        try:
            return np.linalg.cholesky(P + jitter * np.eye(P.shape[0]))
        except np.linalg.LinAlgError:
            jitter *= 10

    raise np.linalg.LinAlgError("Cholesky failed. P is not positive definite.")


def state_fcn(x, A_k, B_const, I_k, dt):
    """State transition function using Forward Euler."""
    return x + dt * (A_k @ x + B_const * I_k)


def meas_fcn(x):
    """Measurement function used by the UKF."""
    return np.array([
        x[4] / x[5],   # x5 / x6 in MATLAB notation
        x[7] / x[6],   # x8 / x7 in MATLAB notation
    ], dtype=float)


def run_ukf(t, q, I_eff, X, A1, A2, B_const, A2_factor):
    """Run Unscented Kalman Filter for concentration state estimation."""

    start_time = time.time()

    # UKF parameters
    L = 8
    alpha = 1e-3
    beta = 2
    kappa = 0

    Q = 1e-9 * np.eye(L)   # process noise covariance
    R = 1e-2 * np.eye(2)   # measurement noise covariance

    lambda_ = alpha**2 * (L + kappa) - L
    gamma = np.sqrt(L + lambda_)

    # Sigma-point weights
    wm0 = lambda_ / (L + lambda_)
    wc0 = wm0 + (1 - alpha**2 + beta)

    Wm = np.concatenate(([wm0], np.full(2 * L, 1 / (2 * (L + lambda_)))))
    Wc = np.concatenate(([wc0], np.full(2 * L, 1 / (2 * (L + lambda_)))))

    # Initial estimate and covariance
    x_hat = np.array([1.5, 0.1, 0.6, 1.0, 1.1, 0.5, 0.9, 0.7], dtype=float)
    P = 1e-2 * np.eye(L)

    X_ukf = np.zeros((L, len(t)))
    X_ukf[:, 0] = x_hat

    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        A_k = q[k] * A1 + A2_factor * A2

        # 1) Generate sigma points
        S = safe_cholesky(P)
        chi = np.column_stack([
            x_hat,
            x_hat[:, None] + gamma * S,
            x_hat[:, None] - gamma * S,
        ])

        # 2) Prediction
        chi_pred = np.zeros_like(chi)

        for i in range(2 * L + 1):
            chi_pred[:, i] = state_fcn(chi[:, i], A_k, B_const, I_eff[k], dt)

        x_pred, P_pred = unscented_transform(chi_pred, Wm, Wc, Q)

        # 3) Measurement update
        z_sigma = np.zeros((2, 2 * L + 1))

        for i in range(2 * L + 1):
            z_sigma[:, i] = meas_fcn(chi_pred[:, i])

        z_pred, P_zz = unscented_transform(z_sigma, Wm, Wc, R)

        Xc = chi_pred - x_pred[:, None]
        Zc = z_sigma - z_pred[:, None]

        P_xz = (Xc * Wc) @ Zc.T
        K = np.linalg.solve(P_zz.T, P_xz.T).T

        # Simulated measurement from model states
        z_k = np.array([
            X[4, k] / X[5, k],
            X[7, k] / X[6, k],
        ], dtype=float)

        x_hat = x_pred + K @ (z_k - z_pred)
        P = P_pred - K @ P_zz @ K.T
        P = 0.5 * (P + P.T)

        X_ukf[:, k + 1] = x_hat

    print(f"UKF runtime = {time.time() - start_time:.3f} seconds")

    return X_ukf


# ============================================================
# PLOTTING
# ============================================================

from matplotlib.lines import Line2D
def plot_concentration_dynamics(t, X, X_ukf):
    """Plot concentration dynamics of model states and UKF estimates."""

    plt.figure(figsize=(12, 6))

    # Solid lines: model concentrations
    plt.plot(t, X.T, "-", linewidth=1.2)

    # Dashed lines: UKF estimated concentrations
    plt.plot(t, X_ukf.T, "--", linewidth=1.2)

    plt.xlabel("Time [s]")
    plt.ylabel("Concentration [mol/L]")
    #plt.title(f"{DATASET}: Concentration dynamics of discrete model and UKF estimation at")
    plt.title("Concentration dynamics of discrete model and UKF estimation at flow rate 75 mL/min")
    plt.grid(True)

    legend_lines = [
        Line2D([0], [0], linestyle="-", linewidth=1.8,
               label="Modeled concentration"),
        Line2D([0], [0], linestyle="--", linewidth=1.8,
               label="UKF estimated concentration"),
    ]

    plt.legend(handles=legend_lines, loc="best")
    plt.tight_layout()
    plt.show()

def plot_relative_error(t, X, X_ukf):
    """Plot relative error for all 8 states in one figure."""

    eps = 1e-12
    relative_error = np.abs((X - X_ukf) / (X + eps)) * 100

    plt.figure(figsize=(12, 6))

    for i in range(8):
        plt.plot(t, relative_error[i, :], label=f"x{i+1}")

    plt.xlabel("Time [s]")
    plt.ylabel("Relative error [%]")
    #plt.title(f"{DATASET}: Relative error of 8 concentration states")
    plt.title(" Relative error of 8 concentration states at flow rate 75 mL/min ")
    plt.legend(ncol=4, fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ============================================================
# MAIN SCRIPT
# ============================================================
def main():
    data, t, I, OCV, ocp_neg, ocp_pos, q, T_cell = load_dataset(DATASET)

    print(f"Dataset = {DATASET}")
    print(f"Number of samples = {len(t)}")
    print(f"T_cell = {T_cell} K")

    I_eff = apply_coulomb_efficiency(I)

    A1, A2, B_const, params = create_model_matrices()

    X = simulate_model(
        t=t,
        q=q,
        I_eff=I_eff,
        A1=A1,
        A2=A2,
        B_const=B_const,
        A2_factor=params["A2_factor"],
    )

    X_ukf = run_ukf(
        t=t,
        q=q,
        I_eff=I_eff,
        X=X,
        A1=A1,
        A2=A2,
        B_const=B_const,
        A2_factor=params["A2_factor"],
    )

    plot_concentration_dynamics(t, X, X_ukf)
    plot_relative_error(t, X, X_ukf)


if __name__ == "__main__":
    main()



