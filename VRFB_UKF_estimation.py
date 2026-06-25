"""
VRFB concentration dynamics and UKF estimation.

This script loads Gamry CSV data, runs an 8-state VRFB concentration model
using forward Euler integration, and compares the model states with UKF estimates.

Place this file in the same folder as the CSV data files, then run:

    python vrfb_ukf_clean.py
"""

from dataclasses import dataclass
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Choose: "FR60" or "FR75"
SELECTED_DATASET = "FR75"

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetConfig:
    filename: str
    start_index: int
    end_index: int
    flow_rate_l_min: float
    temperature_k: float


DATASETS = {
    "FR60": DatasetConfig(
        filename="20250822_CYCLE-no-pause_15x10_i100_i150_FR60_gamry_data.csv",
        start_index=9877,       # MATLAB 9878 becomes Python 9877
        end_index=109878,       # Python stop index is exclusive
        flow_rate_l_min=0.060,
        temperature_k=303.15,
    ),
    "FR75": DatasetConfig(
        filename="20250811_CYCLE-no-pause_15x10_i100_i150_FR75_gamry_data.csv",
        start_index=0,
        end_index=100000,
        flow_rate_l_min=0.075,
        temperature_k=305.15,
    ),
}


def time_to_seconds(t_abs: pd.Series) -> np.ndarray:
    """Convert the t_abs column to seconds starting from zero."""

    # First try numeric time values
    numeric_time = pd.to_numeric(t_abs, errors="coerce")
    if numeric_time.notna().all():
        time_values = numeric_time.to_numpy(dtype=float)
        return time_values - time_values[0]

    # If not numeric, try datetime values
    datetime_time = pd.to_datetime(t_abs, errors="coerce")
    if datetime_time.notna().all():
        return (datetime_time - datetime_time.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    raise ValueError("Could not convert 't_abs' to seconds.")


def load_dataset(dataset_name: str, base_dir: Path):
    """Load the selected CSV dataset and return simulation inputs."""

    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Use 'FR60' or 'FR75'.")

    config = DATASETS[dataset_name]
    file_path = base_dir / config.filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"CSV file not found:\n{file_path}\n\n"
            "Keep the Python script and CSV files in the same folder."
        )

    data = pd.read_csv(file_path)
    data = data.iloc[config.start_index:config.end_index].reset_index(drop=True)

    t = time_to_seconds(data["t_abs"])
    current = data["I_kl"].to_numpy(dtype=float)

    # These are loaded for later analysis/plots if needed.
    ocv = data["U_CH2"].to_numpy(dtype=float)
    ocp_negative = data["U_CH3"].to_numpy(dtype=float)
    ocp_positive = data["U_CH4"].to_numpy(dtype=float)

    # MATLAB: q = (flow_rate / 60) * ones(size(t))
    flow_rate = (config.flow_rate_l_min / 60.0) * np.ones_like(t)

    return data, t, current, ocv, ocp_negative, ocp_positive, flow_rate, config.temperature_k


def apply_coulomb_efficiency(current: np.ndarray, eta: float = 0.98) -> np.ndarray:
    """Apply Coulomb efficiency correction for charge and discharge current."""

    effective_current = current.copy()
    effective_current[current >= 0] *= eta
    effective_current[current < 0] /= eta

    return effective_current


def build_system_matrices():
    """Create model parameters and system matrices for the VRFB model."""

    faraday_constant = 96485.33

    k2 = 1.30e-11
    k3 = 1.25e-11
    k4 = 3.81e-12
    k5 = 3.10e-12
    k_ox = 0.0

    number_of_cells = 1
    electrode_area = 0.2 * 0.1
    membrane_thickness = 50e-6
    electrode_thickness = 0.0018
    total_volume = 3.0

    cell_volume = electrode_thickness * electrode_area * number_of_cells * 1000
    tank_volume = (total_volume - 2 * number_of_cells * cell_volume) / 2

    A1 = np.array([
        [-1/(number_of_cells*cell_volume), 0, 0, 0, 1/(number_of_cells*cell_volume), 0, 0, 0],
        [0, -1/(number_of_cells*cell_volume), 0, 0, 0, 1/(number_of_cells*cell_volume), 0, 0],
        [0, 0, -1/(number_of_cells*cell_volume), 0, 0, 0, 1/(number_of_cells*cell_volume), 0],
        [0, 0, 0, -1/(number_of_cells*cell_volume), 0, 0, 0, 1/(number_of_cells*cell_volume)],
        [1/tank_volume, 0, 0, 0, -1/tank_volume, 0, 0, 0],
        [0, 1/tank_volume, 0, 0, 0, -1/tank_volume, 0, 0],
        [0, 0, 1/tank_volume, 0, 0, 0, -1/tank_volume, 0],
        [0, 0, 0, 1/tank_volume, 0, 0, 0, -1/tank_volume],
    ], dtype=float)

    A2 = np.array([
        [-k2, 0, -k4, -2*k5, 0, 0, 0, 0],
        [0, -k3, 2*k4, 3*k5, 0, 0, 0, 0],
        [3*k2, 2*k3, -k4, 0, 0, 0, 0, 0],
        [-2*k2, -k3, 0, -k5, 0, 0, 0, 0],
        [0, 0, 0, 0, -k_ox*membrane_thickness*electrode_area*(tank_volume/cell_volume), 0, 0, 0],
        [0, 0, 0, 0, 0, -k_ox*membrane_thickness*electrode_area*(tank_volume/cell_volume), 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=float)

    reaction_vector = np.array([1, -1, -1, 1, 0, 0, 0, 0], dtype=float)
    input_vector = reaction_vector / (faraday_constant * cell_volume)

    diffusion_factor = electrode_area / membrane_thickness / cell_volume

    return A1, A2, input_vector, diffusion_factor


def simulate_forward_euler(t, flow_rate, effective_current, A1, A2, input_vector, diffusion_factor):
    """Run the 8-state VRFB model using forward Euler integration."""

    n_samples = len(t)
    states = np.zeros((8, n_samples))

    x = np.array([0.18, 1.42, 1.42, 0.18, 0.18, 1.42, 1.42, 0.18], dtype=float)
    states[:, 0] = x

    for k in range(n_samples - 1):
        dt = t[k + 1] - t[k]
        A_k = flow_rate[k] * A1 + diffusion_factor * A2

        x = x + dt * (A_k @ x + input_vector * effective_current[k])
        states[:, k + 1] = x

    return states


def unscented_transform(sigma_points, mean_weights, covariance_weights, noise_cov):
    """Compute mean and covariance from sigma points."""

    mean = sigma_points @ mean_weights
    centered_points = sigma_points - mean[:, None]
    covariance = (centered_points * covariance_weights) @ centered_points.T + noise_cov

    return mean, covariance


def safe_cholesky(matrix: np.ndarray) -> np.ndarray:
    """Cholesky decomposition with a small correction for numerical stability."""

    matrix = 0.5 * (matrix + matrix.T)
    jitter = 1e-12

    for _ in range(10):
        try:
            return np.linalg.cholesky(matrix + jitter * np.eye(matrix.shape[0]))
        except np.linalg.LinAlgError:
            jitter *= 10

    raise np.linalg.LinAlgError("Cholesky decomposition failed.")


def state_step(x, A_k, input_vector, current, dt):
    """One forward Euler state update."""
    return x + dt * (A_k @ x + input_vector * current)


def measurement_function(x):
    """UKF measurement model: tank concentration ratios."""
    return np.array([
        x[4] / x[5],
        x[7] / x[6],
    ], dtype=float)


def run_ukf(t, flow_rate, effective_current, reference_states, A1, A2, input_vector, diffusion_factor):
    """Estimate VRFB concentration states using an Unscented Kalman Filter."""

    start_time = time.time()

    state_dim = 8
    alpha = 1e-3
    beta = 2.0
    kappa = 0.0

    process_noise = 1e-9 * np.eye(state_dim)
    measurement_noise = 1e-2 * np.eye(2)

    lambda_ = alpha**2 * (state_dim + kappa) - state_dim
    gamma = np.sqrt(state_dim + lambda_)

    mean_weights = np.full(2 * state_dim + 1, 1 / (2 * (state_dim + lambda_)))
    covariance_weights = mean_weights.copy()

    mean_weights[0] = lambda_ / (state_dim + lambda_)
    covariance_weights[0] = mean_weights[0] + (1 - alpha**2 + beta)

    x_hat = np.array([1.5, 0.1, 0.6, 1.0, 1.1, 0.5, 0.9, 0.7], dtype=float)
    covariance = 1e-2 * np.eye(state_dim)

    estimated_states = np.zeros((state_dim, len(t)))
    estimated_states[:, 0] = x_hat

    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        A_k = flow_rate[k] * A1 + diffusion_factor * A2

        # 1) Sigma points
        square_root_cov = safe_cholesky(covariance)
        sigma_points = np.column_stack([
            x_hat,
            x_hat[:, None] + gamma * square_root_cov,
            x_hat[:, None] - gamma * square_root_cov,
        ])

        # 2) Prediction
        predicted_sigma_points = np.zeros_like(sigma_points)
        for i in range(2 * state_dim + 1):
            predicted_sigma_points[:, i] = state_step(
                sigma_points[:, i],
                A_k,
                input_vector,
                effective_current[k],
                dt,
            )

        x_pred, covariance_pred = unscented_transform(
            predicted_sigma_points,
            mean_weights,
            covariance_weights,
            process_noise,
        )

        # 3) Measurement update
        measurement_sigma_points = np.zeros((2, 2 * state_dim + 1))
        for i in range(2 * state_dim + 1):
            measurement_sigma_points[:, i] = measurement_function(predicted_sigma_points[:, i])

        z_pred, covariance_zz = unscented_transform(
            measurement_sigma_points,
            mean_weights,
            covariance_weights,
            measurement_noise,
        )

        state_deviation = predicted_sigma_points - x_pred[:, None]
        measurement_deviation = measurement_sigma_points - z_pred[:, None]
        covariance_xz = (state_deviation * covariance_weights) @ measurement_deviation.T

        kalman_gain = np.linalg.solve(covariance_zz.T, covariance_xz.T).T

        measured_output = np.array([
            reference_states[4, k] / reference_states[5, k],
            reference_states[7, k] / reference_states[6, k],
        ], dtype=float)

        x_hat = x_pred + kalman_gain @ (measured_output - z_pred)
        covariance = covariance_pred - kalman_gain @ covariance_zz @ kalman_gain.T
        covariance = 0.5 * (covariance + covariance.T)

        estimated_states[:, k + 1] = x_hat

    print(f"UKF runtime: {time.time() - start_time:.3f} seconds")

    return estimated_states


def run_simulation(t, flow_rate, current):
    """Run model simulation and UKF estimation."""

    effective_current = apply_coulomb_efficiency(current)
    A1, A2, input_vector, diffusion_factor = build_system_matrices()

    model_states = simulate_forward_euler(
        t,
        flow_rate,
        effective_current,
        A1,
        A2,
        input_vector,
        diffusion_factor,
    )

    ukf_states = run_ukf(
        t,
        flow_rate,
        effective_current,
        model_states,
        A1,
        A2,
        input_vector,
        diffusion_factor,
    )

    return model_states, ukf_states, effective_current


def plot_concentration_comparison(t, model_states, ukf_states, dataset_name):
    """Plot all model and UKF concentration dynamics in one figure."""

    plt.figure(figsize=(12, 6))
    plt.plot(t, model_states.T, linewidth=1.2)
    plt.plot(t, ukf_states.T, "--", linewidth=1.2)

    plt.xlabel("Time [s]")
    plt.ylabel("Concentration [mol/L]")
    plt.title(f"{dataset_name}: concentration dynamics of model and UKF")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    data, t, current, ocv, ocp_neg, ocp_pos, flow_rate, temperature = load_dataset(
        SELECTED_DATASET,
        BASE_DIR,
    )

    print(f"Dataset: {SELECTED_DATASET}")
    print(f"Samples: {len(t)}")
    print(f"Cell temperature: {temperature} K")

    model_states, ukf_states, effective_current = run_simulation(t, flow_rate, current)

    plot_concentration_comparison(t, model_states, ukf_states, SELECTED_DATASET)


if __name__ == "__main__":
    main()
