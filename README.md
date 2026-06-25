<h1 align="center">VRFB UKF State Estimation in Python</h1>

<p align="center">
  MATLAB-to-Python implementation of a Vanadium Redox Flow Battery concentration model with Unscented Kalman Filter based state estimation.
</p>

<p align="center">
  <b>Battery Modeling</b> • <b>State Estimation</b> • <b>UKF</b> • <b>MATLAB to Python</b>
</p>

---

## Overview

This repository contains a Python implementation of a Vanadium Redox Flow Battery (VRFB) concentration model and Unscented Kalman Filter (UKF)-based state estimation.

The original model was developed in MATLAB as part of my master’s thesis. This project converts the MATLAB simulation code into Python while keeping the original thesis-style model notation, such as `v_c`, `v_t`, `A1`, `A2`, `B_const`, and `X_ukf`.

---

## Project Objectives

The model simulates the concentration dynamics of an 8-state VRFB system using Forward Euler integration. An Unscented Kalman Filter is then used to estimate the internal concentration states based on nonlinear measurement ratios.

The main objectives of this project are:

* Convert MATLAB-based VRFB simulation code into Python
* Simulate 8-state concentration dynamics of the VRFB system
* Apply Coulomb-efficiency correction to the current profile
* Implement UKF-based nonlinear state estimation
* Compare modeled concentrations with UKF-estimated concentrations
* Plot relative error for all 8 estimated states

---

## Model Description

The system consists of 8 concentration states representing vanadium species in the cell and tank sections. The model includes:

* Electrolyte flow exchange between cell and tank
* Diffusion and crossover effects through the membrane
* Current-dependent concentration changes
* Coulomb-efficiency correction during charge and discharge
* Nonlinear UKF measurement function using concentration ratios

The discrete model is simulated using:

```python
x = x + dt * (A_k @ x + B_const * I_eff[k])
```

where:

* `X` represents the modeled concentration states
* `X_ukf` represents the UKF-estimated concentration states
* `A1` is the flow-exchange matrix
* `A2` is the crossover/diffusion matrix
* `B_const` is the current input vector
* `I_eff` is the Coulomb-efficiency-corrected current

---

## Dataset

The script supports two datasets:

* `FR60`
* `FR75`

The dataset can be selected in the Python script:

```python
DATASET = "FR75"
```

or:

```python
DATASET = "FR60"
```

The CSV data files should be placed in the same folder as the Python script.

---

## Requirements

Install the required Python libraries using:

```bash
pip install numpy pandas matplotlib
```

Required libraries:

* NumPy
* Pandas
* Matplotlib

---

## How to Run

Run the script from the terminal:

```bash
python VRFB_UKF_estimation.py
```

---

## Results

### 1. Concentration Dynamics

The first plot compares the full-cycle concentration dynamics of the discrete VRFB model and the UKF estimation.

* Solid lines represent modeled concentrations `X`
* Dashed lines represent UKF-estimated concentrations `X_ukf`

Add your uploaded plot here:

```markdown
![Concentration Dynamics](images/concentration_dynamics.png)
```

### 2. Relative Error

The second plot shows the relative error between the modeled concentration states and the UKF-estimated states for all 8 states.

The relative error is calculated as:

```python
relative_error = abs((X - X_ukf) / X) * 100
```

Add your uploaded plot here:

```markdown
![Relative Error](images/relative_error.png)
```

---

## Data Availability

The experimental CSV data files are not included in this repository due to file size and data-sharing restrictions. The data can be made available upon reasonable request.

---

## Notes

The purpose of this repository is to demonstrate the conversion of a MATLAB-based VRFB model into Python and to show the implementation of UKF-based state estimation for battery concentration dynamics.

This project is part of my work on battery modeling, nonlinear state estimation, and model-based simulation for Vanadium Redox Flow Battery systems.
