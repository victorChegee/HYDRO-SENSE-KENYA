"""HydroSense-Kenya | src/simulation.py — Euler, RK4, Monte Carlo."""
import numpy as np

def dS_dt(S, R, I, ET, field_capacity, drainage_coeff):
    D = drainage_coeff * max(0.0, S - field_capacity)
    return R + I - ET - D

def euler_simulation(S0, rainfall, ET, irrigation, field_capacity, drainage_coeff, dt=1.0):
    N = len(rainfall); S = np.zeros(N+1); S[0] = S0
    for t in range(N):
        dS = dS_dt(S[t], rainfall[t], irrigation[t], ET[t], field_capacity, drainage_coeff)
        S[t+1] = max(0.0, min(S[t] + dt*dS, field_capacity))
    return S

def rk4_simulation(S0, rainfall, ET, irrigation, field_capacity, drainage_coeff, dt=1.0):
    N = len(rainfall); S = np.zeros(N+1); S[0] = S0
    def f(s, t):
        return dS_dt(s, rainfall[t], irrigation[t], ET[t], field_capacity, drainage_coeff)
    for t in range(N):
        k1 = f(S[t], t)
        k2 = f(S[t] + 0.5*dt*k1, t)
        k3 = f(S[t] + 0.5*dt*k2, t)
        k4 = f(S[t] + dt*k3, t)
        S[t+1] = max(0.0, min(S[t] + (dt/6.0)*(k1+2*k2+2*k3+k4), field_capacity))
    return S

def monte_carlo_rainfall(observed_rainfall, n_scenarios=1000, noise_std_pct=0.25, seed=42):
    rng = np.random.default_rng(seed)
    N = len(observed_rainfall)
    noise = rng.normal(0, noise_std_pct * np.maximum(observed_rainfall, 1.0), (n_scenarios, N))
    return np.maximum(observed_rainfall[np.newaxis, :] + noise, 0.0)

def monte_carlo_analysis(S0, rainfall_scenarios, ET, irrigation, field_capacity,
                          drainage_coeff, min_moisture):
    n_scenarios, N = rainfall_scenarios.shape
    all_S = np.zeros((n_scenarios, N+1))
    for i in range(n_scenarios):
        all_S[i] = euler_simulation(S0, rainfall_scenarios[i], ET,
                                    irrigation, field_capacity, drainage_coeff)
    p_shortage  = np.any(all_S[:, 1:] < min_moisture, axis=1).mean()
    p_over_irr  = np.any(all_S[:, 1:] > field_capacity, axis=1).mean()
    min_daily   = np.min(all_S[:, 1:], axis=1)
    worst_case  = max(0.0, min_moisture - np.percentile(min_daily, 5))
    return {"all_S": all_S, "p_shortage": p_shortage, "p_over_irrigation": p_over_irr,
            "expected_irrigation_demand": float(irrigation.sum()),
            "worst_case_deficit": worst_case,
            "mean_final_moisture": float(np.mean(all_S[:, -1])),
            "std_final_moisture":  float(np.std(all_S[:, -1]))}
