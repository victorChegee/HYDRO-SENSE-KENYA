"""HydroSense-Kenya | src/optimization.py — Greedy irrigation scheduler."""
import numpy as np

def greedy_irrigation_schedule(S0, rainfall, ET, min_moisture, target_moisture,
                                field_capacity, drainage_coeff, dt=1.0):
    N = len(rainfall); S = np.zeros(N+1); I = np.zeros(N); S[0] = S0
    for t in range(N):
        D_no = drainage_coeff * max(0.0, S[t] - field_capacity)
        S_proj = S[t] + rainfall[t] - ET[t] - D_no
        if S_proj < min_moisture:
            I[t] = max(0.0, target_moisture - S_proj)
        S_next = S[t] + rainfall[t] + I[t] - ET[t]
        D = drainage_coeff * max(0.0, S_next - field_capacity)
        S[t+1] = max(0.0, min(S_next - D, field_capacity))
    return S, I

def multi_zone_schedule(zones, rainfall, ET_by_zone, n_days=31):
    results = {}
    for zone_id, p in zones.items():
        S_sim, I_sched = greedy_irrigation_schedule(
            S0=p["S0"], rainfall=rainfall[:n_days], ET=ET_by_zone[zone_id][:n_days],
            min_moisture=p["min_moisture"], target_moisture=p["target_moisture"],
            field_capacity=p["field_capacity"], drainage_coeff=p["drainage_coeff"])
        stress_days = int(np.sum(S_sim[1:] < p["min_moisture"]))
        total_mm    = float(np.sum(I_sched))
        results[zone_id] = {
            "S_sim": S_sim, "I_sched": I_sched,
            "total_irrigation_mm": total_mm,
            "total_irrigation_liters": total_mm * p["area_m2"],
            "stress_days": stress_days,
            "crop_type": p.get("crop_type", ""), "area_m2": p["area_m2"]}
    return results

def tradeoff_summary(results):
    print("\n" + "-"*65)
    print(f"{'Zone':<10} {'Crop':<10} {'Total Irr (mm)':<16} {'Total Irr (L)':<16} {'Stress Days'}")
    print("-"*65)
    for zone_id, r in results.items():
        print(f"{zone_id:<10} {r['crop_type']:<10} {r['total_irrigation_mm']:<16.2f}"
              f"{r['total_irrigation_liters']:<16.1f} {r['stress_days']}")
    print("-"*65)
    total_L = sum(r["total_irrigation_liters"] for r in results.values())
    print(f"{'TOTAL':<37} {total_L:<16.1f}")
