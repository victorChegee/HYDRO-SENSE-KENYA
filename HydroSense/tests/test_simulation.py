import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.simulation import (euler_simulation, rk4_simulation,
                              monte_carlo_rainfall, monte_carlo_analysis)

N = 31
RAIN = np.array([1.6,9.0,0,5.8,0,0,14.6,80,20.8,8.2,7.4,13.0,0,0,0,0,0,0,
                  11.4,0.4,0,1.0,31.6,0,0,0,0,0.2,0.6,0,0])
ET   = np.full(N, 2.8)
IRR  = np.zeros(N)
FC, DC, S0 = 41.0, 0.18, 33.0

def test_euler_length():   assert len(euler_simulation(S0,RAIN,ET,IRR,FC,DC)) == N+1
def test_rk4_length():     assert len(rk4_simulation(S0,RAIN,ET,IRR,FC,DC)) == N+1
def test_euler_ic():       assert euler_simulation(S0,RAIN,ET,IRR,FC,DC)[0] == S0
def test_rk4_ic():         assert rk4_simulation(S0,RAIN,ET,IRR,FC,DC)[0] == S0

def test_moisture_bounds():
    for fn in [euler_simulation, rk4_simulation]:
        S = fn(S0, RAIN, ET, IRR, FC, DC)
        assert np.all(S >= 0) and np.all(S <= FC)

def test_mc_shape():
    sc = monte_carlo_rainfall(RAIN, n_scenarios=200, seed=0)
    assert sc.shape == (200, N)

def test_mc_nonneg():
    assert np.all(monte_carlo_rainfall(RAIN, n_scenarios=500, seed=1) >= 0)

def test_mc_analysis_keys():
    sc = monte_carlo_rainfall(RAIN, n_scenarios=100, seed=42)
    r  = monte_carlo_analysis(S0, sc, ET, IRR, FC, DC, 22.0)
    for k in ["p_shortage","p_over_irrigation","worst_case_deficit","mean_final_moisture"]:
        assert k in r
