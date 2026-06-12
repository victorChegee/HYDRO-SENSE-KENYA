import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.numerical_methods import (trapezoidal, simpsons,
    forward_difference, backward_difference, central_difference, finite_diff_array)

def test_trapezoidal_linear():
    x = np.linspace(0, 1, 100); y = x
    assert abs(trapezoidal(y, h=x[1]-x[0]) - 0.5) < 1e-4

def test_trapezoidal_sin():
    x = np.linspace(0, np.pi, 1000); y = np.sin(x)
    assert abs(trapezoidal(y, h=x[1]-x[0]) - 2.0) < 1e-4

def test_simpsons_quadratic():
    x = np.linspace(0, 1, 101); y = x**2
    assert abs(simpsons(y, h=x[1]-x[0]) - 1/3) < 1e-6

def test_simpsons_more_accurate():
    x = np.linspace(0, np.pi, 101); y = np.sin(x); h = x[1]-x[0]
    assert abs(simpsons(y, h) - 2.0) < abs(trapezoidal(y, h) - 2.0)

def test_forward_diff():
    assert abs(forward_difference(lambda x: 3*x+1, 5.0) - 3.0) < 1e-4

def test_central_diff_most_accurate():
    f = lambda x: np.sin(x); true_d = np.cos(1.0); h = 1e-4
    assert abs(central_difference(f, 1.0, h) - true_d) < abs(forward_difference(f, 1.0, h) - true_d)

def test_finite_diff_lengths():
    values = np.random.rand(31)
    r = finite_diff_array(values, h=1.0)
    for key in ["forward","backward","central"]:
        assert len(r[key]) == len(values)
