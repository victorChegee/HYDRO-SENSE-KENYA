import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest, math
from src.numerical_methods import bisection, newton_raphson, secant, irrigation_root_function

def test_bisection_simple():
    f = lambda x: x**2 - 4
    r = bisection(f, 0, 3, tol=1e-5)
    assert r["converged"] and abs(r["root"] - 2.0) < 1e-4

def test_bisection_negative_root():
    f = lambda x: x**2 - 9
    r = bisection(f, -5, 0, tol=1e-5)
    assert r["converged"] and abs(r["root"] - (-3.0)) < 1e-4

def test_bisection_invalid_bracket():
    f = lambda x: x**2 + 1
    with pytest.raises(ValueError):
        bisection(f, 0, 3)

def test_bisection_irrigation():
    f = irrigation_root_function(28, 33, 4, 0, 41, 0.18)
    r = bisection(f, 0, 20, tol=1e-5)
    assert r["converged"] and r["root"] >= 0

def test_newton_raphson_sqrt2():
    f = lambda x: x**2 - 2; df = lambda x: 2*x
    r = newton_raphson(f, df, x0=1.5, tol=1e-7)
    assert r["converged"] and abs(r["root"] - math.sqrt(2)) < 1e-6

def test_newton_raphson_converges_fast():
    f = lambda x: x**2 - 4; df = lambda x: 2*x
    nr = newton_raphson(f, df, x0=10.0, tol=1e-9)
    bi = bisection(f, 0.001, 100.0, tol=1e-9)
    assert nr["converged"] and bi["converged"]
    assert nr["iterations"] < bi["iterations"]

def test_newton_raphson_cubic():
    f = lambda x: x**3 - x - 2; df = lambda x: 3*x**2 - 1
    r = newton_raphson(f, df, x0=2.0, tol=1e-6)
    assert r["converged"] and abs(r["root"] - 1.5214) < 1e-3

def test_secant_simple():
    f = lambda x: x**2 - 4
    r = secant(f, 1.0, 3.0, tol=1e-6)
    assert r["converged"] and abs(r["root"] - 2.0) < 1e-5

def test_secant_sin_root():
    f = lambda x: math.sin(x)
    r = secant(f, 2.5, 3.5, tol=1e-7)
    assert r["converged"] and abs(r["root"] - math.pi) < 1e-5

def test_all_methods_agree():
    f = lambda x: x**2 - 9; df = lambda x: 2*x
    bi = bisection(f, 0, 5, tol=1e-6)
    nr = newton_raphson(f, df, x0=4.0, tol=1e-6)
    se = secant(f, 2.0, 5.0, tol=1e-6)
    for r in [bi["root"], nr["root"], se["root"]]:
        assert abs(r - 3.0) < 1e-4
