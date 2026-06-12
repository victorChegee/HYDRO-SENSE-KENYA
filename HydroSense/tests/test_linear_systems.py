import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pytest
from src.numerical_methods import gaussian_elimination, three_zone_water_allocation

def test_gaussian_2x2():
    A = np.array([[2.,1.],[5.,7.]]); b = np.array([11.,13.])
    assert np.allclose(A @ gaussian_elimination(A,b), b, atol=1e-6)

def test_gaussian_3x3():
    A = np.array([[1.,2.,3.],[0.,1.,4.],[5.,6.,0.]]); b = np.array([14.,10.,2.])
    assert np.allclose(A @ gaussian_elimination(A,b), b, atol=1e-6)

def test_gaussian_identity():
    A = np.eye(4); b = np.array([1.,2.,3.,4.])
    assert np.allclose(gaussian_elimination(A,b), b, atol=1e-10)

def test_gaussian_singular():
    A = np.array([[1.,2.],[2.,4.]]); b = np.array([3.,6.])
    with pytest.raises(ValueError):
        gaussian_elimination(A, b)

def test_allocation_sums_to_supply():
    x = three_zone_water_allocation(np.array([4.,4.,4.]), np.array([120.,90.,180.]), 1000.0)
    assert abs(x.sum() - 1000.0) < 1e-4

def test_allocation_positive():
    x = three_zone_water_allocation(np.array([3.5,4.2,3.8]), np.array([120.,90.,180.]), 900.0)
    assert all(xi >= 0 for xi in x)
