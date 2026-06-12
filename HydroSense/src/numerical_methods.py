"""HydroSense-Kenya | src/numerical_methods.py — All numerical methods from scratch."""
import numpy as np
from typing import Callable

def evapotranspiration(T, W, Solar, H):
    """ET = max(0, 0.12*T + 0.35*W + 2.4*Solar - 0.025*H)"""
    return max(0.0, 0.12*T + 0.35*W + 2.4*Solar - 0.025*H)

def evapotranspiration_vec(T, W, Solar, H):
    """Vectorised ET using NumPy arrays."""
    return np.maximum(0.0, 0.12*T + 0.35*W + 2.4*Solar - 0.025*H)

def water_balance_step(S_t, R_t, I_t, ET_t, D_t):
    """S_(t+1) = S_t + R_t + I_t - ET_t - D_t"""
    return S_t + R_t + I_t - ET_t - D_t

def drainage(S_t, field_capacity, drainage_coeff):
    """D = drainage_coeff * max(0, S_t - field_capacity)"""
    return drainage_coeff * max(0.0, S_t - field_capacity)

# ── Root finding ──────────────────────────────────────────────────────────────
def bisection(f, a, b, tol=1e-6, max_iter=100):
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")
    history = []
    for i in range(1, max_iter+1):
        c = (a + b) / 2.0
        fc = f(c)
        history.append(abs(fc))
        if abs(fc) < tol or (b-a)/2.0 < tol:
            return {"root": c, "iterations": i, "final_error": abs(fc),
                    "converged": True, "history": history}
        if f(a)*fc < 0: b = c
        else: a = c
    return {"root": c, "iterations": max_iter, "final_error": abs(fc),
            "converged": False, "history": history}

def newton_raphson(f, df_func, x0, tol=1e-6, max_iter=100):
    x = x0
    history = []
    for i in range(1, max_iter+1):
        fx = f(x); dfx = df_func(x)
        history.append(abs(fx))
        if abs(dfx) < 1e-12:
            return {"root": x, "iterations": i, "final_error": abs(fx),
                    "converged": False, "history": history, "note": "Derivative near zero"}
        x_new = x - fx/dfx
        if abs(x_new - x) < tol:
            return {"root": x_new, "iterations": i, "final_error": abs(f(x_new)),
                    "converged": True, "history": history}
        x = x_new
    return {"root": x, "iterations": max_iter, "final_error": abs(f(x)),
            "converged": False, "history": history}

def secant(f, x0, x1, tol=1e-6, max_iter=100):
    history = []
    for i in range(1, max_iter+1):
        fx0, fx1 = f(x0), f(x1)
        history.append(abs(fx1))
        if abs(fx1-fx0) < 1e-12:
            return {"root": x1, "iterations": i, "final_error": abs(fx1),
                    "converged": False, "history": history}
        x2 = x1 - fx1*(x1-x0)/(fx1-fx0)
        if abs(x2-x1) < tol:
            return {"root": x2, "iterations": i, "final_error": abs(f(x2)),
                    "converged": True, "history": history}
        x0, x1 = x1, x2
    return {"root": x1, "iterations": max_iter, "final_error": abs(f(x1)),
            "converged": False, "history": history}

def irrigation_root_function(S_current, target_S, ET, R, field_capacity, drainage_coeff):
    """Returns f(I)=0 whose root is the irrigation needed to hit target_S."""
    def f(I):
        S_next = S_current + R + I - ET
        D = drainage_coeff * max(0.0, S_next - field_capacity)
        return S_next - D - target_S
    return f

# ── Finite differences ────────────────────────────────────────────────────────
def forward_difference(f, x, h=1e-4):
    return (f(x+h) - f(x)) / h

def backward_difference(f, x, h=1e-4):
    return (f(x) - f(x-h)) / h

def central_difference(f, x, h=1e-4):
    return (f(x+h) - f(x-h)) / (2*h)

def finite_diff_array(values, h=1.0):
    """Forward, backward, central differences on an array. Pads with NaN."""
    n = len(values)
    fwd = np.full(n, np.nan); bwd = np.full(n, np.nan); cen = np.full(n, np.nan)
    fwd[:-1] = np.diff(values) / h
    bwd[1:]  = np.diff(values) / h
    cen[1:-1]= (values[2:] - values[:-2]) / (2*h)
    return {"forward": fwd, "backward": bwd, "central": cen}

# ── Numerical integration ─────────────────────────────────────────────────────
def trapezoidal(y, h=1.0):
    """Composite trapezoidal rule."""
    return h * (y[0]/2 + np.sum(y[1:-1]) + y[-1]/2)

def simpsons(y, h=1.0):
    """Composite Simpson's 1/3 rule. Falls back for odd-interval arrays."""
    n = len(y) - 1
    if n % 2 != 0:
        return simpsons(y[:-1], h) + h*(y[-2]+y[-1])/2
    return h/3 * (y[0] + 4*np.sum(y[1:-1:2]) + 2*np.sum(y[2:-2:2]) + y[-1])

# ── Gaussian elimination ──────────────────────────────────────────────────────
def gaussian_elimination(A, b):
    """Solve Ax=b using Gaussian elimination with partial pivoting."""
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1,1).astype(float)])
    for col in range(n):
        max_row = np.argmax(np.abs(Ab[col:, col])) + col
        Ab[[col, max_row]] = Ab[[max_row, col]]
        pivot = Ab[col, col]
        if abs(pivot) < 1e-12:
            raise ValueError(f"Singular or near-singular matrix at column {col}.")
        Ab[col] /= pivot
        for row in range(n):
            if row != col:
                Ab[row] -= Ab[row, col] * Ab[col]
    return Ab[:, -1]

def three_zone_water_allocation(demand, areas, total_supply):
    """Solve 3-zone water allocation as Ax=b (equal application rate per m2)."""
    aA, aB, aC = areas
    A = np.array([[1.0, 1.0, 1.0],
                  [1.0/aA, -1.0/aB, 0.0],
                  [0.0, 1.0/aB, -1.0/aC]])
    b = np.array([total_supply, 0.0, 0.0])
    return gaussian_elimination(A, b)
