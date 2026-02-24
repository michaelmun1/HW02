# -*- coding: utf-8 -*-
"""
Created on Thu Feb 12 11:54:35 2026

@author: micha
"""

import numpy as np
import math

# Defining the function and derivative


def f(x):
    return x**3 - 7*x**2 + 14*x - 5

def df(x):
    return 3*x**2 - 14*x + 14


# Bisection Method

def bisection(a, b, eps):
    if f(a) * f(b) > 0:
        raise ValueError("Initial bounds do not bracket a root.")

    steps = 0
    print("\nBisection iterations:")
    print("step |      a        b        m        rel_error")

    while True:
        m = (a + b) / 2
        steps += 1

        # relative error estimate
        if abs(m) > 1e-14:
            rel_error = abs((b - a) / (2 * m))
        else:
            rel_error = abs((b - a) / 2)

        print(f"{steps:4d} | {a:9.6f} {b:9.6f} {m:9.6f} {rel_error:12.6e}")

        if rel_error < eps:
            return m, steps

        if f(a) * f(m) < 0:
            b = m
        else:
            a = m


# Newton-Raphson Method

def newton(x0, eps, max_iter=100):
    x = x0
    steps = 0

    print("\nNewton-Raphson iterations:")
    print("step |      x        rel_error")

    while steps < max_iter:
        x_new = x - f(x) / df(x)
        steps += 1

        # relative error
        if abs(x_new) > 1e-14:
            rel_error = abs((x_new - x) / x_new)
        else:
            rel_error = abs(x_new - x)

        print(f"{steps:4d} | {x_new:9.6f} {rel_error:12.6e}")

        if rel_error < eps:
            return x_new, steps

        x = x_new

    raise RuntimeError("Newton method did not converge.")


#  Q2a error tolerance (given in problem)

epsilon = 1e-6

# my initial guesses
root_bis, steps_bis = bisection(0.0, 1.0, epsilon)

print(f"\nBisection root: {root_bis:.8f}")
print(f"Bisection steps: {steps_bis}")

root_new, steps_new = newton(0.0, epsilon)
print(f"\nNewton root: {root_new:.8f}")
print(f"Newton steps: {steps_new}")




# part b

print("\n\nQ2(b) - Different initial guesses")

# Bisection with different brackets
print("\nBisection tests:")
root, steps = bisection(-1.0, 1.0, epsilon)
print("Steps:", steps)

root, steps = bisection(0.0, 2.0, epsilon)
print("Steps:", steps)

root, steps = bisection(0.0, 1.0, epsilon)
print("Steps:", steps)


# Newton with different starting guesses
print("\nNewton tests:")
root, steps = newton(1.0, epsilon)
print("Steps:", steps)

root, steps = newton(2.0, epsilon)
print("Steps:", steps)

root, steps = newton(-1.0, epsilon)
print("Steps:", steps)



# part c


print("\n\nQ2(c) - Newton bad starting values")

xcrit = (14.0 - math.sqrt(28.0)) / 6.0

try:
    root, steps = newton(xcrit, epsilon)
    print(f"Newton root: {root:.8f}")
    print(f"Newton steps: {steps}")
except ZeroDivisionError:
    print("Newton failed: derivative was zero at the starting value (division by zero).")
except RuntimeError as e:
    print("Newton failed:", e)
    
    
# Q3 - Choosing my own equation

# I'm gonna use Keplers equation since it's very relevant in Astrophysics
# and can be solved using the Newton method I think


# Keplers Equation: E - e*sin(E) - M = 0


print("\n\nQ3 - Kepler's equation:  E - e*sin(E) - M = 0")


# define Kepler's equation
def kepler(E, e, M):
    return E - e*np.sin(E) - M


# define Keplers equation derivative
def dkepler(E, e):
    return 1 - e*np.cos(E)

# method for solving using Newton-Raphson method
def newton_kepler(M, e, eps, max_iter=100):
    E = M  # simple initial guess
    steps = 0

    while steps < max_iter:
        d = dkepler(E, e)
        if d == 0:
            return E, steps, False  # fail

        E_new = E - kepler(E, e, M) / d
        steps += 1

        if abs(E_new) > 1e-14:
            rel_error = abs((E_new - E) / E_new)
        else:
            rel_error = abs(E_new - E)

        if rel_error < eps:
            return E_new, steps, True  # success

        E = E_new

    return E, steps, False  # fail


# tolerance choice for q3
epsilon_q3 = 1e-6


# Vary parameters
e_values = [0.0, 0.3, 0.6, 0.9]
M_values = [0.5, 1.0, 2.0]  # radians

for e in e_values:
    for M in M_values:
        E_sol, steps, ok = newton_kepler(M, e, epsilon_q3)
        residual = kepler(E_sol, e, M)
        print(f"e={e:.1f}, M={M:.1f} -> E={E_sol:.8f}, steps={steps}, ok={ok}, residual={residual:.2e}")







