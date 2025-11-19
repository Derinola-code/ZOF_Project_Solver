# ZOF_CLI.py
import math
from sympy import sympify, Symbol, lambdify, diff
import sys

x = Symbol('x')

def parse_function_from_string(func_str):
    try:
        expr = sympify(func_str)
        f = lambdify(x, expr, 'math')
        f_expr = expr
        return f, f_expr
    except Exception as e:
        raise ValueError(f"Could not parse function: {e}")

def bisection(f, a, b, tol, max_iter):
    if f(a) * f(b) >= 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")
    iters = []
    for i in range(1, max_iter+1):
        c = (a + b) / 2.0
        fc = f(c)
        err = abs(b - a) / 2.0
        iters.append({'iter': i, 'a': a, 'b': b, 'c': c, 'f(c)': fc, 'error': err})
        if abs(fc) < tol or err < tol:
            return iters, c
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    return iters, c

def regula_falsi(f, a, b, tol, max_iter):
    if f(a) * f(b) >= 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")
    iters = []
    c = a
    for i in range(1, max_iter+1):
        fa, fb = f(a), f(b)
        c_prev = c
        c = (a*fb - b*fa) / (fb - fa)
        fc = f(c)
        err = abs(c - c_prev) if i>1 else None
        iters.append({'iter': i, 'a': a, 'b': b, 'c': c, 'f(c)': fc, 'error': err})
        if abs(fc) < tol or (err is not None and err < tol):
            return iters, c
        if fa * fc < 0:
            b = c
        else:
            a = c
    return iters, c

def secant(f, x0, x1, tol, max_iter):
    iters = []
    for i in range(1, max_iter+1):
        f0, f1 = f(x0), f(x1)
        if (f1 - f0) == 0:
            raise ZeroDivisionError("Zero denominator in secant update.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        err = abs(x2 - x1)
        iters.append({'iter': i, 'x0': x0, 'x1': x1, 'x2': x2, 'f(x2)': f(x2), 'error': err})
        if abs(f(x2)) < tol or err < tol:
            return iters, x2
        x0, x1 = x1, x2
    return iters, x2

def newton_raphson(f_expr, f, x0, tol, max_iter):
    df_expr = diff(f_expr, x)
    df = lambdify(x, df_expr, 'math')
    iters = []
    xi = x0
    for i in range(1, max_iter+1):
        fxi = f(xi)
        dfxi = df(xi)
        if dfxi == 0:
            raise ZeroDivisionError("Derivative is zero. Newton-Raphson fails.")
        x_next = xi - fxi / dfxi
        err = abs(x_next - xi)
        iters.append({'iter': i, 'xi': xi, 'f(xi)': fxi, "f'(xi)": dfxi, 'x_next': x_next, 'error': err})
        if abs(fxi) < tol or err < tol:
            return iters, x_next
        xi = x_next
    return iters, xi

def fixed_point_iteration(g_str, x0, tol, max_iter):
    # g_str is a string g(x) such that x = g(x)
    g_expr = sympify(g_str)
    g = lambdify(x, g_expr, 'math')
    iters = []
    xi = x0
    for i in range(1, max_iter+1):
        x_next = g(xi)
        err = abs(x_next - xi)
        iters.append({'iter': i, 'xi': xi, 'g(xi)': x_next, 'error': err})
        if err < tol:
            return iters, x_next
        xi = x_next
    return iters, xi

def modified_secant(f, x0, delta, tol, max_iter):
    iters = []
    xi = x0
    for i in range(1, max_iter+1):
        fxi = f(xi)
        denom = f(xi + delta*xi) - fxi
        if denom == 0:
            raise ZeroDivisionError("Denominator zero in modified secant.")
        x_next = xi - (delta*xi*fxi) / denom
        err = abs(x_next - xi)
        iters.append({'iter': i, 'xi': xi, 'f(xi)': fxi, 'x_next': x_next, 'error': err})
        if abs(fxi) < tol or err < tol:
            return iters, x_next
        xi = x_next
    return iters, xi

def print_iters(iters):
    for row in iters:
        print(", ".join([f"{k}={v}" for k,v in row.items()]))

def interactive_menu():
    print("=== ZOF_CLI: Zero of Functions Solver ===")
    print("Input the function f(x) (example: x**3 - 2*x - 5)")
    func_str = input("f(x) = ").strip()
    try:
        f, f_expr = parse_function_from_string(func_str)
    except ValueError as e:
        print(e)
        sys.exit(1)

    print("\nChoose method:")
    print("1. Bisection")
    print("2. Regula Falsi (False Position)")
    print("3. Secant")
    print("4. Newton-Raphson")
    print("5. Fixed Point Iteration (requires g(x))")
    print("6. Modified Secant")

    choice = input("Method (1-6): ").strip()
    tol = float(input("Tolerance (e.g. 1e-6): ").strip() or 1e-6)
    max_iter = int(input("Max iterations (e.g. 50): ").strip() or 50)

    try:
        if choice == '1':
            a = float(input("a (left bracket): "))
            b = float(input("b (right bracket): "))
            iters, root = bisection(f, a, b, tol, max_iter)
        elif choice == '2':
            a = float(input("a (left bracket): "))
            b = float(input("b (right bracket): "))
            iters, root = regula_falsi(f, a, b, tol, max_iter)
        elif choice == '3':
            x0 = float(input("x0: "))
            x1 = float(input("x1: "))
            iters, root = secant(f, x0, x1, tol, max_iter)
        elif choice == '4':
            x0 = float(input("Initial guess x0: "))
            iters, root = newton_raphson(f_expr, f, x0, tol, max_iter)
        elif choice == '5':
            print("For Fixed Point, supply g(x) such that x = g(x). Example for f(x)=x^3-2x-5 -> g(x)=(2x+5)**(1/3) or use a rearrangement")
            g_str = input("g(x) = ").strip()
            x0 = float(input("Initial guess x0: "))
            iters, root = fixed_point_iteration(g_str, x0, tol, max_iter)
        elif choice == '6':
            x0 = float(input("Initial guess x0: "))
            delta = float(input("Delta (small fraction, e.g. 1e-3): ") or 1e-3)
            iters, root = modified_secant(f, x0, delta, tol, max_iter)
        else:
            print("Invalid choice.")
            return
    except Exception as e:
        print(f"Error during method: {e}")
        return

    print("\n--- Iterations ---")
    print_iters(iters)
    last_error = iters[-1].get('error', None) if iters else None
    print("\nFinal estimated root:", root)
    print("Final error estimate:", last_error)
    print("Iterations executed:", len(iters))

if __name__ == "__main__":
    interactive_menu()
