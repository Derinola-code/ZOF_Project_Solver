# app.py
from flask import Flask, render_template, request, redirect, url_for
from sympy import sympify, Symbol, lambdify, diff
import math

app = Flask(__name__)
x = Symbol('x')

def parse_function(func_str):
    expr = sympify(func_str)
    f = lambdify(x, expr, 'math')
    return expr, f

# Reuse the methods (kept concise here, same logic as CLI)
def bisection(f, a, b, tol, max_iter):
    if f(a) * f(b) >= 0:
        return [], None, "f(a) and f(b) must have opposite signs."
    iters = []
    for i in range(1, max_iter+1):
        c = (a + b) / 2.0
        fc = f(c)
        err = abs(b - a) / 2.0
        iters.append({'iter': i, 'a': a, 'b': b, 'c': c, 'f(c)': fc, 'error': err})
        if abs(fc) < tol or err < tol:
            return iters, c, None
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    return iters, c, None

def regula_falsi(f, a, b, tol, max_iter):
    if f(a) * f(b) >= 0:
        return [], None, "f(a) and f(b) must have opposite signs."
    iters=[]
    c=a
    for i in range(1, max_iter+1):
        fa, fb = f(a), f(b)
        c_prev = c
        c = (a*fb - b*fa) / (fb - fa)
        fc = f(c)
        err = abs(c - c_prev) if i>1 else None
        iters.append({'iter': i, 'a': a, 'b': b, 'c': c, 'f(c)': fc, 'error': err})
        if abs(fc) < tol or (err is not None and err < tol):
            return iters, c, None
        if fa * fc < 0:
            b = c
        else:
            a = c
    return iters, c, None

def secant(f, x0, x1, tol, max_iter):
    iters=[]
    for i in range(1, max_iter+1):
        f0, f1 = f(x0), f(x1)
        if (f1-f0)==0:
            return iters, None, "Zero denominator in secant update."
        x2 = x1 - f1*(x1 - x0)/(f1-f0)
        err = abs(x2 - x1)
        iters.append({'iter': i, 'x0': x0, 'x1': x1, 'x2': x2, 'f(x2)': f(x2), 'error': err})
        if abs(f(x2)) < tol or err < tol:
            return iters, x2, None
        x0, x1 = x1, x2
    return iters, x2, None

def newton_raphson(f_expr, f, x0, tol, max_iter):
    df_expr = diff(f_expr, x)
    df = lambdify(x, df_expr, 'math')
    iters=[]
    xi = x0
    for i in range(1, max_iter+1):
        fxi = f(xi)
        dfxi = df(xi)
        if dfxi == 0:
            return iters, None, "Derivative zero. Newton fails."
        x_next = xi - fxi/dfxi
        err = abs(x_next - xi)
        iters.append({'iter': i, 'xi': xi, 'f(xi)': fxi, "f'(xi)": dfxi, 'x_next': x_next, 'error': err})
        if abs(fxi) < tol or err < tol:
            return iters, x_next, None
        xi = x_next
    return iters, xi, None

def fixed_point_iteration(g_str, x0, tol, max_iter):
    g_expr = sympify(g_str)
    g = lambdify(x, g_expr, 'math')
    iters=[]
    xi = x0
    for i in range(1, max_iter+1):
        x_next = g(xi)
        err = abs(x_next - xi)
        iters.append({'iter': i, 'xi': xi, 'g(xi)': x_next, 'error': err})
        if err < tol:
            return iters, x_next, None
        xi = x_next
    return iters, xi, None

def modified_secant(f, x0, delta, tol, max_iter):
    iters=[]
    xi = x0
    for i in range(1, max_iter+1):
        fxi = f(xi)
        denom = f(xi + delta*xi) - fxi
        if denom == 0:
            return iters, None, "Denominator zero in modified secant."
        x_next = xi - (delta*xi*fxi) / denom
        err = abs(x_next - xi)
        iters.append({'iter': i, 'xi': xi, 'f(xi)': fxi, 'x_next': x_next, 'error': err})
        if abs(fxi) < tol or err < tol:
            return iters, x_next, None
        xi = x_next
    return iters, xi, None

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    error = None
    if request.method == 'POST':
        method = request.form.get('method')
        func_str = request.form.get('func').strip()
        tol = float(request.form.get('tol') or 1e-6)
        max_iter = int(request.form.get('max_iter') or 50)
        try:
            f_expr, f = parse_function(func_str)
        except Exception as e:
            error = f"Function parse error: {e}"
            return render_template('index.html', error=error)

        try:
            if method == 'bisection':
                a = float(request.form.get('a'))
                b = float(request.form.get('b'))
                iters, root, err = bisection(f, a, b, tol, max_iter)
            elif method == 'regula':
                a = float(request.form.get('a'))
                b = float(request.form.get('b'))
                iters, root, err = regula_falsi(f, a, b, tol, max_iter)
            elif method == 'secant':
                x0 = float(request.form.get('x0'))
                x1 = float(request.form.get('x1'))
                iters, root, err = secant(f, x0, x1, tol, max_iter)
            elif method == 'newton':
                x0 = float(request.form.get('x0'))
                iters, root, err = newton_raphson(f_expr, f, x0, tol, max_iter)
            elif method == 'fixed':
                g_str = request.form.get('g')
                x0 = float(request.form.get('x0'))
                iters, root, err = fixed_point_iteration(g_str, x0, tol, max_iter)
            elif method == 'modified_secant':
                x0 = float(request.form.get('x0'))
                delta = float(request.form.get('delta') or 1e-3)
                iters, root, err = modified_secant(f, x0, delta, tol, max_iter)
            else:
                iters = []
                root = None
                err = "Unknown method"
        except Exception as e:
            iters = []
            root = None
            err = str(e)

        if err:
            error = err
        else:
            result = {'iters': iters, 'root': root}
    return render_template('index.html', result=result, error=error)
    
if __name__ == '__main__':
    app.run(debug=True)
