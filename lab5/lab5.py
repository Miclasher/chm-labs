"""
Лабораторна робота №5. Природний кубічний інтерполяційний сплайн.
Функція f(x) = 2^x на проміжку [0; 2] (функція №5), ті самі вузли,
що й у лабораторній роботі №4 (нерівномірна сітка з 11 вузлів).

Сплайн на кожному відрізку [x_{i-1}; x_i], i = 1..n:
  s_i(x) = a_i + b_i (x - x_i) + c_i/2 (x - x_i)^2 + d_i/6 (x - x_i)^3,
коефіцієнти c_i -- з тридіагональної системи (метод прогонки), c_0 = c_n = 0.

Запуск:
  python3 lab5.py                 # вузли за seed, заданим у SEED
  python3 lab5.py --seed 7        # інша нерівномірна сітка
Усі дані для звіту записуються у results.tex (команди \\newcommand),
графіки -- у теку figures/.
"""
import argparse
import math
import os
import random

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 5            # зерно генератора вузлів за замовчуванням (як у ЛР4)
A, B = 0.0, 2.0     # проміжок
N = 10               # кількість відрізків (вузлів N + 1 = 11 для N = 10)
TEX_FILE = "results.tex"
FIG_DIR = "figures"


def f(x):
    return 2.0 ** x

def df(x):
    return 2.0 ** x * math.log(2)

def d2f(x):
    """Друга похідна: (2^x)'' = 2^x ln^2 2."""
    return 2.0 ** x * math.log(2) ** 2


# ---------------------------------------------------------------------------
def generate_nodes(seed=SEED, n=N, a=A, b=B):
    """Нерівномірна сітка: кінці a, b та n-1 випадкових внутрішніх вузлів
    (2 знаки після коми). Відкидаються сітки з кроком < 0,08 або з
    відношенням max h / min h < 2 (щоб сітка була явно нерівномірною)."""
    rng = random.Random(seed)
    while True:
        inner = sorted(round(rng.uniform(a, b), 2) for _ in range(n - 1))
        x = [a] + inner + [b]
        h = [x[i + 1] - x[i] for i in range(n)]
        if min(h) >= 0.8 / n:
            return x


# ---------------------------------------------------------------------------
# Метод прогонки для тридіагональної системи
#   low[i] * c[i-1] + diag[i] * c[i] + up[i] * c[i+1] = rhs[i]
# ---------------------------------------------------------------------------
def tridiagonal_solve(low, diag, up, rhs):
    m = len(diag)
    if m == 0:
        return [], [], []
    alpha = [0.0] * m
    beta = [0.0] * m
    # прямий хід
    for i in range(m):
        den = diag[i] + (low[i] * alpha[i - 1] if i > 0 else 0.0)
        alpha[i] = -up[i] / den if i < m - 1 else 0.0
        beta[i] = (rhs[i] - (low[i] * beta[i - 1] if i > 0 else 0.0)) / den
    # зворотний хід
    c = [0.0] * m
    c[m - 1] = beta[m - 1]
    for i in range(m - 2, -1, -1):
        c[i] = alpha[i] * c[i + 1] + beta[i]
    return c, alpha, beta


# ---------------------------------------------------------------------------
# Побудова природного кубічного сплайна
# ---------------------------------------------------------------------------
def natural_spline(x, y):
    n = len(x) - 1
    h = [None] + [x[i] - x[i - 1] for i in range(1, n + 1)]   # h[1..n]
    low, diag, up, rhs = [], [], [], []
    for i in range(1, n):
        low.append(h[i] if i > 1 else 0.0)
        diag.append(2.0 * (h[i] + h[i + 1]))
        up.append(h[i + 1] if i < n - 1 else 0.0)
        rhs.append(6.0 * ((y[i + 1] - y[i]) / h[i + 1] - (y[i] - y[i - 1]) / h[i]))
    c_inner, alpha, beta = tridiagonal_solve(low, diag, up, rhs)
    c = [0.0] + c_inner + [0.0]                                # c_0 = c_n = 0
    a = [None] * (n + 1)
    b = [None] * (n + 1)
    d = [None] * (n + 1)
    for i in range(1, n + 1):
        a[i] = y[i]
        d[i] = (c[i] - c[i - 1]) / h[i]
        b[i] = h[i] / 2 * c[i] - h[i] ** 2 / 6 * d[i] + (y[i] - y[i - 1]) / h[i]
    system = dict(low=low, diag=diag, up=up, rhs=rhs, alpha=alpha, beta=beta)
    return dict(x=x, y=y, h=h, a=a, b=b, c=c, d=d, system=system)


def spline_eval(sp, t, der=0):
    """Значення сплайна (der=0) або його похідних (der=1, 2) у точці t."""
    x = sp["x"]
    n = len(x) - 1
    i = 1
    while i < n and t > x[i]:
        i += 1
    u = t - x[i]
    a, b, c, d = sp["a"][i], sp["b"][i], sp["c"][i], sp["d"][i]
    if der == 0:
        return a + b * u + c / 2 * u ** 2 + d / 6 * u ** 3
    if der == 1:
        return b + c * u + d / 2 * u ** 2
    return c + d * u


def piece_eval(sp, i, t, der=0):
    """Значення i-го многочлена s_i (без вибору відрізка) -- для перевірки
    неперервності у вузлах."""
    u = t - sp["x"][i]
    a, b, c, d = sp["a"][i], sp["b"][i], sp["c"][i], sp["d"][i]
    return [a + b * u + c / 2 * u ** 2 + d / 6 * u ** 3,
            b + c * u + d / 2 * u ** 2,
            c + d * u][der]


# ---------------------------------------------------------------------------
# Форматування чисел для LaTeX
# ---------------------------------------------------------------------------
def num(x, d):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace(".", "{,}")


def sci(x, d=2):
    if x == 0:
        return "0"
    if 0.1 <= abs(x) < 1e4:
        return num(x, d)
    p = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** p
    if abs(float(f"{m:.{d}f}")) >= 10:
        m, p = m / 10, p + 1
    return f"{num(m, d)}\\cdot 10^{{{p}}}"


def signed(x, d):
    return ("+" if x >= 0 else "-") + num(abs(x), d)


# ---------------------------------------------------------------------------
# Графіки
# ---------------------------------------------------------------------------
def make_figures(sp, fig_dir=FIG_DIR):
    os.makedirs(fig_dir, exist_ok=True)
    x, y = sp["x"], sp["y"]
    t = np.linspace(A, B, 2001)
    s0 = np.array([spline_eval(sp, v) for v in t])
    s1 = np.array([spline_eval(sp, v, 1) for v in t])
    s2 = np.array([spline_eval(sp, v, 2) for v in t])
    plt.rcParams.update({"font.size": 11})

    # 1) функція і сплайн
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(t, f(t), color="#1f77b4", lw=2.2, label=r"$f(x)=2^x$")
    ax.plot(t, s0, "--", color="#d62728", lw=1.6, label=r"сплайн $s(x)$")
    ax.plot(x, y, "o", color="black", ms=5, label="вузли інтерполяції")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "spline.pdf"))
    plt.close(fig)

    # 2) похибка s(x) - f(x)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(t, s0 - f(t), color="#2ca02c", lw=1.5)
    ax.plot(x, np.zeros(len(x)), "o", color="black", ms=4, label="вузли")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$s(x)-f(x)$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "error.pdf"))
    plt.close(fig)
    # 3) друга похідна
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(t, [d2f(v) for v in t], color="#1f77b4", lw=2, label=r"$f''(x)=2^x\ln^2 2$")
    ax.plot(t, s2, "--", color="#d62728", lw=1.6, label=r"$s''(x)$")
    ax.plot(x, sp["c"], "o", color="black", ms=4, label=r"$c_i=s''(x_i)$")
    ax.set_xlabel("$x$")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "second_derivative.pdf"))
    plt.close(fig)
    # 3) перша похідна
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(t, [df(v) for v in t], color="#1f77b4", lw=2, label=r"$f'(x)=2^x\ln 2$")
    ax.plot(t, s1, "--", color="#d62728", lw=1.6, label=r"$s'(x)$")
    ax.plot(x, [spline_eval(sp, xi, 1) for xi in x], "o", color="black", ms=4, label=r"$s'(x_i)$")
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$s'(x)$")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "first_derivative.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Запис результатів у results.tex
# ---------------------------------------------------------------------------
def write_tex(path, seed, sp, checks, errors):
    x, y, h = sp["x"], sp["y"], sp["h"]
    a, b, c, d = sp["a"], sp["b"], sp["c"], sp["d"]
    S = sp["system"]
    n = len(x) - 1
    lines = []

    def w(name, value):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    w("UserSeed", seed)
    w("NInt", n)
    w("NNodes", n + 1)
    w("HMin", num(min(h[1:]), 2))
    w("HMax", num(max(h[1:]), 2))
    w("NodeList", "; ".join(num(v, 2) for v in x))

    rows = []
    for i in range(n + 1):
        hi = num(h[i], 2) if i > 0 else "--"
        rows.append(f"{i} & {num(x[i], 2)} & {num(y[i], 6)} & {hi} \\\\")
    w("NodeRows", "\n".join(rows))

    # тридіагональна система
    rows = []
    for k in range(n - 1):
        i = k + 1
        lo = num(S["low"][k], 2) if k > 0 else "--"
        upv = num(S["up"][k], 2) if k < n - 2 else "--"
        rows.append(f"{i} & {lo} & {num(S['diag'][k], 2)} & {upv} & {num(S['rhs'][k], 6)} & "
                    f"{num(S['alpha'][k], 6) if k < n - 2 else '--'} & {num(S['beta'][k], 6)} & "
                    f"{num(c[i], 6)} \\\\")
    w("SystemRows", "\n".join(rows))

    # перше рівняння системи у розгорнутому вигляді
    if n >= 2:
        w("FirstEq",
          f"&{num(h[1], 2)}\\cdot c_0+2({num(h[1], 2)}+{num(h[2], 2)})\\,c_1+{num(h[2], 2)}\\,c_2\\\\"
          f"&\\qquad=6\\left(\\frac{{{num(y[2], 6)}-{num(y[1], 6)}}}{{{num(h[2], 2)}}}"
          f"-\\frac{{{num(y[1], 6)}-{num(y[0], 6)}}}{{{num(h[1], 2)}}}\\right)")
        w("FirstEqNum",
          f"{num(S['diag'][0], 2)}\\,c_1+{num(S['up'][0], 2)}\\,c_2={num(S['rhs'][0], 6)}")
    else:
        w("FirstEq", "c_0 = 0, \\quad c_1 = 0")
        w("FirstEqNum", "0 = 0")

    # діагональна перевага
    dom = []
    for k in range(n - 1):
        side = abs(S["low"][k]) + abs(S["up"][k])
        dom.append(f"{k + 1} & {num(abs(S['diag'][k]), 2)} & {num(side, 2)} & "
                   f"${'>' if abs(S['diag'][k]) > side else '\\leqslant'}$ \\\\")
    w("DominanceRows", "\n".join(dom))

    # коефіцієнти
    rows = []
    for i in range(1, n + 1):
        rows.append(f"{i} & $[{num(x[i - 1], 2)};\\,{num(x[i], 2)}]$ & {num(a[i], 6)} & "
                    f"{num(b[i], 6)} & {num(c[i], 6)} & {num(d[i], 6)} \\\\")
    w("CoefRows", "\n".join(rows))

    # розгорнутий запис сплайна
    pieces = []
    for i in range(1, n + 1):
        xi = num(x[i], 2)
        u = f"(x-{xi})"
        pieces.append(
            f"{num(a[i], 4)}{signed(b[i], 4)}{u}{signed(c[i] / 2, 4)}{u}^2"
            f"{signed(d[i] / 6, 4)}{u}^3, & x\\in[{num(x[i - 1], 2)};\\,{xi}]")
    w("SplinePieces", "\\\\\n".join(pieces))

    # розрахунок для першого відрізка
    w("FirstPiece",
      f"d_1&=\\frac{{c_1-c_0}}{{h_1}}=\\frac{{{num(c[1], 6)}-0}}{{{num(h[1], 2)}}}={num(d[1], 6)},\\\\"
      f"b_1&=\\frac{{h_1}}{{2}}c_1-\\frac{{h_1^2}}{{6}}d_1+\\frac{{f_1-f_0}}{{h_1}}=\\\\"
      f"&=\\frac{{{num(h[1], 2)}}}{{2}}\\cdot{num(c[1], 6)}-\\frac{{{num(h[1], 2)}^2}}{{6}}\\cdot"
      f"{num(d[1], 6)}+\\frac{{{num(y[1], 6)}-{num(y[0], 6)}}}{{{num(h[1], 2)}}}={num(b[1], 6)},\\\\"
      f"a_1&=f_1={num(a[1], 6)}")

    # перевірки
    w("JumpS", sci(checks["jump"][0]))
    w("JumpDS", sci(checks["jump"][1]))
    w("JumpDDS", sci(checks["jump"][2]))
    w("NodeErr", sci(checks["node_err"]))
    w("SppA", sci(checks["spp_a"]))
    w("SppB", sci(checks["spp_b"]))
    w("ScipyDiff", sci(checks["scipy"]) if checks["scipy"] is not None else "--")
    w("FppA", num(d2f(A), 4))
    w("FppB", num(d2f(B), 4))

    # похибки
    rows = []
    for (xm, fm, sm, e) in errors["mid"]:
        rows.append(f"{num(xm, 3)} & {num(fm, 6)} & {num(sm, 6)} & ${sci(e)}$ \\\\")
    w("MidRows", "\n".join(rows))
    w("MaxErr", sci(errors["max"]))
    w("MaxErrX", num(errors["max_x"], 3))
    w("MaxErrInner", sci(errors["max_inner"]))
    w("InnerFrom", num(errors["inner_from"], 2))
    w("InnerTo", num(errors["inner_to"], 2))

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Згенеровано lab5.py -- не редагувати вручну\n")
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ЛР5: природний кубічний сплайн для 2^x")
    ap.add_argument("--seed", type=int, default=SEED, help="зерно генератора вузлів")
    ap.add_argument("--n", type=int, default=N, help="кількість відрізків")
    args = ap.parse_args()

    if args.n < 1:
        raise ValueError("Кількість відрізків n має бути >= 1")

    x = generate_nodes(seed=args.seed, n=args.n)
    y = [f(v) for v in x]
    sp = natural_spline(x, y)
    n = len(x) - 1

    print(f"seed = {args.seed}, n = {n}")
    print("Вузли:", x)
    print(f"{'i':>2} {'x_i':>6} {'f(x_i)':>10} {'a_i':>10} {'b_i':>10} {'c_i':>10} {'d_i':>10}")
    for i in range(n + 1):
        if i == 0:
            print(f"{i:>2} {x[i]:6.2f} {y[i]:10.6f} {'':>10} {'':>10} {sp['c'][0]:10.6f}")
        else:
            print(f"{i:>2} {x[i]:6.2f} {y[i]:10.6f} {sp['a'][i]:10.6f} {sp['b'][i]:10.6f} "
                  f"{sp['c'][i]:10.6f} {sp['d'][i]:10.6f}")

    # перевірка умов сплайна
    jump = [0.0, 0.0, 0.0]
    for i in range(1, n):
        for k in range(3):
            jump[k] = max(jump[k], abs(piece_eval(sp, i, x[i], k) - piece_eval(sp, i + 1, x[i], k)))
    node_err = max(abs(piece_eval(sp, i, x[i]) - y[i]) for i in range(1, n + 1))
    node_err = max(node_err, abs(piece_eval(sp, 1, x[0]) - y[0]))
    spp_a = abs(spline_eval(sp, A, 2))
    spp_b = abs(spline_eval(sp, B, 2))
    try:
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(x, y, bc_type="natural")
        tt = np.linspace(A, B, 2001)
        scipy_diff = float(np.max(np.abs(cs(tt) - np.array([spline_eval(sp, v) for v in tt]))))
    except ImportError:
        scipy_diff = None
    checks = dict(jump=jump, node_err=node_err, spp_a=spp_a, spp_b=spp_b, scipy=scipy_diff)
    print(f"Розриви у внутрішніх вузлах: s {jump[0]:.2e}, s' {jump[1]:.2e}, s'' {jump[2]:.2e}")
    print(f"max |s(x_i) - f(x_i)| = {node_err:.2e}")
    print(f"s''(a) = {spp_a:.2e}, s''(b) = {spp_b:.2e}")
    if scipy_diff is not None:
        print(f"max |s - scipy.CubicSpline(natural)| = {scipy_diff:.2e}")

    # похибка
    mid = []
    for i in range(1, n + 1):
        xm = (x[i - 1] + x[i]) / 2
        sm = spline_eval(sp, xm)
        mid.append((xm, f(xm), sm, abs(sm - f(xm))))
    tt = np.linspace(A, B, 20001)
    err = np.array([abs(spline_eval(sp, v) - f(v)) for v in tt])
    k = int(np.argmax(err))

    if n >= 4:
        inner = (tt >= x[2]) & (tt <= x[n - 2])
        max_inner = float(err[inner].max())
        inner_from, inner_to = x[2], x[n - 2]
    else:
        max_inner = float(err.max())
        inner_from, inner_to = x[0], x[n]

    errors = dict(
        mid=mid,
        max=float(err[k]),
        max_x=float(tt[k]),
        max_inner=max_inner,
        inner_from=inner_from,
        inner_to=inner_to,
    )
    print("Похибка в серединах відрізків:")
    for xm, fm, sm, e in mid:
        print(f"  x = {xm:.3f}  f = {fm:.6f}  s = {sm:.6f}  |s-f| = {e:.2e}")
    print(f"max |s - f| на [0;2] = {errors['max']:.2e} (x = {errors['max_x']:.3f})")
    print(f"max |s - f| на [{inner_from};{inner_to}] = {errors['max_inner']:.2e}")

    make_figures(sp)
    write_tex(TEX_FILE, args.seed, sp, checks, errors)
    print(f"Результати записано у {TEX_FILE}, графіки -- у {FIG_DIR}/")


if __name__ == "__main__":
    main()
