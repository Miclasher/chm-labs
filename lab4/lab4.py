"""
Лабораторна робота №4, варіант 1. Інтерполяція.
Функція f(x) = 2^x, x in [0; 2], задана таблично в 11 вузлах з нерівномірним кроком.
  А) інтерполяційний поліном Ньютона (формули вперед і назад, схема Горнера);
  Б) обернена інтерполяція: розв'язання рівняння f(x) = y*.

Запуск:
  python3 lab4.py                 # вузли за seed, заданим у SEED
  python3 lab4.py --seed 7        # інша сітка вузлів
Усі дані для звіту записуються у results.tex, графіки -- у figures/.
"""
import argparse
import math
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 5                      # зерно генератора вузлів за замовчуванням
A, B = 0.0, 2.0
N = 10                        # степінь полінома, вузлів N + 1
Y_STAR = 3.0                  # y* для оберненої інтерполяції
X_TEST = [0.05, 0.5, 1.05, 1.95]
TEX_FILE = "results.tex"


def f(x):
    return 2.0 ** x


# ---------------------------------------------------------------------------
# Вузли (той самий генератор використовується в лабораторній роботі №5)
# ---------------------------------------------------------------------------
def generate_nodes(seed=SEED, n=N, a=A, b=B):
    """Кінці відрізка + (n-1) випадкова внутрішня точка з кроком 0,01.
    Сітку відкидаємо, якщо вузли надто близькі (h_min < 0,08) або крок
    майже рівномірний (h_max / h_min < 2)."""
    rng = random.Random(seed)
    while True:
        inner = sorted(round(rng.uniform(a, b), 2) for _ in range(n - 1))
        x = [a] + inner + [b]
        h = [x[i + 1] - x[i] for i in range(n)]
        if min(h) >= 0.08 and max(h) / min(h) >= 2:
            return x


# ---------------------------------------------------------------------------
# Метод Ньютона
# ---------------------------------------------------------------------------
def divided_differences(x, y):
    """Таблиця роздiлених рiзниць: t[k][i] = f(x_i, ..., x_{i+k})."""
    t = [list(y)]
    for k in range(1, len(x)):
        prev = t[-1]
        t.append([(prev[i + 1] - prev[i]) / (x[i + k] - x[i])
                  for i in range(len(x) - k)])
    return t


def newton_coefficients(x, y):
    """Коефіцієнти формул Ньютона вперед і назад:
    вперед: f(x_0, ..., x_k) -- перший рядок таблиці;
    назад:  f(x_{n-k}, ..., x_n) -- останній рядок таблиці."""
    t = divided_differences(x, y)
    return [col[0] for col in t], [col[-1] for col in t], t


def horner(c, nodes, x):
    """P(x) = c_0 + c_1 (x - z_0) + ... + c_n (x - z_0)...(x - z_{n-1})."""
    p = c[-1]
    for k in range(len(c) - 2, -1, -1):
        p = p * (x - nodes[k]) + c[k]
    return p


class Newton:
    """Інтерполяційний поліном Ньютона за таблицею (x_i, y_i).
    Формулу вперед застосовуємо, якщо точка ближча до x_0, інакше -- назад."""

    def __init__(self, x, y):
        self.x = list(x)
        self.fwd, self.bwd, self.table = newton_coefficients(x, y)

    def forward(self, t):
        return horner(self.fwd, self.x, t)

    def backward(self, t):
        return horner(self.bwd, self.x[::-1], t)

    def is_forward(self, t):
        return t - self.x[0] <= self.x[-1] - t

    def __call__(self, t):
        return self.forward(t) if self.is_forward(t) else self.backward(t)

    def terms(self, t):
        """Доданки формули вперед: f(x_0..x_k)(t - x_0)...(t - x_{k-1})."""
        out, w = [], 1.0
        for k, c in enumerate(self.fwd):
            out.append(c * w)
            w *= t - self.x[k]
        return out


def omega(nodes, t):
    return np.prod([t - z for z in nodes], axis=0)


def bound_direct(x, t):
    """|f(t) - P_n(t)| <= M_{n+1} |omega(t)| / (n+1)!,
    M_{n+1} = max |(2^x)^{(n+1)}| = 2^b ln^{n+1} 2."""
    m = len(x)
    return 2 ** x[-1] * math.log(2) ** m * abs(omega(x, t)) / math.factorial(m)


def bound_inverse(y, t):
    """|x* - L_n(y*)| <= M~_{n+1} |omega(y*)| / (n+1)!, x(y) = log_2 y,
    |x^{(n+1)}(y)| = n! / (y^{n+1} ln 2) -> максимум при y = y_0."""
    m = len(y)
    M = math.factorial(m - 1) / (y[0] ** m * math.log(2))
    return M * abs(omega(y, t)) / math.factorial(m)


# ---------------------------------------------------------------------------
# Графіки
# ---------------------------------------------------------------------------
def plots(x, y, P, Q, x_star):
    t = np.linspace(A, B, 801)
    t_nodes = np.array(x)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(t, f(t), "k-", lw=2.5, alpha=0.35, label=r"$f(x)=2^x$")
    ax.plot(t, [P(v) for v in t], "b--", lw=1.2, label=r"$P_{10}(x)$")
    ax.plot(x, y, "ro", ms=5, label="вузли")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("figures/newton.pdf"); plt.close(fig)

    err = np.abs(f(t) - np.array([P(v) for v in t]))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.semilogy(t, err, "b-", lw=1, label=r"$|f(x)-P_{10}(x)|$")
    ax.semilogy(t, bound_direct(x, t), "r--", lw=1, label="теоретична оцінка")
    for v in t_nodes:
        ax.axvline(v, color="gray", lw=0.5, ls=":")
    ax.set_ylim(1e-18, 1e-7)
    ax.set_xlabel("$x$"); ax.grid(alpha=0.3, which="both"); ax.legend(loc="upper center")
    fig.tight_layout(); fig.savefig("figures/newton_error.pdf"); plt.close(fig)

    s = np.linspace(y[0], y[-1], 801)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(s, np.log2(s), "k-", lw=2.5, alpha=0.35, label=r"$x(y)=\log_2 y$")
    ax.plot(s, [Q(v) for v in s], "b--", lw=1.2, label=r"$L_{10}(y)$")
    ax.plot(y, x, "ro", ms=5, label="вузли $(y_i, x_i)$")
    ax.axvline(Y_STAR, color="g", lw=0.8, ls="--")
    ax.axhline(x_star, color="g", lw=0.8, ls="--")
    ax.plot([Y_STAR], [x_star], "gs", ms=7, label=r"$(y^*, x^*)$")
    ax.set_xlabel("$y$"); ax.set_ylabel("$x$"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("figures/inverse.pdf"); plt.close(fig)

    err = np.abs(np.log2(s) - np.array([Q(v) for v in s]))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.semilogy(s, err, "b-", lw=1, label=r"$|\log_2 y-L_{10}(y)|$")
    ax.semilogy(s, bound_inverse(y, s), "r--", lw=1, label="теоретична оцінка")
    for v in y:
        ax.axvline(v, color="gray", lw=0.5, ls=":")
    ax.axvline(Y_STAR, color="g", lw=0.8, ls="--", label="$y^*$")
    ax.set_ylim(1e-14, 10)
    ax.set_xlabel("$y$"); ax.grid(alpha=0.3, which="both"); ax.legend(loc="lower center")
    fig.tight_layout(); fig.savefig("figures/inverse_error.pdf"); plt.close(fig)


# ---------------------------------------------------------------------------
# Вивід
# ---------------------------------------------------------------------------
def num(x, d=6):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return s.replace(".", "{,}")


def sci(x, d=2):
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return f"{m.replace('.', '{,}')}\\cdot 10^{{{int(e)}}}"


def gnum(x, d=6):
    """Звичайний запис для |x| >= 10^-3, інакше a·10^p."""
    return num(x, d) if x == 0 or abs(x) >= 1e-3 else sci(x, 3)


def par(v):
    s = num(v, 2)
    return f"(x-{s})" if v != 0 else "x"


def write_tex(path, seed, x, y, P, Q, tests, x_star):
    lines = ["% Згенеровано lab4.py -- не редагувати вручну"]

    def w(name, value):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    n = len(x) - 1
    h = [x[i + 1] - x[i] for i in range(n)]
    w("UserSeed", seed)
    w("NodesList", ";\\ \\allowbreak ".join(num(v, 2) for v in x))
    w("HMin", num(min(h), 2))
    w("HMax", num(max(h), 2))
    w("HRatio", num(max(h) / min(h), 2))
    w("NodeRows", "\n".join(
        f"{i} & {num(x[i], 2)} & {num(h[i], 2) if i < n else '---'} & {num(y[i])} \\\\"
        for i in range(n + 1)))

    # розпис перших роздiлених рiзниць
    t = P.table
    w("DDWork",
      f"f(x_0,x_1)=\\frac{{f(x_1)-f(x_0)}}{{x_1-x_0}}=\\frac{{{num(y[1])}-{num(y[0])}}}"
      f"{{{num(x[1], 2)}-{num(x[0], 2)}}}\\approx{num(t[1][0])},\\\\"
      f"f(x_1,x_2)=\\frac{{f(x_2)-f(x_1)}}{{x_2-x_1}}=\\frac{{{num(y[2])}-{num(y[1])}}}"
      f"{{{num(x[2], 2)}-{num(x[1], 2)}}}\\approx{num(t[1][1])},\\\\"
      f"f(x_0,x_1,x_2)=\\frac{{f(x_1,x_2)-f(x_0,x_1)}}{{x_2-x_0}}=\\frac{{{num(t[1][1])}-{num(t[1][0])}}}"
      f"{{{num(x[2], 2)}-{num(x[0], 2)}}}\\approx{num(t[2][0])}.")
    for name, orders in (("DDRowsA", range(1, 6)), ("DDRowsB", range(6, n + 1))):
        w(name, "\n".join(
            f"{i} & {num(x[i], 2)} & " + " & ".join(
                f"${gnum(t[k][i], 5)}$" if i < len(t[k]) else "" for k in orders) + " \\\\"
            for i in range(len(t[orders[0]]))))
    w("CoefRows", "\n".join(
        f"{k} & ${gnum(P.fwd[k], 8)}$ & ${gnum(P.bwd[k], 8)}$ \\\\" for k in range(n + 1)))
    w("PFwd", "P_{10}(x)\\approx " + "".join(
        ("" if k == 0 else " \\\\ + " if k == 3 else " + ") + f"{num(P.fwd[k], 6)}" + "".join(par(v) for v in x[:k])
        for k in range(4)) + "+\\ldots")
    w("PBwd", "P_{10}(x)\\approx " + "".join(
        ("" if k == 0 else " \\\\ + " if k == 3 else " + ") + f"{num(P.bwd[k], 6)}" + "".join(par(v) for v in x[::-1][:k])
        for k in range(4)) + "+\\ldots")
    w("MBound", "2^2\\ln^{11}2\\approx" + num(4 * math.log(2) ** 11, 6))

    rows = []
    for v, p, e, bnd, fwd in tests:
        rows.append(f"{num(v, 2)} & {'вперед' if fwd else 'назад'} & ${num(p, 12)}$ & "
                    f"${num(f(v), 12)}$ & ${sci(e)}$ & ${sci(bnd)}$ \\\\")
    w("TestRows", "\n".join(rows))
    w("TermX", num(X_TEST[1], 2))
    w("TermRows", "\n".join(f"{k} & ${sci(abs(c))}$ \\\\" for k, c in enumerate(P.terms(X_TEST[1]))))
    t_grid = np.linspace(A, B, 801)
    w("MaxErrP", sci(max(abs(f(v) - P(v)) for v in t_grid)))

    # обернена інтерполяція
    w("YStar", num(Y_STAR, 0))
    w("XExact", num(math.log2(Y_STAR), 12))
    w("XStar", num(x_star, 12))
    w("InvErr", sci(abs(x_star - math.log2(Y_STAR))))
    w("InvBound", sci(bound_inverse(y, Y_STAR)))
    w("Residual", sci(abs(f(x_star) - Y_STAR)))
    w("InvSide", "вперед" if Q.is_forward(Y_STAR) else "назад")
    w("InvMid", num((y[0] + y[-1]) / 2, 1))
    w("InvRows", "\n".join(
        f"{k} & ${num(y[k])}$ & ${num(x[k], 2)}$ & ${gnum(Q.fwd[k], 8)}$ & ${gnum(Q.bwd[k], 8)}$ \\\\"
        for k in range(n + 1)))
    w("YBetween", f"y_{{{np.searchsorted(y, Y_STAR) - 1}}}={num(y[np.searchsorted(y, Y_STAR) - 1])}"
      f"<y^*<y_{{{np.searchsorted(y, Y_STAR)}}}={num(y[np.searchsorted(y, Y_STAR)])}")
    w("OmegaY", sci(abs(omega(y, Y_STAR))))
    w("MTilde", f"\\frac{{10!}}{{1^{{11}}\\ln2}}\\approx{num(math.factorial(10) / math.log(2), 1)}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ЛР4, варіант 1: інтерполяція")
    ap.add_argument("--seed", type=int, default=SEED, help="зерно генератора вузлів")
    args = ap.parse_args()

    x = generate_nodes(seed=args.seed)
    y = [f(v) for v in x]
    print(f"seed = {args.seed}")
    print(f"{'i':>2} | {'x_i':>5} | {'f(x_i)':>10}")
    for i, (a, b) in enumerate(zip(x, y)):
        print(f"{i:>2} | {a:5.2f} | {b:10.6f}")

    # А) метод Ньютона
    P = Newton(x, y)
    print("\nРоздiленi рiзницi (k -- порядок):")
    for k, col in enumerate(P.table):
        print(f"{k:>2}: " + " ".join(f"{v: .6e}" for v in col))
    print("\nКоефіцієнти вперед:", [f"{v:.8e}" for v in P.fwd])
    print("Коефіцієнти назад: ", [f"{v:.8e}" for v in P.bwd])

    tests = []
    print(f"\n{'x':>5} | формула | {'P_10(x)':>16} | {'f(x)':>16} | {'|f-P|':>9} | оцінка")
    for v in X_TEST:
        p = P(v)
        e, bnd = abs(f(v) - p), bound_direct(x, v)
        tests.append((v, p, e, bnd, P.is_forward(v)))
        print(f"{v:5.2f} | {'вперед' if P.is_forward(v) else 'назад':7} | {p:16.12f} | "
              f"{f(v):16.12f} | {e:9.2e} | {bnd:9.2e}")

    # Б) обернена інтерполяція: таблиця (y_i, x_i), x* = L_n(y*)
    Q = Newton(y, x)
    x_star = Q(Y_STAR)
    print(f"\nОбернена інтерполяція: y* = {Y_STAR}")
    print(f"x* = L_10(y*) = {x_star:.12f} (формула {'вперед' if Q.is_forward(Y_STAR) else 'назад'})")
    print(f"log2(y*)      = {math.log2(Y_STAR):.12f}")
    print(f"|x* - log2 y*| = {abs(x_star - math.log2(Y_STAR)):.2e}, "
          f"оцінка {bound_inverse(y, Y_STAR):.2e}")
    print(f"|f(x*) - y*|   = {abs(f(x_star) - Y_STAR):.2e}")

    plots(x, y, P, Q, x_star)
    write_tex(TEX_FILE, args.seed, x, y, P, Q, tests, x_star)
    with open("nodes.txt", "w") as fh:
        fh.write(" ".join(f"{v:.2f}" for v in x) + "\n")
    print(f"\nДані для звіту записано у {TEX_FILE}, графіки -- у figures/")


if __name__ == "__main__":
    main()
