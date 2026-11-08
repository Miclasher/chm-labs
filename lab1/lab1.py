"""Лабораторна робота №1, варіант 55.

Найбільший корінь рівняння 3x - cos(x) - 1 = 0 методами дихотомії
та релаксації з точністю eps = 1e-4.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-4
A, B = 0.0, 1.0          # початковий проміжок (спільний для обох методів)
X0 = (A + B) / 2         # початкове наближення (спільне для обох методів)


def f(x):
    return 3 * x - math.cos(x) - 1


def df(x):
    return 3 + math.sin(x)


def sgn(v):
    return (v > 0) - (v < 0)


def dichotomy(a, b, eps):
    """Метод ділення навпіл. Повертає список (n, a_n, b_n, x_n, f(x_n), |x_n - x_{n-1}|)."""
    x = (a + b) / 2
    rows = [(0, a, b, x, f(x), None)]
    n = 0
    while True:
        n += 1
        if sgn(f(a)) == sgn(f(x)):
            a = x
        else:
            b = x
        x_new = (a + b) / 2
        delta = abs(x_new - x)
        x = x_new
        rows.append((n, a, b, x, f(x), delta))
        if delta <= eps:
            return rows


def relaxation(x0, tau, eps, sign=-1):
    """Метод релаксації x_{n+1} = x_n + sign*tau*f(x_n).
    Повертає список (n, x_n, f(x_n), |x_n - x_{n-1}|)."""
    x = x0
    rows = [(0, x, f(x), None)]
    n = 0
    while True:
        n += 1
        x_new = x + sign * tau * f(x)
        delta = abs(x_new - x)
        x = x_new
        rows.append((n, x, f(x), delta))
        if delta <= eps:
            return rows


def reference_root(a, b):
    """Еталонне значення кореня (метод Ньютона до машинної точності)."""
    x = (a + b) / 2
    for _ in range(50):
        x -= f(x) / df(x)
    return x


def main():
    x_star = reference_root(A, B)

    # ---------- Дихотомія ----------
    n_apr_dich = math.floor(math.log2((B - A) / EPS))
    dich = dichotomy(A, B, EPS)
    n_post_dich = dich[-1][0]

    # ---------- Релаксація ----------
    # f'(x) = 3 + sin x зростає на [0; 1], тому
    m1 = df(A)                    # min |f'(x)| = 3
    M1 = df(B)                    # max |f'(x)| = 3 + sin 1
    tau = 2 / (M1 + m1)           # оптимальний параметр
    q = (M1 - m1) / (M1 + m1)
    dist0 = max(X0 - A, B - X0)   # оцінка |x0 - x*|
    n_apr_rel = math.floor(math.log(dist0 / EPS) / math.log(1 / q)) + 1
    rel = relaxation(X0, tau, EPS, sign=-1)   # f'(x) > 0 -> знак «-»
    n_post_rel = rel[-1][0]

    print(f"f(a) = {f(A):.6f}, f(b) = {f(B):.6f}")
    print(f"Еталонний корінь x* = {x_star:.15f}")
    print("\nДихотомія:")
    print(f"{'n':>3} {'a_n':>12} {'b_n':>12} {'x_n':>12} {'f(x_n)':>13} {'|x_n-x_n-1|':>12}")
    for n, a, b, x, fx, d in dich:
        ds = "—" if d is None else f"{d:.6e}"
        print(f"{n:>3} {a:12.8f} {b:12.8f} {x:12.8f} {fx:13.6e} {ds:>12}")
    print(f"Апріорна оцінка: n >= [log2((b-a)/eps)] = [{math.log2((B - A) / EPS):.4f}] = {n_apr_dich}")
    print(f"Апостеріорна оцінка: {n_post_dich}; x* ~ {dich[-1][3]:.8f}; "
          f"|x_n - x*| = {abs(dich[-1][3] - x_star):.3e}")

    print("\nРелаксація:")
    print(f"m1 = {m1:.6f}, M1 = {M1:.6f}, tau0 = {tau:.6f}, q0 = {q:.6f}")
    print(f"{'n':>3} {'x_n':>14} {'f(x_n)':>13} {'|x_n-x_n-1|':>12}")
    for n, x, fx, d in rel:
        ds = "—" if d is None else f"{d:.6e}"
        print(f"{n:>3} {x:14.10f} {fx:13.6e} {ds:>12}")
    print(f"Апріорна оцінка: n >= [ln(|x0-x*|/eps)/ln(1/q0)] + 1 = "
          f"[{math.log(dist0 / EPS) / math.log(1 / q):.4f}] + 1 = {n_apr_rel}")
    print(f"Апостеріорна оцінка: {n_post_rel}; x* ~ {rel[-1][1]:.10f}; "
          f"|x_n - x*| = {abs(rel[-1][1] - x_star):.3e}")

    # ---------- Графіки ----------
    xs = [-3 + 6 * i / 600 for i in range(601)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(xs, [f(x) for x in xs], label=r"$f(x)=3x-\cos x-1$")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvspan(A, B, color="tab:orange", alpha=0.15, label=r"$[a;b]=[0;1]$")
    ax.plot([x_star], [0], "o", color="tab:red", label=rf"$x^*\approx{x_star:.4f}$")
    ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("figures/function.pdf"); plt.close(fig)

    xs = [-1 + 3 * i / 300 for i in range(301)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(xs, [3 * x - 1 for x in xs], label=r"$y=3x-1$")
    ax.plot(xs, [math.cos(x) for x in xs], label=r"$y=\cos x$")
    ax.plot([x_star], [math.cos(x_star)], "o", color="tab:red", label=r"$x^*$")
    ax.set_ylim(-2, 2.5); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("figures/graphical.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.semilogy([r[0] for r in dich], [abs(r[3] - x_star) for r in dich], "o-", label="Дихотомія")
    ax.semilogy([r[0] for r in rel], [max(abs(r[1] - x_star), 1e-17) for r in rel], "s-",
                label="Релаксація")
    ax.axhline(EPS, color="gray", ls="--", label=r"$\varepsilon=10^{-4}$")
    ax.set_xlabel("Номер ітерації $n$"); ax.set_ylabel(r"$|x_n-x^*|$")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig("figures/convergence.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
