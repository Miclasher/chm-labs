"""
Лабораторна робота №3, варіант 1. Власні значення.
Знаходження максимального за модулем власного значення матриці A:
  1) методом скалярних добутків;
  2) нормалізованим методом скалярних добутків;
  3) степеневим методом.
Точність eps = 1e-4. Перевірка результатів через numpy.linalg.eigvals.

Запуск:
  python3 lab3.py                 # матриця за seed, заданим у SEED
  python3 lab3.py --seed 7        # інша згенерована матриця
Усі дані для звіту записуються у report.tex (команди \\newcommand).
"""
import argparse
import math
import random

import numpy as np

SEED = 5             # зерно генератора матриці за замовчуванням
EPS = 1e-4
N = 5
MAX_ITER = 1000
TEX_FILE = "report.tex"


# ---------------------------------------------------------------------------
# Генерація матриці
# ---------------------------------------------------------------------------
def generate_matrix(n=N, seed=SEED):
    """Симетрична цілочисельна матриця 5x5:
      * позадіагональні елементи a_ij = a_ji -- випадкові цілі з [1; 4];
      * діагональний елемент строго більший за суму позадіагональних у рядку.
    Строга діагональна перевага з додатною діагоналлю для симетричної матриці
    дає A = A^T > 0, тобто всі власні значення дійсні й додатні.
    Матриця з додатними елементами за теоремою Перрона--Фробеніуса має
    просте власне значення lambda_1 > |lambda_i|, i >= 2. Додатково
    відкидаємо матриці, у яких |lambda_2 / lambda_1| > 0.75, щоб lambda_1
    чітко домінувало.
    """
    rng = random.Random(seed)
    while True:
        A = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                A[i][j] = A[j][i] = rng.randint(1, 4)
        for i in range(n):
            off = sum(A[i][j] for j in range(n) if j != i)
            A[i][i] = rng.randint(off + 1, off + 6)
        A = np.array(A, dtype=float)
        lam = sorted(np.abs(np.linalg.eigvals(A)), reverse=True)
        if lam[1] / lam[0] <= 0.75:
            return A


# ---------------------------------------------------------------------------
# Методи
# ---------------------------------------------------------------------------
def scalar_product(A, x0, eps=EPS):
    """Метод скалярних добутків: x^{k+1} = A x^k,
    lambda^{k+1} = (x^{k+1}, x^k) / (x^k, x^k)."""
    x = x0.copy()
    lam_prev = None
    history = []
    for k in range(1, MAX_ITER + 1):
        x_new = A @ x
        lam = np.dot(x_new, x) / np.dot(x, x)
        delta = None if lam_prev is None else abs(lam - lam_prev)
        history.append((k, x_new.copy(), lam, delta))
        if delta is not None and delta <= eps:
            return lam, history
        x, lam_prev = x_new, lam
    raise RuntimeError("Метод скалярних добутків не збігся")


def normalized_scalar_product(A, x0, eps=EPS):
    """Нормалізований метод скалярних добутків:
    e^k = x^k / ||x^k||_2,  x^{k+1} = A e^k,
    lambda^{k+1} = (x^{k+1}, e^k) / (e^k, e^k)."""
    e = x0.copy()
    lam_prev = None
    history = []
    for k in range(1, MAX_ITER + 1):
        x_new = A @ e
        lam = np.dot(x_new, e) / np.dot(e, e)
        e_new = x_new / np.linalg.norm(x_new)
        delta = None if lam_prev is None else abs(lam - lam_prev)
        history.append((k, e_new.copy(), lam, delta))
        if delta is not None and delta <= eps:
            return lam, history
        e, lam_prev = e_new, lam
    raise RuntimeError("Нормалізований метод скалярних добутків не збігся")


def power_method(A, x0, eps=EPS):
    """Степеневий метод: x^{k+1} = A e^k,  lambda^{k+1} = x^{k+1}_m / e^k_m,
    e^k = x^k / ||x^k||_inf (нормування від зростання компонент).
    m -- номер найбільшої за модулем компоненти e^k (щоб не ділити на 0)."""
    e = x0.copy()
    lam_prev = None
    history = []
    for k in range(1, MAX_ITER + 1):
        x_new = A @ e
        m = int(np.argmax(np.abs(e)))
        lam = x_new[m] / e[m]
        e_new = x_new / np.max(np.abs(x_new))
        delta = None if lam_prev is None else abs(lam - lam_prev)
        history.append((k, e_new.copy(), lam, delta, m + 1))
        if delta is not None and delta <= eps:
            return lam, history
        e, lam_prev = e_new, lam
    raise RuntimeError("Степеневий метод не збігся")


# ---------------------------------------------------------------------------
# Вивід
# ---------------------------------------------------------------------------
def print_history(name, history, exact):
    print(f"\n=== {name} ===")
    print(f"{'k':>3} | {'вектор':^62} | {'lambda':>12} | {'|dl|':>10}")
    for k, v, lam, d, *_ in history:
        vec = "; ".join(f"{c:11.4e}" if abs(c) >= 1e4 else f"{c:9.5f}" for c in v)
        ds = "—" if d is None else f"{d:.2e}"
        print(f"{k:>3} | {vec:62} | {lam:12.7f} | {ds:>10}")
    lam = history[-1][2]
    print(f"Результат: lambda_max = {lam:.7f}, ітерацій: {len(history)}, "
          f"|lambda - lambda_numpy| = {abs(lam - exact):.2e}")


def num(x, d):
    return f"{x:.{d}f}".replace(".", "{,}")


def sci(x, d=2):
    """Число для LaTeX: звичайний запис для 0,1 <= |x| < 10^4, інакше a·10^p."""
    if x == 0:
        return "0"
    if 0.1 <= abs(x) < 1e4:
        return num(x, d)
    p = int(math.floor(math.log10(abs(x))))
    return f"{num(x / 10 ** p, d)}\\cdot 10^{{{p}}}"


def big(x):
    """Компонента ненормованого вектора: ціле або a·10^p."""
    if abs(x) >= 1e5:
        return sci(x, 3)
    return f"{x:.0f}"


def fmt(x, d=4):
    """Ціле число без дробової частини, інакше d знаків після коми."""
    return f"{x:.0f}" if abs(x - round(x)) < 1e-12 else num(x, d)


def col(v, d=4):
    return "\\begin{pmatrix}" + " \\\\ ".join(fmt(c, d) for c in v) + "\\end{pmatrix}"


def dot_expr(a, b, d=4):
    """Розписаний скалярний добуток: a_1 b_1 + ... + a_n b_n."""
    def p(c):
        s = fmt(c, d)
        return f"({s})" if c < 0 else s
    return " + ".join(f"{p(x)}\\cdot {p(y)}" for x, y in zip(a, b))


def rel(*vals):
    """"=" для цілих значень, інакше "\\approx"."""
    exact = all(abs(v - round(v)) < 1e-12 for v in np.ravel(vals))
    return "=" if exact else "\\approx"


def worked_iterations(A, x0, eps=EPS, n_iter=2):
    """LaTeX-розпис перших n_iter ітерацій кожного методу (обчислення ті самі,
    що й у функціях методів; числа у тексті округлені)."""
    mat = "\\begin{pmatrix}" + " \\\\ ".join(
        " & ".join(f"{v:.0f}" for v in row) for row in A) + "\\end{pmatrix}"
    out = {}

    def check(k, lam, lam_prev):
        d = abs(lam - lam_prev)
        sign = "\\leqslant" if d <= eps else ">"
        tail = "умова припинення виконується." if d <= eps else "продовжуємо ітерації."
        return (f"Перевіримо умову припинення: $|\\lambda_1^{{{k}}}-\\lambda_1^{{{k - 1}}}|"
                f"=|{num(lam, 4)}-{num(lam_prev, 4)}|\\approx{sci(d, 4)}{sign}\\varepsilon$, "
                f"{tail}")

    # Метод скалярних добутків
    parts, x, lam_prev = [], x0.copy(), None
    for k in range(1, n_iter + 1):
        x_new = A @ x
        num_, den = np.dot(x_new, x), np.dot(x, x)
        lam = num_ / den
        parts.append(f"\\textbf{{Ітерація {k}.}}\n\\[ \\vec x^{{{k}}}=A\\vec x^{{{k - 1}}}="
                     f"{mat}{col(x)}={col(x_new)}; \\]")
        if k == 1:
            parts.append(f"\\[ \\lambda_1^{{{k}}}=\\frac{{(\\vec x^{{{k}}},\\vec x^{{{k - 1}}})}}"
                         f"{{(\\vec x^{{{k - 1}}},\\vec x^{{{k - 1}}})}}=\\frac{{{dot_expr(x_new, x)}}}"
                         f"{{{dot_expr(x, x)}}}=\\frac{{{fmt(num_)}}}{{{fmt(den)}}}={num(lam, 4)}. \\]")
        else:
            parts.append(f"\\[ (\\vec x^{{{k}}},\\vec x^{{{k - 1}}})={dot_expr(x_new, x)}={fmt(num_)}, \\]"
                         f"\\[ (\\vec x^{{{k - 1}}},\\vec x^{{{k - 1}}})={dot_expr(x, x)}={fmt(den)}, \\]"
                         f"\\[ \\lambda_1^{{{k}}}=\\frac{{{fmt(num_)}}}{{{fmt(den)}}}\\approx{num(lam, 4)}. \\]")
            parts.append(check(k, lam, lam_prev))
        x, lam_prev = x_new, lam
    out["ScalWork"] = "\n\n".join(parts)

    # Нормалізований метод скалярних добутків
    parts, e, lam_prev = [], x0.copy(), None
    for k in range(1, n_iter + 1):
        x_new = A @ e
        num_, den = np.dot(x_new, e), np.dot(e, e)
        lam = num_ / den
        nrm = np.linalg.norm(x_new)
        e_new = x_new / nrm
        prev = "\\vec x^{0}" if k == 1 else f"\\vec e^{{{k - 1}}}"
        parts.append(f"\\textbf{{Ітерація {k}.}}\n\\[ \\vec x^{{{k}}}=A{prev}="
                     f"{mat}{col(e)}{rel(x_new)}{col(x_new)}; \\]")
        parts.append(f"\\[ \\lambda_1^{{{k}}}=\\frac{{(\\vec x^{{{k}}},{prev})}}{{({prev},{prev})}}"
                     f"{rel(num_, den)}\\frac{{{fmt(num_)}}}"
                     f"{{{fmt(den)}}}{rel(lam)}{num(lam, 4)}. \\]")
        if k > 1:
            parts.append(check(k, lam, lam_prev))
        parts.append(f"Нормуємо:\n\\[ \\norm{{\\vec x^{{{k}}}}}_2=\\sqrt{{{' + '.join(fmt(c * c, 4) for c in x_new)}}}"
                     f"\\approx{num(nrm, 4)}, \\]\n\\[ \\vec e^{{{k}}}=\\frac{{\\vec x^{{{k}}}}}"
                     f"{{\\norm{{\\vec x^{{{k}}}}}_2}}\\approx{col(e_new)}. \\]")
        e, lam_prev = e_new, lam
    out["NormWork"] = "\n\n".join(parts)

    # Степеневий метод
    parts, e, lam_prev = [], x0.copy(), None
    for k in range(1, n_iter + 1):
        x_new = A @ e
        m = int(np.argmax(np.abs(e)))
        lam = x_new[m] / e[m]
        nrm = np.max(np.abs(x_new))
        e_new = x_new / nrm
        prev = "\\vec x^{0}" if k == 1 else f"\\vec e^{{{k - 1}}}"
        prev_m = f"x^{{0}}_{{{m + 1}}}" if k == 1 else f"e^{{{k - 1}}}_{{{m + 1}}}"
        parts.append(f"\\textbf{{Ітерація {k}.}}\n\\[ \\vec x^{{{k}}}=A{prev}="
                     f"{mat}{col(e)}{rel(x_new)}{col(x_new)}. \\]")
        if np.sum(np.abs(e) == np.abs(e[m])) > 1:
            choice = f"Найбільших за модулем компонент у ${prev}$ кілька, беремо першу: $m={m + 1}$, тоді\n"
        else:
            choice = f"Найбільша за модулем компонента ${prev}$ має номер $m={m + 1}$, тому\n"
        parts.append(choice +
                     f"\\[ \\lambda_1^{{{k}}}=\\frac{{x^{{{k}}}_{{{m + 1}}}}}{{{prev_m}}}"
                     f"{rel(x_new[m], e[m])}\\frac{{{fmt(x_new[m])}}}{{{fmt(e[m])}}}{rel(lam)}{num(lam, 4)}. \\]")
        if k > 1:
            parts.append(check(k, lam, lam_prev))
        parts.append(f"Нормуємо: $\\norm{{\\vec x^{{{k}}}}}_\\infty=\\max_i|x^{{{k}}}_i|{rel(nrm)}{fmt(nrm)}$,\n"
                     f"\\[ \\vec e^{{{k}}}=\\frac{{\\vec x^{{{k}}}}}{{\\norm{{\\vec x^{{{k}}}}}_\\infty}}"
                     f"\\approx{col(e_new)}. \\]")
        e, lam_prev = e_new, lam
    out["PowWork"] = "\n\n".join(parts)
    return out


def write_tex(path, seed, A, minors, eig, x0, results):
    lines = ["% Згенеровано lab3.py -- не редагувати вручну"]

    def w(name, value):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    w("UserSeed", seed)
    w("EpsVal", "10^{-4}")
    w("MatA", "\\begin{pmatrix}" + " \\\\ ".join(
        " & ".join(f"{v:.0f}" for v in row) for row in A) + "\\end{pmatrix}")
    w("XZero", "(" + ";\\,".join(f"{v:.0f}" for v in x0) + ")^T")
    w("Minors", ",\\quad ".join(f"\\Delta_{i}={m:.0f}" for i, m in enumerate(minors, 1)))
    w("DetA", f"{minors[-1]:.0f}")
    rows = []
    for i in range(len(A)):
        off = sum(abs(A[i][j]) for j in range(len(A)) if j != i)
        rows.append(f"{i + 1} & {A[i][i]:.0f} & {off:.0f} & ${A[i][i]:.0f} > {off:.0f}$ \\\\")
    w("DominanceRows", "\n".join(rows))
    w("EigList", ";\\allowbreak\\ ".join(num(v, 7) for v in eig))
    w("LamOne", num(eig[0], 7))
    w("LamTwo", num(eig[1], 7))

    names = {"scal": "Scal", "norm": "Norm", "pow": "Pow"}
    for key, (lam, hist) in results.items():
        p = names[key]
        rows = []
        for k, v, l, d, *m in hist:
            comps = " & ".join(f"${big(c)}$" if key == "scal" else f"${num(c, 5)}$" for c in v)
            ds = "---" if d is None else f"${sci(d)}$"
            mcol = f" & {m[0]}" if m else ""
            rows.append(f"{k}{mcol} & {comps} & ${num(l, 7)}$ & {ds} \\\\")
        w(p + "Rows", "\n".join(rows))
        w(p + "Lam", num(lam, 7))
        w(p + "It", len(hist))
        w(p + "Err", sci(abs(lam - eig[0])))
    for name, text in worked_iterations(A, x0).items():
        w(name, text)
    if results["pow"][1][-1][0] > results["norm"][1][-1][0]:
        w("FasterText", "Методи скалярних добутків досягли заданої точності "
          "за меншу кількість ітерацій, ніж степеневий метод.")
    elif results["pow"][1][-1][0] < results["norm"][1][-1][0]:
        w("FasterText", "Степеневий метод досяг заданої точності за меншу "
          "кількість ітерацій, ніж методи скалярних добутків.")
    else:
        w("FasterText", "Усі методи досягли заданої точності за однакову кількість ітерацій.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ЛР3, варіант 1: власні значення")
    ap.add_argument("--seed", type=int, default=SEED, help="зерно генератора матриці")
    args = ap.parse_args()

    np.set_printoptions(precision=6, suppress=True)
    A = generate_matrix(seed=args.seed)
    x0 = np.ones(N)

    minors = [np.linalg.det(A[:k, :k]) for k in range(1, N + 1)]
    eig = np.real(np.linalg.eigvals(A))
    eig = eig[np.argsort(-np.abs(eig))]
    print(f"seed = {args.seed}")
    print("A =\n", A.astype(int))
    print("Симетрична:", np.array_equal(A, A.T))
    print("Кутові мінори:", [round(m) for m in minors])
    print("Додатно визначена (критерій Сильвестра):", all(m > 0 for m in minors))
    print("Власні значення (numpy, за спаданням модуля):", eig)
    print("|l1| > |l2|:", abs(eig[0]) > abs(eig[1]))

    results = {
        "scal": scalar_product(A, x0),
        "norm": normalized_scalar_product(A, x0),
        "pow": power_method(A, x0),
    }
    titles = {"scal": "Метод скалярних добутків",
              "norm": "Нормалізований метод скалярних добутків",
              "pow": "Степеневий метод"}
    for key, (lam, hist) in results.items():
        print_history(titles[key], hist, eig[0])

    write_tex(TEX_FILE, args.seed, A, minors, eig, x0, results)
    print(f"\nДані для звіту записано у {TEX_FILE}")


if __name__ == "__main__":
    main()
