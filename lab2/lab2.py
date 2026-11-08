"""
Лабораторна робота №2, варіант 5.
Розв'язання СЛАР Ax = b методами:
  1) Гауса з вибором головного елемента по всій матриці;
  2) прогонки;
  3) Якобі (точність eps задає користувач).
"""
import argparse
import math
import random

import numpy as np

N = 5
LIMIT = 100          # |a_ij| < LIMIT


# ---------------------------------------------------------------------------
# Генерація системи
# ---------------------------------------------------------------------------
def generate_system(n=N, seed=5):
    """Тридіагональна матриця з цілими |a_ij| < 100 і строгою діагональною
    перевагою: |a_ii| > |a_{i,i-1}| + |a_{i,i+1}|.

    Така матриця одночасно задовольняє:
      * умову застосовності прогонки (тридіагональність, a_i, b_i != 0);
      * достатню умову стійкості прогонки (|c_i| >= |a_i| + |b_i|, хоча б одна строга);
      * достатню умову збіжності методу Якобі (діагональна перевага);
      * det A != 0 (теорема Леві-Деспланка), тож метод Гауса теж застосовний.
    Праву частину будуємо як b = A x*, де x* -- цілий вектор, щоб знати
    точний розв'язок і порахувати фактичну похибку кожного методу.
    """
    rng = random.Random(seed)

    def nz(lo, hi):
        while True:
            v = rng.randint(lo, hi)
            if v != 0:
                return v

    while True:
        A = [[0] * n for _ in range(n)]
        for i in range(n):
            if i > 0:
                A[i][i - 1] = nz(-40, 40)
            if i < n - 1:
                A[i][i + 1] = nz(-40, 40)
            off = sum(abs(A[i][j]) for j in range(n) if j != i)
            d = rng.randint(off + 1, LIMIT - 1)          # строга перевага
            A[i][i] = d * rng.choice((-1, 1))
        x_star = [nz(-5, 5) for _ in range(n)]
        b = [sum(A[i][j] * x_star[j] for j in range(n)) for i in range(n)]
        if all(abs(v) < LIMIT for row in A for v in row):
            return np.array(A, dtype=float), np.array(b, dtype=float), np.array(x_star, dtype=float)


# ---------------------------------------------------------------------------
# Перевірка умов
# ---------------------------------------------------------------------------
def is_tridiagonal(A):
    n = len(A)
    return all(A[i][j] == 0 for i in range(n) for j in range(n) if abs(i - j) > 1)


def to_sweep_coeffs(A, b):
    """Перехід до позначень конспекту:
       a_i y_{i-1} - c_i y_i + b_i y_{i+1} = -f_i,  i = 0..n."""
    n = len(A)
    a = [0.0] + [A[i][i - 1] for i in range(1, n)]
    c = [-A[i][i] for i in range(n)]
    bb = [A[i][i + 1] for i in range(n - 1)] + [0.0]
    f = [-v for v in b]
    return a, c, bb, f


def sweep_stability(A):
    """|c_i| >= |a_i| + |b_i| для всіх i та строга нерівність хоча б для одного i."""
    n = len(A)
    rows = []
    for i in range(n):
        ci = abs(A[i][i])
        s = (abs(A[i][i - 1]) if i > 0 else 0) + (abs(A[i][i + 1]) if i < n - 1 else 0)
        rows.append((ci, s))
    ok = all(ci >= s for ci, s in rows) and any(ci > s for ci, s in rows)
    return ok, rows


def jacobi_dominance(A):
    """|a_ii| >= sum_{j != i} |a_ij| для всіх i."""
    n = len(A)
    rows = [(abs(A[i][i]), sum(abs(A[i][j]) for j in range(n) if j != i)) for i in range(n)]
    return all(d >= s for d, s in rows), rows


# ---------------------------------------------------------------------------
# 1. Метод Гауса з вибором головного елемента по всій матриці
# ---------------------------------------------------------------------------
def gauss_full_pivot(A, b, log=None):
    """Прямий хід: на k-му кроці шукаємо max|a_ij|, i,j >= k, переставляємо
    рядки k <-> l та стовпці k <-> m (зі стовпцями переставляються і номери
    змінних), ділимо k-й рядок на ведучий елемент (m_kk = 1/ã_kk) і
    виключаємо x_k з нижніх рядків (m_ik = -ã_ik/ã_kk).
    Зворотний хід: x_n = a_{n,n+1}, x_i = a_{i,n+1} - sum_{j>i} a_ij x_j.
    det A = (-1)^p * ã_11 * ã_22 * ... * ã_nn, p -- кількість перестановок."""
    n = len(A)
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    perm = list(range(n))          # perm[k] -- номер змінної, що стоїть у k-му стовпці
    p = 0
    pivots = []
    for k in range(n):
        sub = np.abs(M[k:, k:n])
        l, m = np.unravel_index(np.argmax(sub), sub.shape)
        l += k
        m += k
        pivot = M[l, m]
        if abs(pivot) < 1e-14:
            raise ZeroDivisionError("Матриця вироджена")
        if l != k:
            M[[k, l]] = M[[l, k]]
            p += 1
        if m != k:
            M[:, [k, m]] = M[:, [m, k]]
            perm[k], perm[m] = perm[m], perm[k]
            p += 1
        pivots.append(pivot)
        if log is not None:
            log.append({"k": k + 1, "row": l + 1, "col": m + 1, "pivot": pivot,
                        "var": perm[k] + 1, "order": [v + 1 for v in perm]})
        M[k] = M[k] / pivot                       # множення на m_kk
        for i in range(k + 1, n):
            M[i] = M[i] - M[i, k] * M[k]          # множення на m_ik
        if log is not None:
            log[-1]["after"] = M.copy()
    y = np.zeros(n)
    for i in range(n - 1, -1, -1):
        y[i] = M[i, n] - M[i, i + 1:n] @ y[i + 1:n]
    x = np.zeros(n)
    for k in range(n):
        x[perm[k]] = y[k]
    det = (-1) ** p * np.prod(pivots)
    return x, det, p, perm


# ---------------------------------------------------------------------------
# 2. Метод прогонки
# ---------------------------------------------------------------------------
def sweep(A, b):
    """alpha_1 = b_0/c_0, beta_1 = f_0/c_0;
       z_i = c_i - alpha_i a_i, alpha_{i+1} = b_i/z_i, beta_{i+1} = (f_i + a_i beta_i)/z_i;
       y_n = (f_n + a_n beta_n)/z_n, y_i = alpha_{i+1} y_{i+1} + beta_{i+1};
       det A = -c_0 * (-z_1) * ... * (-z_n)."""
    a, c, bb, f = to_sweep_coeffs(A, b)
    n = len(A) - 1
    alpha = [None] * (n + 1)
    beta = [None] * (n + 1)
    z = [None] * (n + 1)
    alpha[1] = bb[0] / c[0]
    beta[1] = f[0] / c[0]
    for i in range(1, n):
        z[i] = c[i] - alpha[i] * a[i]
        alpha[i + 1] = bb[i] / z[i]
        beta[i + 1] = (f[i] + a[i] * beta[i]) / z[i]
    z[n] = c[n] - alpha[n] * a[n]
    y = [0.0] * (n + 1)
    y[n] = (f[n] + a[n] * beta[n]) / z[n]
    for i in range(n - 1, -1, -1):
        y[i] = alpha[i + 1] * y[i + 1] + beta[i + 1]
    det = -c[0]
    for i in range(1, n + 1):
        det *= -z[i]
    return np.array(y), det, alpha, beta, z


# ---------------------------------------------------------------------------
# 3. Метод Якобі
# ---------------------------------------------------------------------------
def jacobi(A, b, eps, x0=None, max_iter=10_000):
    """x_i^{k+1} = -sum_{j<i} a_ij/a_ii x_j^k - sum_{j>i} a_ij/a_ii x_j^k + b_i/a_ii;
       зупинка: ||x^k - x^{k-1}||_inf <= eps."""
    n = len(A)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = [(0, x.copy(), float("nan"))]
    for k in range(1, max_iter + 1):
        x_new = np.empty(n)
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]
        diff = np.max(np.abs(x_new - x))
        x = x_new
        history.append((k, x.copy(), diff))
        if diff <= eps:
            return x, k, history
    raise RuntimeError("Метод Якобі не збігся за max_iter ітерацій")


def jacobi_matrix(A):
    D = np.diag(np.diag(A))
    return -np.linalg.inv(D) @ (A - D)


def jacobi_apriori(A, b, eps, x0=None):
    """Апріорна оцінка з принципу стискаючих відображень:
       ||x^k - x*|| <= q^k/(1-q) ||x^1 - x^0||, q = ||B||_inf < 1
       => k >= ln(eps (1-q) / ||x^1 - x^0||) / ln q."""
    B = jacobi_matrix(A)
    q = np.max(np.sum(np.abs(B), axis=1))
    n = len(A)
    x0 = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    x1 = B @ x0 + b / np.diag(A)
    d = np.max(np.abs(x1 - x0))
    k = math.ceil(math.log(eps * (1 - q) / d) / math.log(q))
    return max(k, 1), q


# ---------------------------------------------------------------------------
def read_eps(cli_eps):
    if cli_eps is not None:
        eps = cli_eps
    else:
        while True:
            try:
                eps = float(input("Введіть бажану точність eps для методу Якобі (0 < eps < 1): ")
                            .replace(",", "."))
            except ValueError:
                print("Некоректне число, спробуйте ще раз.")
                continue
            if 0 < eps < 1:
                break
            print("Точність має бути в межах 0 < eps < 1.")
    if not 0 < eps < 1:
        raise SystemExit("Точність має бути в межах 0 < eps < 1.")
    return eps


def read_seed(cli_seed):
    if cli_seed is not None:
        return cli_seed
    while True:
        raw = input("Введіть seed генератора системи (Enter -- 5): ").strip()
        if not raw:
            return 5
        try:
            return int(raw)
        except ValueError:
            print("Seed має бути цілим числом.")


def fmt_vec(v, d=8):
    return "(" + "; ".join(f"{x:.{d}f}" for x in v) + ")^T"


def main():
    ap = argparse.ArgumentParser(description="ЛР2, варіант 5: Гаус (повний вибір), прогонка, Якобі")
    ap.add_argument("--eps", type=float, default=None, help="точність методу Якобі")
    ap.add_argument("--seed", type=int, default=None, help="зерно генератора системи")
    ap.add_argument("--tex", default=None, help="файл для таблиць звіту (LaTeX)")
    args = ap.parse_args()

    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    args.seed = read_seed(args.seed)
    A, b, x_star = generate_system(seed=args.seed)
    print("Згенерована матриця A:\n", A.astype(int))
    print("Вектор правої частини b:", b.astype(int))
    print("Точний розв'язок x*:", x_star.astype(int))

    tri = is_tridiagonal(A)
    st_ok, st_rows = sweep_stability(A)
    jc_ok, jc_rows = jacobi_dominance(A)
    print(f"\nТридіагональна: {tri}; умова стійкості прогонки: {st_ok}; "
          f"діагональна перевага (Якобі): {jc_ok}")
    for i, (d, s) in enumerate(jc_rows):
        print(f"  рядок {i + 1}: |a_ii| = {d:.0f} {'>' if d > s else '>='} {s:.0f} = sum|a_ij|")
    print(f"det A (numpy) = {np.linalg.det(A):.6f}, cond_inf(A) = {np.linalg.cond(A, np.inf):.6f}")

    # --- Гаус
    log = []
    xg, detg, p, perm = gauss_full_pivot(A, b, log)
    print("\n=== Метод Гауса з вибором головного елемента по всій матриці ===")
    for s in log:
        print(f"Крок {s['k']}: головний елемент {s['pivot']:.6f} у позиції "
              f"({s['row']}, {s['col']}), на k-те місце стає змінна x{s['var']}")
        print(s["after"])
    print("x =", fmt_vec(xg, 10))
    print(f"Кількість перестановок p = {p}, det A = {detg:.6f}")
    print(f"||x - x*||_inf = {np.max(np.abs(xg - x_star)):.3e}, "
          f"||Ax - b||_inf = {np.max(np.abs(A @ xg - b)):.3e}")

    # --- Прогонка
    xs, dets, alpha, beta, z = sweep(A, b)
    print("\n=== Метод прогонки ===")
    for i in range(1, N):
        print(f"alpha_{i} = {alpha[i]: .8f}, beta_{i} = {beta[i]: .8f}, z_{i} = {z[i]: .8f}")
    print(f"max|alpha_i| = {max(abs(v) for v in alpha[1:]):.6f} <= 1, "
          f"min|z_i| = {min(abs(v) for v in z[1:]):.6f} > 1")
    print("x =", fmt_vec(xs, 10))
    print(f"det A = {dets:.6f}")
    print(f"||x - x*||_inf = {np.max(np.abs(xs - x_star)):.3e}, "
          f"||Ax - b||_inf = {np.max(np.abs(A @ xs - b)):.3e}")

    # --- Якобі
    eps = read_eps(args.eps)
    B = jacobi_matrix(A)
    rho = max(abs(np.linalg.eigvals(B)))
    k_ap, q = jacobi_apriori(A, b, eps)
    xj, it, hist = jacobi(A, b, eps)
    print(f"\n=== Метод Якобі, eps = {eps:g} ===")
    print(f"q = ||B||_inf = {q:.6f} < 1, спектральний радіус rho(B) = {rho:.6f} < 1")
    print(f"Апріорна оцінка кількості ітерацій: k >= {k_ap}")
    for k, x, d in hist:
        ds = "" if k == 0 else f"  ||x^k - x^(k-1)|| = {d:.3e}"
        print(f"k = {k:3d}: {fmt_vec(x, 8)}{ds}")
    print(f"Зупинка після {it} ітерацій, x = {fmt_vec(xj, 10)}")
    print(f"||x - x*||_inf = {np.max(np.abs(xj - x_star)):.3e}, "
          f"||Ax - b||_inf = {np.max(np.abs(A @ xj - b)):.3e}")

    if args.tex:
        write_tex(args.tex, A, b, x_star, st_rows, jc_rows, log, xg, detg, p,
                  xs, dets, alpha, beta, z, eps, q, rho, k_ap, xj, it, hist, args.seed)
        print(f"\nТаблиці для звіту збережено у {args.tex}")


# ---------------------------------------------------------------------------
# Експорт результатів у LaTeX
# ---------------------------------------------------------------------------
def num(x, d=6):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return s.replace(".", "{,}")


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.2e}".split("e")
    return f"{m.replace('.', '{,}')}\\cdot 10^{{{int(e)}}}"


def detfmt(x):
    s = f"{round(x):,}".replace(",", "\\,")
    return s


def bmatrix(M, d=None, aug=False, int_small=False):
    rows = []
    for r in M:
        cells = [str(int(v)) if d is None or int_small and abs(v - round(v)) < 1e-12 and abs(v) < 2
                 else num(v, d) for v in r]
        rows.append(" & ".join(cells))
    n = len(M[0])
    if aug:
        spec = "r" * (n - 1) + "|r"
        return "\\left(\\begin{array}{" + spec + "}" + " \\\\ ".join(rows) + "\\end{array}\\right)"
    return "\\begin{pmatrix}" + " \\\\ ".join(rows) + "\\end{pmatrix}"


def write_tex(path, A, b, x_star, st_rows, jc_rows, log, xg, detg, p,
              xs, dets, alpha, beta, z, eps, q, rho, k_ap, xj, it, hist, seed):
    n = len(A)
    L = []
    w = L.append
    w("% Згенеровано lab2.py -- не редагувати вручну")
    w(f"\\newcommand{{\\UserSeed}}{{{seed}}}")
    w(f"\\newcommand{{\\MatA}}{{{bmatrix(A)}}}")
    w(f"\\newcommand{{\\CondA}}{{{num(np.linalg.cond(A, np.inf), 4)}}}")
    w(f"\\newcommand{{\\NormA}}{{{num(np.linalg.norm(A, np.inf), 0).replace('{,}', '')}}}")
    w(f"\\newcommand{{\\NormAinv}}{{{num(np.linalg.norm(np.linalg.inv(A), np.inf), 6)}}}")
    w(f"\\newcommand{{\\VecB}}{{{bmatrix([[v] for v in b])}}}")
    w(f"\\newcommand{{\\VecXstar}}{{{bmatrix([[v] for v in x_star])}}}")
    w(f"\\newcommand{{\\AugAb}}{{{bmatrix(np.hstack([A, b.reshape(-1, 1)]), aug=True)}}}")
    w("\\newcommand{\\SystemAb}{\\begin{cases}" + " \\\\ ".join(
        " ".join(
            (("" if v > 0 and first else ("+" if v > 0 else "-")) + ("" if abs(v) == 1 else str(int(abs(v)))) + f"x_{j + 1}")
            for first, (j, v) in ((idx == 0, t) for idx, t in enumerate([(j, A[i][j]) for j in range(n) if A[i][j] != 0]))
        ) + f" = {int(b[i])};" for i in range(n)) + "\\end{cases}}")

    # таблиця перевірки діагональної переваги / стійкості прогонки
    rows = []
    for i in range(n):
        lo = int(abs(A[i][i - 1])) if i > 0 else 0
        up = int(abs(A[i][i + 1])) if i < n - 1 else 0
        d, s = jc_rows[i]
        rel = ">" if d > s else "\\geqslant"
        rows.append(f"{i + 1} & {int(d)} & {lo} & {up} & ${int(d)} {rel} {int(s)}$ \\\\")
    w("\\newcommand{\\DominanceRows}{" + "\n".join(rows) + "}")

    # кроки Гауса
    steps = []
    for s in log:
        steps.append(
            f"\\textbf{{Крок {s['k']}.}} Серед елементів $a_{{ij}}^{{({s['k'] - 1})}},\\ i,j\\geqslant {s['k']}$ "
            f"найбільший за модулем ${num(s['pivot'], 4)}$ стоїть у рядку {s['row']} та стовпці {s['col']} "
            f"(змінна $x_{{{s['var']}}}$). "
            + ("Переставляємо рядки " + f"{s['k']} і {s['row']}" if s['row'] != s['k'] else "Перестановка рядків не потрібна")
            + ("; переставляємо стовпці " + f"{s['k']} і {s['col']}." if s['col'] != s['k'] else "; перестановка стовпців не потрібна.")
            + " Порядок змінних у стовпцях: $(" + ", ".join(f"x_{{{v}}}" for v in s["order"]) + ")$."
            + " Після нормування ведучого рядка та виключення:\n"
            + f"\\[ A_{{{s['k']}}} = {bmatrix(s['after'], 4, aug=True, int_small=True)} \\]")
    w("\\newcommand{\\GaussSteps}{" + "\n\n".join(steps) + "}")
    w(f"\\newcommand{{\\GaussX}}{{{bmatrix([[v] for v in xg], 10)}}}")
    w(f"\\newcommand{{\\GaussDet}}{{{detfmt(detg)}}}")
    w(f"\\newcommand{{\\GaussP}}{{{p}}}")
    w(f"\\newcommand{{\\GaussPivots}}{{{' \\cdot '.join('(' + num(s['pivot'], 4) + ')' if s['pivot'] < 0 else num(s['pivot'], 4) for s in log)}}}")
    w(f"\\newcommand{{\\GaussErr}}{{{sci(np.max(np.abs(xg - x_star)))}}}")
    w(f"\\newcommand{{\\GaussRes}}{{{sci(np.max(np.abs(A @ xg - b)))}}}")

    # прогонка
    a_, c_, bb_, f_ = to_sweep_coeffs(A, b)
    coef_rows = []
    for i in range(n):
        coef_rows.append(f"{i} & {int(a_[i])} & {int(c_[i])} & {int(bb_[i])} & {int(f_[i])} \\\\")
    w("\\newcommand{\\SweepCoefRows}{" + "\n".join(coef_rows) + "}")
    sw = []
    for i in range(1, n):
        zi = num(z[i], 6)
        sw.append(f"{i} & {num(alpha[i], 6)} & {num(beta[i], 6)} & {zi} \\\\")
    w("\\newcommand{\\SweepRows}{" + "\n".join(sw) + "}")
    w(f"\\newcommand{{\\SweepMaxAlpha}}{{{num(max(abs(v) for v in alpha[1:]), 6)}}}")
    w(f"\\newcommand{{\\SweepMinZ}}{{{num(min(abs(v) for v in z[1:]), 6)}}}")
    w(f"\\newcommand{{\\SweepX}}{{{bmatrix([[v] for v in xs], 10)}}}")
    w(f"\\newcommand{{\\SweepDet}}{{{detfmt(dets)}}}")
    w(f"\\newcommand{{\\SweepErr}}{{{sci(np.max(np.abs(xs - x_star)))}}}")
    w(f"\\newcommand{{\\SweepRes}}{{{sci(np.max(np.abs(A @ xs - b)))}}}")

    # Якобі
    w(f"\\newcommand{{\\JacEps}}{{{sci(eps).replace('1{,}00\\cdot ', '')}}}")
    w(f"\\newcommand{{\\JacQ}}{{{num(q, 6)}}}")
    w(f"\\newcommand{{\\JacRho}}{{{num(rho, 6)}}}")
    w(f"\\newcommand{{\\JacKap}}{{{k_ap}}}")
    w(f"\\newcommand{{\\JacIt}}{{{it}}}")
    w(f"\\newcommand{{\\JacX}}{{{bmatrix([[v] for v in xj], 10)}}}")
    w(f"\\newcommand{{\\JacErr}}{{{sci(np.max(np.abs(xj - x_star)))}}}")
    w(f"\\newcommand{{\\JacRes}}{{{sci(np.max(np.abs(A @ xj - b)))}}}")
    B = jacobi_matrix(A)
    w(f"\\newcommand{{\\JacB}}{{{bmatrix(B, 4)}}}")
    w(f"\\newcommand{{\\JacG}}{{{bmatrix([[v] for v in b / np.diag(A)], 4)}}}")
    hr = []
    for k, x, d in hist:
        ds = "-" if k == 0 else sci(d)
        hr.append(f"{k} & " + " & ".join(num(v, 6) for v in x) + f" & {ds} \\\\")
    w("\\newcommand{\\JacRows}{" + "\n".join(hr) + "}")
    # дані для графіка збіжності (pgfplots)
    w("\\newcommand{\\JacDiffCoords}{" + " ".join(
        f"({k},{d:.6e})" for k, x, d in hist if k > 0) + "}")
    w("\\newcommand{\\JacErrCoords}{" + " ".join(
        f"({k},{np.max(np.abs(x - x_star)):.6e})" for k, x, d in hist) + "}")
    w("\\newcommand{\\JacBoundCoords}{" + " ".join(
        f"({k},{q ** k / (1 - q) * np.max(np.abs(hist[1][1] - hist[0][1])):.6e})" for k, x, d in hist) + "}")
    # ітераційні формули
    form = []
    for i in range(n):
        terms = []
        for j in range(n):
            if j != i and A[i][j] != 0:
                coef = -A[i][j]
                sign = "+" if coef > 0 else "-"
                terms.append(f"{sign} {int(abs(coef))}x_{{{j + 1}}}^{{k}}")
        bi = int(b[i])
        inner = f"{bi} " + " ".join(terms)
        form.append(f"x_{{{i + 1}}}^{{k+1}} &= \\frac{{1}}{{{int(A[i][i])}}}\\left({inner}\\right)")
    w("\\newcommand{\\JacFormulas}{" + " \\\\ ".join(form) + "}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
