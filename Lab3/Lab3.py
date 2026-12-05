import math
import numpy as np
import matplotlib.pyplot as plt


def thomas_algorithm(a, b, c, d):
    """Метод прогонки (алгоритм Томаса, раздел 2.3–2.4) для трёхдиагональной СЛАУ."""
    n = len(d)
    P = np.zeros(n)
    Q = np.zeros(n)
    x = np.zeros(n)

    P[0] = -c[0] / b[0]
    Q[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] + a[i] * P[i - 1]
        P[i] = -c[i] / denom if i < n - 1 else 0.0
        Q[i] = (d[i] - a[i] * Q[i - 1]) / denom

    x[-1] = Q[-1]
    for i in range(n - 2, -1, -1):
        x[i] = P[i] * x[i + 1] + Q[i]
    return x


def gauss_solve(A, b):
    """Метод Гаусса с выбором главного элемента (раздел 2.7–2.8)."""
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)

    for k in range(n - 1):
        max_row = k + np.argmax(np.abs(A[k:, k]))
        if max_row != k:
            A[[k, max_row]] = A[[max_row, k]]
            b[[k, max_row]] = b[[max_row, k]]

        for i in range(k + 1, n):
            factor = -A[i, k] / A[k, k]
            A[i, k:] += factor * A[k, k:]
            b[i] += factor * b[k]

    x = np.zeros(n)
    for k in range(n - 1, -1, -1):
        x[k] = (b[k] - np.dot(A[k, k + 1:], x[k + 1:])) / A[k, k]
    return x


def task_3_1():
    print("=" * 75)
    print("ЗАДАНИЕ 3.1. ИНТЕРПОЛЯЦИОННЫЕ МНОГОЧЛЕНЫ ЛАГРАНЖА И НЬЮТОНА")
    print("=" * 75)

    def f(x):
        return math.exp(x) + x

    X_star = -0.5
    y_exact = f(X_star)

    cases = {
        "а": [-2.0, -1.0, 0.0, 1.0],
        "б": [-2.0, -1.0, 0.2, 1.0],
    }

    for label, X in cases.items():
        n = len(X)
        Y = [f(xi) for xi in X]
        print(f"\n--- Пункт {label}) Узлы X_i = {X}, X* = {X_star} ---")

        L_val = 0.0
        lagrange_terms = []
        print("Таблица для многочлена Лагранжа:")
        print(f"{'i':<3} {'x_i':<8} {'f_i':<12} {'w_4\'(x_i)':<12} {'f_i/w_4\'(x_i)':<15} {'X* - x_i':<10}")
        for i in range(n):
            w_prime = 1.0
            basis = 1.0
            factors_str = []
            for j in range(n):
                if i != j:
                    w_prime *= (X[i] - X[j])
                    basis *= (X_star - X[j]) / (X[i] - X[j])
                    sign = "-" if X[j] >= 0 else "+"
                    factors_str.append(f"(x {sign} {abs(X[j])})")
            coeff = Y[i] / w_prime
            L_val += Y[i] * basis
            lagrange_terms.append(f"{coeff:+.5f}" + "".join(factors_str))
            print(f"{i:<3} {X[i]:<8.2f} {Y[i]:<12.5f} {w_prime:<12.5f} {coeff:<15.5f} {X_star - X[i]:<10.2f}")

        print("L_3(x) =", " ".join(lagrange_terms))

        dd = np.zeros((n, n))
        dd[:, 0] = Y
        for j in range(1, n):
            for i in range(n - j):
                dd[i, j] = (dd[i + 1, j - 1] - dd[i, j - 1]) / (X[i + j] - X[i])

        print("\nТаблица разделённых разностей:")
        header = f"{'i':<3} {'x_i':<8} {'f(x_i)':<12} {'1-й пор.':<12} {'2-й пор.':<12} {'3-й пор.':<12}"
        print(header)
        for i in range(n):
            row_str = f"{i:<3} {X[i]:<8.2f} "
            for j in range(n - i):
                row_str += f"{dd[i, j]:<12.5f} "
            print(row_str)

        P_val = dd[0, 0]
        prod = 1.0
        newton_terms = [f"{dd[0, 0]:.5f}"]
        factors_str = []
        for j in range(1, n):
            prod *= (X_star - X[j - 1])
            P_val += dd[0, j] * prod
            sign = "-" if X[j - 1] >= 0 else "+"
            factors_str.append(f"(x {sign} {abs(X[j - 1])})")
            newton_terms.append(f"{dd[0, j]:+.5f}" + "".join(factors_str))

        print("P_3(x) =", " ".join(newton_terms))
        print(f"\nТочное значение y({X_star})   = {y_exact:.6f}")
        print(f"Лагранж L_3({X_star})       = {L_val:.6f}, погрешность = {abs(y_exact - L_val):.6f}")
        print(f"Ньютон  P_3({X_star})       = {P_val:.6f}, погрешность = {abs(y_exact - P_val):.6f}")

def task_3_2():
    print("\n" + "=" * 75)
    print("ЗАДАНИЕ 3.2. КУБИЧЕСКИЙ СПЛАЙН С НУЛЕВОЙ КРИВИЗНОЙ НА КОНЦАХ")
    print("=" * 75)

    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    f = np.array([-1.8647, -0.63212, 1.0, 3.7183, 9.3891])
    X_star = -0.5

    n = len(x) - 1  
    h = np.diff(x)  
    m = n - 1 
    diag_a = np.zeros(m)
    diag_b = np.zeros(m)
    diag_c = np.zeros(m)
    rhs = np.zeros(m)

    for k in range(m):
        i = k + 1 
        diag_a[k] = h[i - 1] if k > 0 else 0.0
        diag_b[k] = 2.0 * (h[i - 1] + h[i])
        diag_c[k] = h[i] if k < m - 1 else 0.0
        rhs[k] = 3.0 * ((f[i + 1] - f[i]) / h[i] - (f[i] - f[i - 1]) / h[i - 1])

    c_inner = thomas_algorithm(diag_a, diag_b, diag_c, rhs)

    c = np.zeros(n)
    c[1:] = c_inner

    a = np.zeros(n)
    b = np.zeros(n)
    d = np.zeros(n)

    for i in range(n):
        a[i] = f[i]
        if i < n - 1:
            b[i] = (f[i + 1] - f[i]) / h[i] - (1.0 / 3.0) * h[i] * (c[i + 1] + 2.0 * c[i])
            d[i] = (c[i + 1] - c[i]) / (3.0 * h[i])
        else:
            b[i] = (f[i + 1] - f[i]) / h[i] - (2.0 / 3.0) * h[i] * c[i]
            d[i] = -c[i] / (3.0 * h[i])

    print(f"{'i':<3} {'[x_{i-1}, x_i]':<15} {'a_i':<12} {'b_i':<12} {'c_i':<12} {'d_i':<12}")
    for i in range(n):
        interval = f"[{x[i]:.1f}, {x[i+1]:.1f}]"
        print(f"{i+1:<3} {interval:<15} {a[i]:<12.5f} {b[i]:<12.5f} {c[i]:<12.5f} {d[i]:<12.5f}")

    idx = np.searchsorted(x, X_star) - 1
    dx = X_star - x[idx]
    S_val = a[idx] + b[idx] * dx + c[idx] * (dx ** 2) + d[idx] * (dx ** 3)
    print(f"\nТочка X* = {X_star} принадлежит отрезку [{x[idx]:.1f}, {x[idx+1]:.1f}] (i = {idx + 1}).")
    print(f"Значение кубического сплайна S({X_star}) = {S_val:.5f}")


def task_3_3():
    print("\n" + "=" * 75)
    print("ЗАДАНИЕ 3.3. МЕТОД НАИМЕНЬШИХ КВАДРАТОВ (МНК)")
    print("=" * 75)

    x = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
    y = np.array([-2.9502, -1.8647, -0.63212, 1.0, 3.7183, 9.3891])

    def fit_mnk(deg):
        size = deg + 1
        A = np.zeros((size, size))
        B = np.zeros(size)
        for k in range(size):
            for i in range(size):
                A[k, i] = np.sum(x ** (k + i))
            B[k] = np.sum(y * (x ** k))
        coeffs = gauss_solve(A, B)
        return A, B, coeffs

    def eval_poly(coeffs, x_val):
        res = np.zeros_like(x_val, dtype=float)
        for i, c in enumerate(coeffs):
            res += c * (x_val ** i)
        return res

    A1, B1, c1 = fit_mnk(1)
    y_pred1 = eval_poly(c1, x)
    err1 = np.sum((y_pred1 - y) ** 2)

    print("\nа) Приближающий многочлен 1-й степени:")
    print(f"Нормальная система:\n{A1[0,0]:.1f}*a0 + {A1[0,1]:.1f}*a1 = {B1[0]:.4f}")
    print(f"{A1[1,0]:.1f}*a0 + {A1[1,1]:.1f}*a1 = {B1[1]:.4f}")
    print(f"F_1(x) = {c1[0]:.4f} + ({c1[1]:.4f}) * x")
    print(f"Сумма квадратов ошибок Ф_1 = {err1:.4f}")

    A2, B2, c2 = fit_mnk(2)
    y_pred2 = eval_poly(c2, x)
    err2 = np.sum((y_pred2 - y) ** 2)

    print("\nб) Приближающий многочлен 2-й степени:")
    print(f"F_2(x) = {c2[0]:.4f} + ({c2[1]:.4f}) * x + ({c2[2]:.4f}) * x^2")
    print(f"Сумма квадратов ошибок Ф_2 = {err2:.4f}")

    print("\nТаблица значений в узлах:")
    print(f"{'i':<3} {'x_i':<8} {'y_i':<12} {'F_1(x_i)':<12} {'F_2(x_i)':<12}")
    for i in range(len(x)):
        print(f"{i:<3} {x[i]:<8.1f} {y[i]:<12.5f} {y_pred1[i]:<12.4f} {y_pred2[i]:<12.4f}")

    x_dense = np.linspace(x.min() - 0.2, x.max() + 0.2, 300)
    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, color="black", zorder=5, label="Табличные данные (x_i, y_i)")
    plt.plot(x_dense, eval_poly(c1, x_dense), "-", linewidth=2,
             label=f"F_1(x) = {c1[0]:.4f} + {c1[1]:.4f}x (Ф = {err1:.4f})")
    plt.plot(x_dense, eval_poly(c2, x_dense), "--", linewidth=2,
             label=f"F_2(x) = {c2[0]:.4f} + {c2[1]:.4f}x + {c2[2]:.4f}x² (Ф = {err2:.4f})")

    plt.title("Аппроксимация табличной функции методом наименьших квадратов (Вариант 17)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()


def task_3_4():
    print("\n" + "=" * 75)
    print("ЗАДАНИЕ 3.4. ЧИСЛЕННОЕ ДИФФЕРЕНЦИРОВАНИЕ")
    print("=" * 75)

    x = np.array([-0.2, 0.0, 0.2, 0.4, 0.6])
    y = np.array([-0.40136, 0.0, 0.40136, 0.81152, 1.2435])
    X_star = 0.2

    i = 1 

    dy_left = (y[i + 1] - y[i]) / (x[i + 1] - x[i])

    dy_right = (y[i + 2] - y[i + 1]) / (x[i + 2] - x[i + 1])

    dy_2nd = dy_left + ((dy_right - dy_left) / (x[i + 2] - x[i])) * (2 * X_star - x[i] - x[i + 1])

    d2y = 2.0 * (dy_right - dy_left) / (x[i + 2] - x[i])

    print(f"Точка X* = {X_star} (узел x_2)")
    print(f"Левосторонняя 1-я производная (1-й порядок точности):  y'({X_star}) = {dy_left:.5f}")
    print(f"Правосторонняя 1-я производная (1-й порядок точности): y'({X_star}) = {dy_right:.5f}")
    print(f"Первая производная (2-й порядок точности, ф-ла 3.20):  y'({X_star}) = {dy_2nd:.5f}")
    print(f"Вторая производная (ф-ла 3.21):                        y''({X_star}) = {d2y:.5f}")


def task_3_5():
    print("\n" + "=" * 75)
    print("ЗАДАНИЕ 3.5. ЧИСЛЕННОЕ ИНТЕГРИРОВАНИЕ И МЕТОД РУНГЕ-РОМБЕРГА")
    print("=" * 75)

    def f(x):
        return 1.0 / (256.0 - x ** 4)

    X0, Xk = -2.0, 2.0
    h1, h2 = 1.0, 0.5

    def antiderivative(x):
        return (1.0 / 256.0) * math.log(abs((4.0 + x) / (4.0 - x))) + (1.0 / 128.0) * math.atan(x / 4.0)

    F_exact = antiderivative(Xk) - antiderivative(X0)

    def integrate_all(h):
        N = int(round((Xk - X0) / h))
        xs = np.linspace(X0, Xk, N + 1)
        ys = np.array([f(xi) for xi in xs])

        mids = (xs[:-1] + xs[1:]) / 2.0
        F_rect = h * sum(f(xm) for xm in mids)

        F_trap = h * (0.5 * ys[0] + np.sum(ys[1:-1]) + 0.5 * ys[-1])

        F_simp = (h / 3.0) * (ys[0] + 4.0 * np.sum(ys[1:-1:2]) + 2.0 * np.sum(ys[2:-2:2]) + ys[-1])

        return xs, ys, F_rect, F_trap, F_simp

    xs1, ys1, r1, t1, s1 = integrate_all(h1)
    xs2, ys2, r2, t2, s2 = integrate_all(h2)

    print(f"\nШаг h_1 = {h1}: узлы x = {xs1}")
    print(f"Прямоугольники: {r1:.8f} | Трапеции: {t1:.8f} | Симпсон: {s1:.8f}")

    print(f"\nШаг h_2 = {h2}: узлы x = {xs2}")
    print(f"Прямоугольники: {r2:.8f} | Трапеции: {t2:.8f} | Симпсон: {s2:.8f}")

    k = h1 / h2
    err_runge_rect = abs(r2 - r1) / (k ** 2 - 1)
    F_rr_rect = r2 + (r2 - r1) / (k ** 2 - 1)

    err_runge_trap = abs(t2 - t1) / (k ** 2 - 1)
    F_rr_trap = t2 + (t2 - t1) / (k ** 2 - 1)

    err_runge_simp = abs(s2 - s1) / (k ** 4 - 1)
    F_rr_simp = s2 + (s2 - s1) / (k ** 4 - 1)

    print(f"\nТочное значение интеграла F = {F_exact:.8f}")
    print("-" * 75)
    print(f"{'Метод':<18} {'Уточнённое F_RR':<18} {'Погрешн. Рунге':<18} {'Абс. погрешн. (от точн.)'}")
    print("-" * 75)
    print(f"{'Прямоугольников':<18} {F_rr_rect:<18.8f} {err_runge_rect:<18.8f} {abs(F_exact - F_rr_rect):.8f}")
    print(f"{'Трапеций':<18} {F_rr_trap:<18.8f} {err_runge_trap:<18.8f} {abs(F_exact - F_rr_trap):.8f}")
    print(f"{'Симпсона':<18} {F_rr_simp:<18.8f} {err_runge_simp:<18.8f} {abs(F_exact - F_rr_simp):.8f}")


if __name__ == "__main__":
    task_3_1()
    task_3_2()
    task_3_3()
    task_3_4()
    task_3_5()