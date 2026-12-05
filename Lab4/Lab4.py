import math
from typing import Callable, Tuple
import numpy as np

Vec2 = Tuple[float, float]
SystemRHS = Callable[[float, float, float], Vec2]

def rk4_step(f: SystemRHS, x: float, y: float, dy: float, h: float) -> Vec2:
    k1_0, k1_1 = f(x, y, dy)
    k2_0, k2_1 = f(x + 0.5 * h, y + 0.5 * h * k1_0, dy + 0.5 * h * k1_1)
    k3_0, k3_1 = f(x + 0.5 * h, y + 0.5 * h * k2_0, dy + 0.5 * h * k2_1)
    k4_0, k4_1 = f(x + h, y + h * k3_0, dy + h * k3_1)

    y_next = y + (h / 6.0) * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
    dy_next = dy + (h / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
    return y_next, dy_next

def cauchy_rhs_var17(x: float, y: float, dy: float) -> Vec2:
    return dy, ((x + 1.0) * dy - y) / x


def cauchy_exact_var17(x: np.ndarray) -> np.ndarray:
    return x + 1.0 + np.exp(x)


def euler_method(f: SystemRHS, x0: float, x1: float, y0: float, dy0: float, h: float):
    n = round((x1 - x0) / h)
    step = (x1 - x0) / n

    x = np.linspace(x0, x1, n + 1)
    y = np.zeros(n + 1)
    dy = np.zeros(n + 1)
    y[0], dy[0] = y0, dy0

    for i in range(n):
        k0, k1 = f(x[i], y[i], dy[i])
        y[i + 1] = y[i] + step * k0
        dy[i + 1] = dy[i] + step * k1

    return x, y, dy


def rk4_method(f: SystemRHS, x0: float, x1: float, y0: float, dy0: float, h: float):
    n = round((x1 - x0) / h)
    step = (x1 - x0) / n

    x = np.linspace(x0, x1, n + 1)
    y = np.zeros(n + 1)
    dy = np.zeros(n + 1)
    y[0], dy[0] = y0, dy0

    for i in range(n):
        y[i + 1], dy[i + 1] = rk4_step(f, x[i], y[i], dy[i], step)

    return x, y, dy


def adams4_method(f: SystemRHS, x0: float, x1: float, y0: float, dy0: float, h: float):
    n = round((x1 - x0) / h)
    step = (x1 - x0) / n

    x = np.linspace(x0, x1, n + 1)
    y = np.zeros(n + 1)
    dy = np.zeros(n + 1)
    fn = np.zeros((n + 1, 2))

    y[0], dy[0] = y0, dy0
    fn[0] = f(x[0], y[0], dy[0])

    init_steps = min(3, n)
    for i in range(init_steps):
        y[i + 1], dy[i + 1] = rk4_step(f, x[i], y[i], dy[i], step)
        fn[i + 1] = f(x[i + 1], y[i + 1], dy[i + 1])

    for i in range(3, n):
        y[i + 1] = y[i] + (step / 24.0) * (
            55.0 * fn[i, 0] - 59.0 * fn[i - 1, 0] +
            37.0 * fn[i - 2, 0] - 9.0 * fn[i - 3, 0]
        )
        dy[i + 1] = dy[i] + (step / 24.0) * (
            55.0 * fn[i, 1] - 59.0 * fn[i - 1, 1] +
            37.0 * fn[i - 2, 1] - 9.0 * fn[i - 3, 1]
        )
        fn[i + 1] = f(x[i + 1], y[i + 1], dy[i + 1])

    return x, y, dy


def print_cauchy_report(title: str, solver, order: int,
                        x0: float, x1: float, y0: float, dy0: float, h: float) -> None:
    x_h, y_h, _ = solver(cauchy_rhs_var17, x0, x1, y0, dy0, h)
    _, y_h2, _ = solver(cauchy_rhs_var17, x0, x1, y0, dy0, h / 2.0)

    denom = (2.0 ** order) - 1.0
    y_ex = cauchy_exact_var17(x_h)
    true_err = np.abs(y_h - y_ex)
    rr_err = np.abs(y_h2[::2] - y_h) / denom

    print(f"\n[4.1] {title} (p = {order})")
    print(f"{'x':<8}{'y_h':<15}{'y_exact':<15}{'|y_h - y*|':<15}{'Err_RR':<15}")
    print("-" * 68)
    for xi, yi, yex, te, rre in zip(x_h, y_h, y_ex, true_err, rr_err):
        print(f"{xi:<8.2f}{yi:<15.8f}{yex:<15.8f}{te:<15.3e}{rre:<15.3e}")



def bvp_rhs_var17(x: float, y: float, dy: float) -> Vec2:
    denom = x * x - 1.0
    if abs(denom) < 1e-12:
        denom = -1e-12
    return dy, ((3.0 - x) * dy + y) / denom


def bvp_exact_var17(x: np.ndarray) -> np.ndarray:
    return x - 3.0 + 1.0 / (x + 1.0)


def shooting_method_var17(a: float, b: float, h: float):

    def shoot_backward(mu: float):
        n = round((b - a) / h)
        step = (b - a) / n
        x = np.linspace(b, a, n + 1)
        y = np.zeros(n + 1)
        dy = np.zeros(n + 1)

        y[0] = -1.5
        dy[0] = 0.75

        y[1] = y[0] - step * dy[0] + 0.5 * (step ** 2) * mu
        dy[1] = dy[0] - step * mu

        for i in range(1, n):
            y[i + 1], dy[i + 1] = rk4_step(bvp_rhs_var17, x[i], y[i], dy[i], -step)

        return x[::-1], y[::-1], dy[::-1]

    mu0, mu1 = -1.0, 0.0
    r0 = shoot_backward(mu0)[2][0]
    r1 = shoot_backward(mu1)[2][0]

    for _ in range(50):
        if abs(r1) < 1e-13 or abs(r1 - r0) < 1e-15:
            break
        mu2 = mu1 - r1 * (mu1 - mu0) / (r1 - r0)
        r2 = shoot_backward(mu2)[2][0]
        mu0, r0 = mu1, r1
        mu1, r1 = mu2, r2

    return shoot_backward(mu1)


def solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    n = len(d)
    alpha = np.zeros(n)
    beta = np.zeros(n)
    x = np.zeros(n)

    alpha[0] = -c[0] / b[0]
    beta[0] = d[0] / b[0]

    for i in range(1, n):
        denom = b[i] + a[i] * alpha[i - 1]
        alpha[i] = (-c[i] / denom) if i < n - 1 else 0.0
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denom

    x[n - 1] = beta[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = alpha[i] * x[i + 1] + beta[i]

    return x


def finite_difference_var17(a: float, b: float, h: float):
    n = round((b - a) / h)
    step = (b - a) / n
    x = np.linspace(a, b, n + 1)

    def coefs(xi: float):
        A = xi * xi - 1.0
        B = xi - 3.0
        C = -1.0
        low_c = A / (step ** 2) - B / (2.0 * step)
        diag_c = -2.0 * A / (step ** 2) + C
        up_c = A / (step ** 2) + B / (2.0 * step)
        return low_c, diag_c, up_c

    low = np.zeros(n + 1)
    diag = np.zeros(n + 1)
    up = np.zeros(n + 1)
    rhs = np.zeros(n + 1)

    for i in range(1, n):
        low[i], diag[i], up[i] = coefs(x[i])

    a1, b1, c1 = coefs(x[1])
    diag[0] = -3.0 * c1 + a1
    up[0] = 4.0 * c1 + b1
    rhs[0] = 0.0

    am, bm, cm = coefs(x[n - 1])
    low[n] = -4.0 * am - bm
    diag[n] = (3.0 + 2.0 * step) * am - cm
    rhs[n] = -0.75 * 2.0 * step * am

    y = solve_tridiagonal(low, diag, up, rhs)
    dy = np.zeros(n + 1)
    return x, y, dy


def print_bvp_report(title: str, solver, order: int, a: float, b: float, h: float) -> None:
    x_h, y_h, _ = solver(a, b, h)
    _, y_h2, _ = solver(a, b, h / 2.0)

    denom = (2.0 ** order) - 1.0
    y_ex = bvp_exact_var17(x_h)
    true_err = np.abs(y_h - y_ex)
    rr_err = np.abs(y_h2[::2] - y_h) / denom

    print(f"\n[4.2] {title} (p = {order})")
    print(f"{'x':<8}{'y_h':<15}{'y_exact':<15}{'|y_h - y*|':<15}{'Err_RR':<15}")
    print("-" * 68)
    for xi, yi, yex, te, rre in zip(x_h, y_h, y_ex, true_err, rr_err):
        print(f"{xi:<8.2f}{yi:<15.8f}{yex:<15.8f}{te:<15.3e}{rre:<15.3e}")


def main() -> None:
    raw = input("Введите шаг сетки h (например, 0.1; Enter для h = 0.1): ").strip()
    h = float(raw) if raw and float(raw) > 0 else 0.1

    print("\n==================== ЗАДАНИЕ 4.1 (ВАРИАНТ 17) ====================")
    e_val = math.e
    print_cauchy_report("Метод Эйлера", euler_method, 1, 1.0, 2.0, 2.0 + e_val, 1.0 + e_val, h)
    print_cauchy_report("Метод Рунге-Кутты 4-го порядка", rk4_method, 4, 1.0, 2.0, 2.0 + e_val, 1.0 + e_val, h)
    print_cauchy_report("Метод Адамса 4-го порядка", adams4_method, 4, 1.0, 2.0, 2.0 + e_val, 1.0 + e_val, h)

    print("\n==================== ЗАДАНИЕ 4.2 (ВАРИАНТ 17) ====================")
    print_bvp_report("Метод стрельбы (РК4 + секущие)", shooting_method_var17, 4, 0.0, 1.0, h)
    print_bvp_report("Конечно-разностный метод (прогонка)", finite_difference_var17, 2, 0.0, 1.0, h)


if __name__ == "__main__":
    main()