import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cpsplines.psplines.bspline_basis import BsplineBasis
from cpsplines.psplines.penalty_matrix import PenaltyMatrix
from cpsplines.utils.gcv import GCV
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from sklearn.model_selection import LeaveOneOut, LeavePOut
from statsmodels.genmod.families.family import Gaussian

# =============================
# Modelo de Nelson-Siegel
# =============================


def nelson_siegel_fit(T_data, y_data):
    def nelson_siegel_regressors(T, tau):
        term1 = (1 - np.exp(-T / tau)) / (T / tau)
        term2 = term1 - np.exp(-T / tau)
        return np.column_stack((np.ones_like(T), term1, term2))

    def fit_coef_MCO(T, y, tau):
        X = nelson_siegel_regressors(T, tau)
        beta_opt = np.linalg.inv(X.T @ X) @ (X.T @ y)
        return beta_opt

    def loss_function(tau, T, y):
        beta = fit_coef_MCO(T, y, tau)
        y_pred = nelson_siegel_regressors(T, tau) @ beta
        mse = np.mean((y - y_pred) ** 2)
        return mse

    # Búsqueda del mejor tau
    T_grid = np.arange(1, 250, 1)
    best_tau = min(T_grid, key=lambda tau: loss_function(tau, T_data, y_data))

    # Estimación de coeficientes beta
    beta_opt = fit_coef_MCO(T_data, y_data, best_tau)

    info = {
        "beta0": round(float(beta_opt[0]), 4),
        "beta1": round(float(beta_opt[1]), 4),
        "beta2": round(float(beta_opt[2]), 4),
        "tau": round(float(best_tau), 4),
    }

    def predict(T_new):
        regressors = nelson_siegel_regressors(T_new, best_tau)
        return regressors @ beta_opt

    return lambda T_train, T_new: predict(T_new), info


# =================================
# Modelo de Nelson-Siegel-Svensson
# =================================


def nelson_siegel_svensson_fit(T_data, y_data):
    def nelson_siegel_svensson_regressors(T, tau, tau2):
        term1 = (1 - np.exp(-T / tau)) / (T / tau)
        term2 = term1 - np.exp(-T / tau)
        term3 = ((1 - np.exp(-T / tau2)) / (T / tau2)) - np.exp(-T / tau2)
        return np.column_stack((np.ones_like(T), term1, term2, term3))

    def fit_coef_MCO(T, y, tau1, tau2):
        X = nelson_siegel_svensson_regressors(T, tau1, tau2)
        beta_opt = np.linalg.inv(X.T @ X) @ (X.T @ y)
        return beta_opt

    def loss_function(tau1, tau2, T, y):
        beta = fit_coef_MCO(T, y, tau1, tau2)
        y_pred = nelson_siegel_svensson_regressors(T, tau1, tau2) @ beta
        mse = np.mean((y - y_pred) ** 2)
        return mse

    # Rango de busqueda para tau1 y tau2
    tau1_grid = np.arange(1, 5, 0.5)
    tau2_grid = np.arange(5, 20, 0.5)

    best_tau1, best_tau2 = min(
        [(tau1, tau2) for tau1 in tau1_grid for tau2 in tau2_grid],
        key=lambda t: loss_function(t[0], t[1], T_data, y_data),
    )

    beta_opt = fit_coef_MCO(T_data, y_data, best_tau1, best_tau2)

    info = {
        "beta0": round(float(beta_opt[0]), 4),
        "beta1": round(float(beta_opt[1]), 4),
        "beta2": round(float(beta_opt[2]), 4),
        "beta3": round(float(beta_opt[3]), 4),
        "tau1": round(float(best_tau1), 4),
        "tau2": round(float(best_tau2), 4),
    }

    def predict(T_new):
        regressors = nelson_siegel_svensson_regressors(T_new, best_tau1, best_tau2)
        return regressors @ beta_opt

    return lambda T_train, T_new: predict(T_new), info


# =================================
# Modelo de Tension Splines
# =================================


def tension_spline_fit(x_data, y_data):
    def build_spline(x_data, y_data, tau):
        n = len(x_data) - 1
        h = np.zeros(n)
        alpha = np.zeros(n)
        beta = np.zeros(n)
        w = np.zeros(n)

        for i in range(n):
            h[i] = x_data[i + 1] - x_data[i]
            alpha[i] = (1 / h[i]) - (tau / np.sinh(tau * h[i]))
            beta[i] = ((tau * np.cosh(tau * h[i])) / (np.sinh(tau * h[i]))) - (1 / h[i])
            w[i] = (tau**2) * (y_data[i + 1] - y_data[i]) / h[i]

        A = np.zeros((n + 1, n + 1))
        A[0, 0] = 1
        A[n, n] = 1

        for i in range(1, n):
            A[i, i - 1] = alpha[i - 1]
            A[i, i] = beta[i - 1] + beta[i]
            A[i, i + 1] = alpha[i]

        Y = np.zeros((n + 1, 1))
        for i in range(1, n):
            Y[i][0] = w[i] - w[i - 1]

        Z = np.linalg.inv(A) @ Y
        return Z

    def tension_spline(x, x_data, y_data, Z, tau):
        i = np.searchsorted(x_data, x) - 1
        i = np.clip(i, 0, len(x_data) - 2)
        ti = x_data[i]
        ti1 = x_data[i + 1]
        hi = ti1 - ti
        zi = Z[i][0]
        zi1 = Z[i + 1][0]
        yi = y_data[i]
        yi1 = y_data[i + 1]

        term_sinh = zi * np.sinh(tau * (ti1 - x)) + zi1 * np.sinh(tau * (x - ti))
        term_sinh /= tau**2 * np.sinh(tau * hi)

        term_lin1 = (yi - zi / tau**2) * (ti1 - x) / hi
        term_lin2 = (yi1 - zi1 / tau**2) * (x - ti) / hi

        return term_sinh + term_lin1 + term_lin2

    # Rango para buscar mejor tau
    tau_grid = np.linspace(0.1, 5, 100)
    best_mse = np.inf
    best_tau = None

    lpo = LeaveOneOut()

    for tau_try in tau_grid:
        mse_list = []
        for train_idx, test_idx in lpo.split(x_data):
            if 0 in test_idx or (len(x_data) - 1) in test_idx:
                continue

            x_train = x_data[train_idx]
            y_train = y_data[train_idx]
            x_test = x_data[test_idx]
            y_test = y_data[test_idx]

            sort_train = np.argsort(x_train)
            x_train = x_train[sort_train]
            y_train = y_train[sort_train]

            try:
                Z_try = build_spline(x_train, y_train, tau_try)
                y_pred_test = np.array(
                    [
                        tension_spline(x, x_train, y_train, Z_try, tau_try)
                        for x in x_test
                    ]
                )
                mse = np.mean((y_test - y_pred_test) ** 2)
                mse_list.append(mse)
            except:
                continue

        if mse_list:
            mean_mse = np.mean(mse_list)
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_tau = tau_try

    tau_opt = best_tau
    sort_all = np.argsort(x_data)
    x_data_sorted = x_data[sort_all]
    y_data_sorted = y_data[sort_all]

    Z = build_spline(x_data_sorted, y_data_sorted, tau_opt)

    def predict(T_new):
        T_new = np.array(T_new)
        tension_spline_vec = np.vectorize(
            tension_spline, excluded=["x_data", "y_data", "Z", "tau"]
        )
        return tension_spline_vec(
            T_new, x_data=x_data_sorted, y_data=y_data_sorted, Z=Z, tau=tau_opt
        )

    info = {"tau": round(float(tau_opt), 4)}

    return lambda T_train, T_new: predict(T_new), info


# ==========================================
# Modelo monótono convexo
# ==========================================


def curva_forward_suave_fit(T_data, y_data):
    x_data = T_data
    n = len(x_data)
    f_discretas = np.zeros(n)
    f_cont = np.zeros(n)

    # Paso 1: calcular tasas forward discretas
    for i in range(n):
        if i == 0:
            f_discretas[i] = (y_data[i] * x_data[i]) / x_data[i]

        else:
            f_discretas[i] = (y_data[i] * x_data[i] - y_data[i - 1] * x_data[i - 1]) / (
                x_data[i] - x_data[i - 1]
            )

    # Paso 2: calcular tasas forward continuas, que es un promedio ponderado de los valores de f discretas, para similar una suavizacion
    for i in range(1, n - 1):
        term1 = (
            (x_data[i] - x_data[i - 1]) / (x_data[i + 1] - x_data[i - 1])
        ) * f_discretas[i + 1]
        term2 = (
            (x_data[i + 1] - x_data[i]) / (x_data[i + 1] - x_data[i - 1])
        ) * f_discretas[i]
        f_cont[i] = term1 + term2

    f_cont[0] = f_discretas[0] - 0.5 * (f_cont[1] - f_discretas[0])
    f_cont[-1] = f_discretas[-1] - 0.5 * (f_cont[-2] - f_discretas[-1])

    # Paso 3: Interpolación suave forward
    def interpolar_forward_intervalo(i, x_data, f_discretas, f_cont, num_puntos=50):
        g_0 = f_cont[i - 1] - f_discretas[i]
        g_1 = f_cont[i] - f_discretas[i]

        tau_eval = np.linspace(x_data[i - 1], x_data[i], num_puntos)
        var_x = (tau_eval - x_data[i - 1]) / (x_data[i] - x_data[i - 1])

        g_x = g_0 * (1 - 4 * var_x + 3 * var_x**2) + g_1 * (-2 * var_x + 3 * var_x**2)
        f = g_x + f_discretas[i]

        return tau_eval, f

    venc_t = []
    rend_t = []
    for i in range(1, len(x_data)):
        tau_vals, f_vals = interpolar_forward_intervalo(i, x_data, f_discretas, f_cont)
        venc_t.extend(tau_vals)
        rend_t.extend(f_vals)

    venc_t = np.array(venc_t)
    rend_t = np.array(rend_t)

    # Paso 4: Calcular tasas spot desde forward interpolada
    integral_forward = cumulative_trapezoid(rend_t, venc_t, initial=0)
    spot_rates = np.zeros_like(venc_t)
    spot_rates[1:] = integral_forward[1:] / venc_t[1:]
    spot_rates[0] = rend_t[0]  # para τ ≈ 0

    # Crear interpolador de spot
    from scipy.interpolate import interp1d

    spot_interpolador = interp1d(
        venc_t, spot_rates, kind="linear", fill_value="extrapolate"
    )

    info = {
        "min_spot": round(float(np.min(spot_rates)), 4),
        "max_spot": round(float(np.max(spot_rates)), 4),
        "puntos_forward": len(venc_t),
    }

    # Predict function
    def predict(T_new):
        return spot_interpolador(T_new)

    return lambda T_train, T_new: predict(T_new), info


# =================================
# Modelo de P-Splines
# =================================


def psplines_model(T_data, y_data):
    spline = BsplineBasis(T_data, deg=3, k=10)
    spline.get_matrix_B()
    B = spline.matrixB
    D = PenaltyMatrix(spline).get_diff_matrix()

    lambdas = np.logspace(-2, 2, 10)
    best_gcv = np.inf
    best_theta = None
    best_lambda = None

    for lambda_ in lambdas:

        def obj(theta):
            resid = y_data - B.dot(theta)
            penalty = D.dot(theta)
            return resid.dot(resid) + lambda_ * penalty.dot(penalty)

        res = minimize(fun=obj, x0=np.ones(B.shape[1]))
        theta_hat = res.x

        gcv_val = GCV(
            [lambda_],
            {"y": y_data, "B": [B], "D_mul": [D.T @ D]},
            Gaussian(),
            "gridded",
        )

        if gcv_val < best_gcv:
            best_gcv = gcv_val
            best_theta = theta_hat
            best_lambda = lambda_

    def predict(T_train, T_new):
        spline_train = BsplineBasis(T_train, deg=3, k=10)
        spline_train.get_matrix_B()
        B_new = spline_train.bspline_basis(x=T_new)
        return np.dot(B_new, best_theta)

    info = {"lambda1": best_lambda, "theta": best_theta}
    return lambda T_train, T_new: predict(T_train, T_new), info


# ======================================
# Modelo de P-Splines Doble Penalización
# ======================================


def psplinesDouble_model(T_data, y_data):
    spline = BsplineBasis(T_data, deg=3, k=10)
    spline.get_matrix_B()
    B = spline.matrixB
    D = PenaltyMatrix(spline).get_diff_matrix()

    lambdas = np.logspace(-2, 2, 10)
    best_gcv = np.inf
    best_theta = None
    best_lambda = None
    best_lambda2 = None

    for lambda_ in lambdas:
        for lambda2 in lambdas:

            def obj(theta):
                resid = y_data - B.dot(theta)
                penalty = D.dot(theta)
                return (
                    resid.dot(resid)
                    + lambda_ * penalty.dot(penalty)
                    + lambda2 * np.sum(np.abs(B.dot(theta) - y_data))
                )

            res = minimize(fun=obj, x0=np.ones(B.shape[1]))
            theta_hat = res.x

            gcv_val = GCV(
                [lambda_],
                {"y": y_data, "B": [B], "D_mul": [D.T @ D]},
                Gaussian(),
                "gridded",
            )

            if gcv_val < best_gcv:
                best_gcv = gcv_val
                best_theta = theta_hat
                best_lambda = lambda_
                best_lambda2 = lambda2

    def predict(T_train, T_new):
        spline_train = BsplineBasis(T_train, deg=3, k=10)
        spline_train.get_matrix_B()
        B_new = spline_train.bspline_basis(x=T_new)
        return np.dot(B_new, best_theta)

    info = {"lambda1": best_lambda, "lambda2": best_lambda2, "theta": best_theta}

    return lambda T_train, T_new: predict(T_train, T_new), info
