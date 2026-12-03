"""
LinearRegression, Ridge, dan Lasso dari scikit-learn sebagai pembanding tugas regresi.
"""
from sklearn.linear_model import Lasso, LinearRegression, Ridge


def make_sklearn_linreg(n_samples, penalty=None, alpha=0.0, max_iter=100000, tol=1e-6, fit_intercept=True):
    if penalty is None or alpha == 0:
        return LinearRegression(fit_intercept=fit_intercept)
    if penalty == 'l1':
        return Lasso(alpha=alpha, max_iter=max_iter, tol=tol, precompute=True, fit_intercept=fit_intercept)
    if penalty == 'l2':
        return Ridge(alpha=alpha * n_samples, fit_intercept=fit_intercept)
    raise ValueError("penalty harus None, 'l1', atau 'l2'.")

