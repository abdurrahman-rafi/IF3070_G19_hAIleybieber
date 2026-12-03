"""Verifikasi LinearRegression from scratch terhadap scikit-learn.

Jalankan dari root repo:
    python -m pytest src/tests/test_linear_regression.py
"""

import os
import tempfile
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, LinearRegression as SkLinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from src.models.scratch.linear_regression import LinearRegression, mae, r2_score, rmse


def _data(n=400, d=8, noise=10.0, seed=0):
    X, y = make_regression(
        n_samples=n, n_features=d, n_informative=5, noise=noise, random_state=seed
    )
    X = X * np.arange(1, d + 1) + np.arange(d) * 10  # skala dan offset berbeda
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(d)]), pd.Series(y)


def test_ols_gd_and_normal_match_sklearn():
    X, y = _data()
    sk = SkLinearRegression().fit(X, y)
    for solver in ("gd", "normal"):
        m = LinearRegression(solver=solver).fit(X, y)
        assert np.allclose(m.coef_, sk.coef_, atol=1e-4), solver
        assert np.isclose(m.intercept_, sk.intercept_, atol=1e-3), solver
        assert np.allclose(m.predict(X), sk.predict(X), atol=1e-3), solver


def test_ridge_matches_sklearn():
    X, y = _data()
    n = len(X)
    Xs = StandardScaler().fit_transform(X)
    sk_alpha = 50.0
    sk = Ridge(alpha=sk_alpha).fit(Xs, y)
    for solver in ("gd", "normal"):
        m = LinearRegression(penalty="l2", alpha=sk_alpha / n, solver=solver).fit(X, y)
        assert np.allclose(m.coef_std_, sk.coef_, atol=1e-4), solver
        assert np.isclose(m.intercept_std_, sk.intercept_, atol=1e-4), solver


def test_lasso_matches_sklearn_and_is_sparse():
    X, y = _data()
    Xs = StandardScaler().fit_transform(X)
    sk = Lasso(alpha=2.0, max_iter=100000, tol=1e-10).fit(Xs, y)
    m = LinearRegression(penalty="l1", alpha=2.0, max_iter=20000, tol=1e-12).fit(X, y)
    assert np.allclose(m.coef_std_, sk.coef_, atol=1e-3)
    assert np.isclose(m.intercept_std_, sk.intercept_, atol=1e-3)
    assert np.array_equal(m.coef_std_ == 0, sk.coef_ == 0)  # pola sparsity sama


def test_minibatch_converges_close_to_ols():
    X, y = _data()
    sk = SkLinearRegression().fit(X, y)
    m = LinearRegression(batch_size=32, learning_rate=0.01, max_iter=300, random_state=1).fit(X, y)
    assert r2_score(y, m.predict(X)) > r2_score(y, sk.predict(X)) - 1e-3


def test_bias_not_regularized():
    # Target dengan offset besar: intercept tidak boleh ikut mengecil walau alpha besar.
    X, y = _data()
    y = y + 1000.0
    m = LinearRegression(penalty="l2", alpha=100.0).fit(X, y)
    assert abs(m.intercept_std_ - y.mean()) < 1.0


def test_standardize_false_and_scale_columns():
    X, y = _data()
    m_off = LinearRegression(standardize=False, learning_rate=1e-6, max_iter=10).fit(X, y)
    assert np.all(m_off.scale_ == 1) and np.all(m_off.mean_ == 0)
    # Kolom di luar scale_columns harus sudah berskala sebanding (mis. hasil preprocessing/one-hot);
    # kolom berskala besar yang tidak distandarisasi membuat GD sangat lambat konvergen.
    X2 = X.copy()
    X2.iloc[:, 2:] = (X.iloc[:, 2:] - X.iloc[:, 2:].mean()) / X.iloc[:, 2:].std()
    m_sub = LinearRegression(scale_columns=["f0", "f1"]).fit(X2, y)
    assert m_sub.scale_[0] != 1 and m_sub.scale_[2] == 1
    sk = SkLinearRegression().fit(X2, y)
    assert np.allclose(m_sub.predict(X2), sk.predict(X2), atol=1e-2)


def test_constant_column_does_not_break():
    X, y = _data()
    X["const"] = 3.0
    m = LinearRegression().fit(X, y)
    assert np.all(np.isfinite(m.coef_))


def test_save_load_roundtrip():
    X, y = _data()
    m = LinearRegression(penalty="l1", alpha=0.5).fit(X, y)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "linreg.json")
        m.save(path)
        m2 = LinearRegression.load(path)
    assert np.allclose(m.predict(X), m2.predict(X))
    assert m2.get_params() == m.get_params()
    assert list(m2.feature_names_in_) == list(m.feature_names_in_)


def test_sklearn_interop():
    X, y = _data()
    m = LinearRegression(penalty="l2", alpha=0.01)
    assert m.set_params(alpha=0.1).alpha == 0.1
    scores = cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")
    assert scores.mean() > 0.9
    assert 0.9 < m.fit(X, y).score(X, y) <= 1.0


def test_metrics_match_sklearn():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score as sk_r2

    X, y = _data()
    pred = LinearRegression().fit(X, y).predict(X)
    assert np.isclose(mae(y, pred), mean_absolute_error(y, pred))
    assert np.isclose(rmse(y, pred), mean_squared_error(y, pred) ** 0.5)
    assert np.isclose(r2_score(y, pred), sk_r2(y, pred))


def test_accelerated_converges_faster_on_correlated_features():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(800, 12))
    X = Z @ rng.normal(size=(12, 40)) + 0.01 * rng.normal(size=(800, 40))  # fitur sangat berkorelasi
    y = X[:, :5] @ rng.normal(size=5) + 3.0 + rng.normal(0, 0.3, 800)
    ref = LinearRegression(solver="normal").fit(X, y)
    kw = dict(max_iter=30000, tol=1e-12)
    plain = LinearRegression(accelerated=False, **kw).fit(X, y)
    fast = LinearRegression(accelerated=True, **kw).fit(X, y)
    assert fast.n_iter_ < plain.n_iter_
    assert np.abs(fast.predict(X) - ref.predict(X)).max() < 1e-2


def test_accelerated_l1_l2_match_plain():
    X, y = _data()
    for pen, a in (("l2", 0.05), ("l1", 0.5)):
        kw = dict(penalty=pen, alpha=a, max_iter=30000, tol=1e-13)
        p = LinearRegression(accelerated=False, **kw).fit(X, y)
        f = LinearRegression(accelerated=True, **kw).fit(X, y)
        assert np.allclose(p.coef_std_, f.coef_std_, atol=1e-4), pen


def test_warns_when_not_converged():
    X, y = _data()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LinearRegression(max_iter=3, accelerated=False).fit(X, y)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_input_validation():
    X, y = _data()
    Xn = X.copy()
    Xn.iloc[0, 0] = np.nan
    for bad in (
        lambda: LinearRegression().fit(Xn, y),
        lambda: LinearRegression(penalty="l1", solver="normal").fit(X, y),
        lambda: LinearRegression().predict(X),
        lambda: LinearRegression().fit(X, y).predict(X.iloc[:, :3]),
    ):
        try:
            bad()
        except (ValueError, RuntimeError):
            continue
        raise AssertionError("Seharusnya error")