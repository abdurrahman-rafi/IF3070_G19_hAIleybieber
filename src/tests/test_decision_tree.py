"""
Tes DTL (CART): dibandingin sama sklearn, terus dicek kategori, NaN, pruning, sama save/load.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.models.scratch.decision_tree import DecisionTree


@pytest.fixture(scope='module')
def kanker():
    X, y = load_breast_cancer(return_X_y=True)
    return X, y


@pytest.mark.parametrize('criterion', ['gini', 'entropy'])
def test_sama_dengan_sklearn_tanpa_nan(kanker, criterion):
    X, y = kanker
    kita = DecisionTree(criterion=criterion, max_depth=4).fit(X, y)
    sk = DecisionTreeClassifier(criterion=criterion, max_depth=4, random_state=0).fit(X, y)
    # split terbaik bisa seri, jadi yang dibandingin akurasinya aja, bukan bentuk pohonnya
    assert abs(np.mean(kita.predict(X) == y) - sk.score(X, y)) < 0.01
    assert kita.get_depth() <= 4


def test_pohon_penuh_hafal_data_latih(kanker):
    X, y = kanker
    m = DecisionTree().fit(X, y)
    assert np.mean(m.predict(X) == y) == 1.0


def test_predict_proba_valid(kanker):
    X, y = kanker
    p = DecisionTree(max_depth=3).fit(X, y).predict_proba(X)
    assert p.shape == (len(X), 2)
    assert np.allclose(p.sum(axis=1), 1)


def test_nilai_kosong(kanker):
    X, y = kanker
    X = X.copy()
    rng = np.random.default_rng(0)
    X[rng.random(X.shape) < 0.2] = np.nan                 # 20% sel dikosongin
    m = DecisionTree(max_depth=6, min_samples_leaf=5).fit(X[:400], y[:400])
    pred = m.predict(X[400:])
    assert not np.isnan(m.predict_proba(X[400:])).any()
    # sklearn >= 1.3 udah bisa nerima NaN, jadi bisa dibandingin langsung
    sk = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=0).fit(X[:400], y[:400])
    assert np.mean(pred == y[400:]) >= sk.score(X[400:], y[400:]) - 0.05


def test_nan_menentukan_kelas():
    # kelas 1 pas x-nya kosong, pohon harus bisa misahin cuma dari "kosong atau ngga"
    x = np.array([1, 2, 3, 4, np.nan, np.nan, np.nan, 5, 6, np.nan])
    y = np.isnan(x).astype(int)
    m = DecisionTree().fit(x.reshape(-1, 1), y)
    assert (m.predict(x.reshape(-1, 1)) == y).all()


def test_fitur_kategori():
    df = pd.DataFrame({
        'warna': ['merah', 'biru', 'hijau', 'merah', 'biru', 'hijau'] * 20,
        'angka': np.arange(120) % 7,
    })
    y = (df['warna'] != 'biru').astype(int).values
    m = DecisionTree(max_depth=1).fit(df, y)
    assert (m.predict(df) == y).all()
    assert m.root_.categories is not None
    # kategori baru yang ga dikenal ga boleh bikin error
    baru = pd.DataFrame({'warna': ['ungu', None], 'angka': [1, 2]})
    assert len(m.predict(baru)) == 2


def test_regresi_mirip_sklearn():
    X, y = make_regression(n_samples=400, n_features=5, noise=5.0, random_state=0)
    kita = DecisionTree(task='regression', max_depth=5).fit(X, y)
    sk = DecisionTreeRegressor(max_depth=5, random_state=0).fit(X, y)
    rmse = lambda p: np.sqrt(np.mean((p - y) ** 2))
    assert abs(rmse(kita.predict(X)) - rmse(sk.predict(X))) < 1e-6 * max(1, rmse(sk.predict(X))) + 1e-6


def test_ccp_alpha_memangkas(kanker):
    X, y = kanker
    penuh = DecisionTree().fit(X, y)
    pangkas = DecisionTree(ccp_alpha=0.01).fit(X, y)
    assert pangkas.get_n_leaves() < penuh.get_n_leaves()
    sk = DecisionTreeClassifier(ccp_alpha=0.01, random_state=0).fit(X, y)
    assert abs(pangkas.get_n_leaves() - sk.get_n_leaves()) <= 2


def test_pruning_path_naik(kanker):
    X, y = kanker
    alphas = DecisionTree().cost_complexity_pruning_path(X, y)
    assert alphas[0] == 0 and np.all(np.diff(alphas) >= -1e-12)


def test_feature_importance(kanker):
    X, y = kanker
    m = DecisionTree(max_depth=4).fit(X, y)
    assert np.isclose(m.feature_importances_.sum(), 1)


def test_simpan_muat(tmp_path, kanker):
    X, y = kanker
    m = DecisionTree(max_depth=4).fit(X, y)
    path = m.save(tmp_path / 'dtl.pkl')
    m2 = DecisionTree.load(path)
    assert np.array_equal(m.predict_proba(X), m2.predict_proba(X))
    assert 'kelas' in m2.export_text(max_depth=2)
