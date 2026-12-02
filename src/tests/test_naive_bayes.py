import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.models.scratch.naive_bayes import NaiveBayes
from src.models.sklearn_models.naive_bayes_sklearn import make_sklearn_categorical_nb


@pytest.fixture
def data():
    rng = np.random.default_rng(0)  
    n = 400
    y = rng.integers(0, 2, n)
    biner = (rng.random(n) < np.where(y == 1, 0.8, 0.3)).astype(float)  
    diskrit = rng.integers(0, 5, n) + y  
    kontinu = rng.normal(loc=2.0 * y, scale=1.0, size=n)  
    miring = rng.exponential(scale=1.0 + 2.0 * y, size=n)  
    noise = rng.normal(size=n)  
    X = np.column_stack([biner, diskrit, kontinu, miring, noise])
    return X, y


@pytest.fixture
def play_tennis():
    X = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [2, 1, 0, 0], [2, 2, 1, 0], [2, 2, 1, 1], [1, 2, 1, 1],
                  [0, 1, 0, 0], [0, 2, 1, 0], [2, 1, 1, 0], [0, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 0], [2, 1, 0, 1]],
                 dtype=float)
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0])  
    return X, y


def test_play_tennis_sama_dengan_salindia(play_tennis):
    X, y = play_tennis
    q = np.array([[0, 2, 0, 1]])
    model = NaiveBayes(alpha=1e-9).fit(X, y)
    p_yes = (9 / 14) * (2 / 9) * (3 / 9) * (3 / 9) * (3 / 9)
    p_no = (5 / 14) * (3 / 5) * (1 / 5) * (4 / 5) * (3 / 5)
    assert model.predict_proba(q)[0, 1] == pytest.approx(p_yes / (p_yes + p_no), abs=1e-6)
    assert model.predict(q)[0] == 0


def test_prior_dari_frekuensi_kelas(play_tennis):
    X, y = play_tennis
    model = NaiveBayes().fit(X, y)
    assert np.allclose(np.exp(model.log_prior_), [5 / 14, 9 / 14])


def test_proba_antara_0_dan_1(data):
    X, y = data
    proba = NaiveBayes().fit(X, y).predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_model_belajar(data):
    X, y = data
    model = NaiveBayes().fit(X, y)
    assert roc_auc_score(y, model.predict_proba(X)[:, 1]) > 0.85


def test_tipe_fitur_terdeteksi(data):
    X, y = data
    model = NaiveBayes(n_bins=10).fit(X, y)
    tipe = [spec['tipe'] for spec in model.feature_spec_]
    assert tipe == ['diskrit', 'diskrit', 'bin', 'bin', 'bin']
    for spec in model.feature_spec_[2:]:
        assert len(spec['batas']) + 1 <= 10


def test_laplace_tidak_ada_probabilitas_nol(data):
    X, y = data
    model = NaiveBayes().fit(X, y)
    for tabel in model.log_likelihood_:
        assert np.isfinite(tabel).all()
    X_baru = X[:5].copy()
    X_baru[:, 1] = 99 
    assert np.isfinite(model.predict_proba(X_baru)).all()


def test_nan_dilewati(data):
    X, y = data
    X_nan = X.copy()
    X_nan[::7, 2] = np.nan
    model = NaiveBayes().fit(X_nan, y)
    proba = model.predict_proba(X_nan)
    assert not np.isnan(proba).any()
    semua_nan = np.full((1, X.shape[1]), np.nan)
    assert np.allclose(model.predict_proba(semua_nan)[0], np.exp(model.log_prior_))


def test_setara_sklearn(data):
    X, y = data
    scratch = NaiveBayes(alpha=1.0, n_bins=10).fit(X, y)
    sk = make_sklearn_categorical_nb(alpha=1.0, n_bins=10).fit(X, y)
    assert np.allclose(scratch.predict_proba(X), sk.predict_proba(X), atol=1e-9)


def test_threshold(data):
    X, y = data
    model = NaiveBayes().fit(X, y)
    assert (model.predict(X, threshold=1 / 3) == 1).sum() >= (model.predict(X) == 1).sum()
    assert np.array_equal(model.predict(X, threshold=0.5), model.predict(X))


def test_save_load(data, tmp_path):
    X, y = data
    model = NaiveBayes(alpha=0.5, n_bins=8).fit(X, y)
    path = tmp_path / 'nb.json'  
    model.save(path)
    loaded = NaiveBayes.load(path)
    assert np.array_equal(model.predict_proba(X), loaded.predict_proba(X))
    assert np.array_equal(model.predict(X), loaded.predict(X))
    assert loaded.get_params() == model.get_params()


def test_reproducible(data):
    X, y = data
    a = NaiveBayes().fit(X, y).predict_proba(X)
    b = NaiveBayes().fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)

def test_alpha_salah_error():
    with pytest.raises(ValueError):
        NaiveBayes(alpha=0)


def test_n_bins_salah_error():
    with pytest.raises(ValueError):
        NaiveBayes(n_bins=0)


def test_predict_sebelum_fit_error(data):
    X, _ = data
    with pytest.raises(RuntimeError):
        NaiveBayes().predict(X)


def test_jumlah_fitur_beda_error(data):
    X, y = data
    model = NaiveBayes().fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :3])


def test_threshold_multikelas_error(data):
    X, _ = data
    y3 = np.arange(len(X)) % 3
    model = NaiveBayes().fit(X, y3)
    with pytest.raises(ValueError):
        model.predict(X, threshold=0.5)
