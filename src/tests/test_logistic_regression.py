import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.models.scratch.logistic_regression import LogisticRegression, sigmoid
from src.models.sklearn_models.logistic_regression_sklearn import make_sklearn_logreg


@pytest.fixture
def data():
    # data buatan yang dipake bareng sama semua tes yang punya parameter `data`
    rng = np.random.default_rng(0)  # seed tetap biar datanya selalu sama
    X = rng.normal(size=(200, 5))  # 200 baris, 5 fitur acak
    true_w = np.array([2.0, -1.0, 0.5, 0.0, 0.0])  # bobot 'asli', 2 fitur terakhir sengaja ga ngaruh makanya 0
    y = (rng.random(200) < sigmoid(X @ true_w)).astype(int)  # label 0/1 dibikin dari peluang sigmoid(X·w)
    return X, y


def test_sigmoid():
    # sigmoid(0) harus 0.5, dan nilai ekstrem ga boleh error yesh
    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == pytest.approx(1.0)
    assert sigmoid(-1000) == pytest.approx(0.0)


def test_proba_antara_0_dan_1(data):
    # output predict_proba harus bentuknya (n, 2), nilainya 0-1, dan tiap baris jumlahnya 1
    X, y = data
    proba = LogisticRegression(max_iter=100).fit(X, y).predict_proba(X)
    assert proba.shape == (200, 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)  # P(aman) + P(phishing) = 1


def test_loss_turun(data):
    # kalau modelnya beneran belajar, loss akhir harus lebih kecil dari loss awal biar sakses
    X, y = data
    model = LogisticRegression(max_iter=200).fit(X, y)
    assert model.loss_history_[-1] < model.loss_history_[0]


@pytest.mark.parametrize('batch_size', [None, 1, 32])  # dijalanin 3x: batch GD, SGD, mini-batch
def test_semua_jenis_gradient_descent_belajar(data, batch_size):
    # ketiga jenis gradient descent harus bisa belajar, akurasinya minimal 70%
    X, y = data
    model = LogisticRegression(batch_size=batch_size, max_iter=100, learning_rate=0.05).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.7


@pytest.mark.parametrize('penalty', ['l1', 'l2', 'elasticnet'])  # dijalanin 3x, sekali per jenis penalty
def test_regularisasi_mengecilkan_bobot(data, penalty):
    # pake regularisasi, total |w| harus lebih kecil dibanding tanpa regularisasi
    X, y = data
    biasa = LogisticRegression(max_iter=300).fit(X, y)
    reg = LogisticRegression(penalty=penalty, alpha=0.1, max_iter=300).fit(X, y)
    assert np.abs(reg.coef_).sum() < np.abs(biasa.coef_).sum()


@pytest.mark.parametrize('penalty', [None, 'l1', 'l2', 'elasticnet'])
def test_setara_sklearn(data, penalty):
    # dengan setelan yang sama, AUC scratch dan sklearn bedanya maksimal 0.01
    X, y = data
    kw = dict(penalty=penalty, alpha=0.01, l1_ratio=0.5)  # setelan yang sama buat dua-duanya
    scratch = LogisticRegression(**kw, max_iter=2000).fit(X, y)
    sk = make_sklearn_logreg(len(y), **kw, max_iter=5000).fit(X, y)
    auc_scratch = roc_auc_score(y, scratch.predict_proba(X)[:, 1])
    auc_sk = roc_auc_score(y, sk.predict_proba(X)[:, 1])
    assert auc_scratch == pytest.approx(auc_sk, abs=0.01)  # approx -> boleh beda dikit


@pytest.mark.parametrize('penalty', [None, 'l1', 'l2', 'elasticnet'])
def test_save_load(data, tmp_path, penalty):
    # model yang di-save terus di-load harus ngasih prediksi dan setelan yang sama persis
    X, y = data
    model = LogisticRegression(penalty=penalty, alpha=0.01, max_iter=50).fit(X, y)
    path = tmp_path / 'model.npz'  # tmp_path -> folder sementara dari pytest, otomatis dihapus
    model.save(path)
    loaded = LogisticRegression.load(path)
    assert np.array_equal(model.predict_proba(X), loaded.predict_proba(X))
    assert loaded.get_params() == model.get_params()


def test_reproducible(data):
    # 2x training pake seed yang sama harus ngasih bobot yang identik as per syarat reproducible di spekk
    X, y = data
    a = LogisticRegression(batch_size=16, max_iter=20).fit(X, y)
    b = LogisticRegression(batch_size=16, max_iter=20).fit(X, y)
    assert np.array_equal(a.coef_, b.coef_)


# tes-tes di bawah ngecek error handling. Tesnya berhasil kalau error-nya beneran muncul

def test_save_sebelum_fit_error(tmp_path):
    # save sebelum fit harus error, soalnya belum ada bobot yang bisa disimpen
    with pytest.raises(RuntimeError):
        LogisticRegression().save(tmp_path / 'model.npz')


def test_penalty_salah_error():
    # penalty selain None/l1/l2/elasticnet harus error
    with pytest.raises(ValueError):
        LogisticRegression(penalty='l3')


def test_l1_ratio_salah_error():
    # l1_ratio di luar 0..1 harus error
    with pytest.raises(ValueError):
        LogisticRegression(penalty='elasticnet', l1_ratio=1.5)


def test_label_bukan_biner_error(data):
    # label selain 0/1 harus error
    X, _ = data
    with pytest.raises(ValueError):
        LogisticRegression().fit(X, np.full(200, 2))  # semua label diisi 2

#PUJI TUHAN SAKSESSSSSS