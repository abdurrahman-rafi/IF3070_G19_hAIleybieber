"""
Pembanding sklearn buat NaiveBayes from scratch.

CategoricalNB dikasih diskretisasi yang sama persis kayak versi scratch (SameBinDiscretizer),
jadi bedanya cuma di implementasi, bukan di datanya. GaussianNB dipake buat lihat bedanya
kalo fitur dianggep berdistribusi normal.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline


class SameBinDiscretizer:
    # meniru aturan diskrit/bin kuantil di NaiveBayes scratch, NaN diisi median karena CategoricalNB gak nerima NaN
    def __init__(self, n_bins=10, max_categories=20):
        self.n_bins = n_bins
        self.max_categories = max_categories

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.median_ = np.nanmedian(X, axis=0)
        X = self._isi_nan(X)
        self.specs_ = []
        for i in range(X.shape[1]):
            unik = np.unique(X[:, i])
            if len(unik) <= self.max_categories:
                self.specs_.append(('diskrit', unik))
            else:
                kuantil = np.linspace(0, 1, self.n_bins + 1)[1:-1]
                self.specs_.append(('bin', np.unique(np.quantile(X[:, i], kuantil))))
        self.n_categories_ = np.array([len(v) + (0 if t == 'diskrit' else 1) + 1 for t, v in self.specs_])
        return self

    def transform(self, X):
        X = self._isi_nan(np.asarray(X, dtype=np.float64))
        kode = np.empty(X.shape, dtype=int)
        for i, (tipe, v) in enumerate(self.specs_):
            if tipe == 'bin':
                kode[:, i] = np.searchsorted(v, X[:, i], side='right')
            else:
                pos = np.clip(np.searchsorted(v, X[:, i]), 0, len(v) - 1)
                kode[:, i] = np.where(v[pos] == X[:, i], pos, len(v))
        return kode

    def _isi_nan(self, X):
        X = X.copy()
        baris, kolom = np.where(np.isnan(X))
        X[baris, kolom] = self.median_[kolom]
        return X


class CategoricalNBSklearn:
    # bungkus diskretisasi + CategoricalNB supaya antarmukanya sama kayak NaiveBayes scratch
    def __init__(self, alpha=1.0, n_bins=10, max_categories=20):
        self.alpha = alpha
        self.n_bins = n_bins
        self.max_categories = max_categories

    def fit(self, X, y):
        self.disc_ = SameBinDiscretizer(self.n_bins, self.max_categories).fit(X)
        self.model_ = CategoricalNB(alpha=self.alpha, min_categories=self.disc_.n_categories_)
        self.model_.fit(self.disc_.transform(X), np.asarray(y).ravel())
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.disc_.transform(X))

    def predict(self, X):
        return self.model_.predict(self.disc_.transform(X))


def make_sklearn_categorical_nb(alpha=1.0, n_bins=10, max_categories=20):
    return CategoricalNBSklearn(alpha=alpha, n_bins=n_bins, max_categories=max_categories)


def make_sklearn_gaussian_nb(var_smoothing=1e-9):
    return make_pipeline(SimpleImputer(strategy='median'), GaussianNB(var_smoothing=var_smoothing))
