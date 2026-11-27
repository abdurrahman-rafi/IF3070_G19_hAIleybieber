# seleksi fitur phishing: buang kolom gak kepake, buang fitur kembar, ambil k fitur terbaik

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold

SEED = 42
TARGET = 'target'


class FeatureSelector:
    # buang kolom yang gak dipakai, buang fitur kembar, terus ambil k fitur terbaik
    def __init__(self, drop_cols=('id',), corr_threshold=None, k=None, seed=SEED):
        self.drop_cols = list(drop_cols)
        self.corr_threshold = corr_threshold
        self.k = k
        self.seed = seed

    def fit(self, X, y=None):
        cols = [c for c in X.columns if c not in self.drop_cols]
        if self.corr_threshold is not None:
            corr = X[cols].corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
            kembar = [c for c in upper.columns if (upper[c] > self.corr_threshold).any()]
            cols = [c for c in cols if c not in kembar]
        if self.k is not None and y is not None:
            Xf = X[cols].fillna(X[cols].median())
            mi = mutual_info_classif(Xf, y, random_state=self.seed)  # ranking pakai mutual information
            self.mi_ = pd.Series(mi, index=cols).sort_values(ascending=False)
            cols = self.mi_.index[:self.k].tolist()
        self.cols_ = cols
        return self

    def transform(self, X):
        return X[self.cols_].copy()


def cv_score(build_fn, make_model, train_set, k, n_splits=5):
    # sama kayak cv_score di notebook, build_fn nerima k dan balikin pipeline
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    skor = []
    for tr_idx, va_idx in skf.split(train_set, train_set[TARGET]):
        tr, va = train_set.iloc[tr_idx], train_set.iloc[va_idx]
        pipe = build_fn(k)
        m = make_model().fit(pipe.fit_transform(tr), tr[TARGET])
        skor.append(np.mean(m.predict(pipe.transform(va)) == va[TARGET].values))
    return np.mean(skor)


def select_k(build_fn, make_model, train_set, k_grid=(10, 15, 20, 30, 40, 60, None)):
    # cobain semua k terus ambil yang akurasinya paling tinggi
    hasil = {k: cv_score(build_fn, make_model, train_set, k) for k in k_grid}
    return max(hasil, key=hasil.get), hasil
