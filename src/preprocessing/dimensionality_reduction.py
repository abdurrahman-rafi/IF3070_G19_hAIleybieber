import numpy as np
import pandas as pd

class PCA:
    # pca pakai svd numpy, inputnya harus udah distandarisasi
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.mean_ = A.mean(axis=0)
        _, S, Vt = np.linalg.svd(A - self.mean_, full_matrices=False)
        var = S ** 2 / (len(A) - 1)
        self.explained_variance_ratio_ = var / var.sum()
        self.components_ = Vt[:self.n_components or A.shape[1]]
        return self

    def transform(self, X):
        Z = (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T
        return pd.DataFrame(Z, columns=[f'pc{i + 1}' for i in range(Z.shape[1])])


class PCAStep(PCA):
    pass


def n_components_for(X, threshold=0.90):
    # jumlah komponen minimal biar variansi kumulatifnya lewat threshold
    cum = np.cumsum(PCA().fit(X).explained_variance_ratio_)
    return int(np.searchsorted(cum, threshold) + 1)

