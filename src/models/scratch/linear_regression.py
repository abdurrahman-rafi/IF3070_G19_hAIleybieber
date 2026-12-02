"""Linear Regression from scratch (NumPy + pandas only).
 
Tugas Besar 2 IF3070 - Supervised Learning.
 
Fitur:
    * Pelatihan dengan Gradient Descent (batch atau mini-batch).
    * Normal equation sebagai pembanding (``solver="normal"``).
    * Regularisasi L2 (Ridge) dan L1 (Lasso). Bias/intercept TIDAK diregularisasi.
    * Standarisasi fitur di dalam model (statistik hanya dari data latih).
    * Antarmuka mengikuti konvensi scikit-learn: ``fit``, ``predict``, ``score``,
      ``get_params``, ``set_params``, atribut hasil belajar berakhiran ``_``.
    * ``save`` / ``load`` (JSON, tanpa pickle).
 
Fungsi objektif yang diminimalkan::
 
    J(w, b) = 1/(2n) * sum_i (y_i - (x_i . w + b))^2
              + (alpha / 2) * ||w||_2^2      (penalty="l2")
              + alpha * ||w||_1              (penalty="l1")
 
Hubungan dengan scikit-learn (fitur sudah distandarisasi):
    * Lasso(alpha=a)  <=>  LinearRegression(penalty="l1", alpha=a)
    * Ridge(alpha=a)  <=>  LinearRegression(penalty="l2", alpha=a / n_samples)
 
Sumber rujukan (spek poin 2: adaptasi di luar salindia wajib dikomentari dan dimasukkan ke laporan):
    [1] N. U. Maulidevi, "Linear Regression & Logistic Regression" (Materi11),
        IF3070 Dasar Inteligensi Artifisial, Edunex ITB, Semester I TA 2026/2027:
        hipotesis h(x) = theta^T x, fungsi biaya SSE, solusi analitik, dan
        gradient descent.
    [2] A. Beck and M. Teboulle, "A Fast Iterative Shrinkage-Thresholding
        Algorithm for Linear Inverse Problems", SIAM J. Imaging Sci., 2(1),
        183-202, 2009. Dipakai untuk soft-thresholding (L1 proksimal, agar bobot
        bisa tepat 0) dan percepatan Nesterov (FISTA).
    [3] B. O'Donoghue and E. Candes, "Adaptive Restart for Accelerated Gradient
        Schemes", Found. Comput. Math., 15(3), 715-732, 2015. Restart momentum
        berbasis nilai loss.
    Bagian yang tidak ada di salindia: regularisasi L1/L2, standarisasi di dalam
    model, mini-batch, dan percepatan Nesterov (item 2-3 di atas).
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

__all__ = ["LinearRegression", "mae", "rmse", "r2_score"]


# --------------------------------------------------------------------------- #
# Metrik regresi
# --------------------------------------------------------------------------- #
def _as_1d(a) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(_as_1d(y_true) - _as_1d(y_pred))))


def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((_as_1d(y_true) - _as_1d(y_pred)) ** 2)))


def r2_score(y_true, y_pred) -> float:
    """Koefisien determinasi R^2."""
    y_true, y_pred = _as_1d(y_true), _as_1d(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _soft_threshold(w: np.ndarray, t: float) -> np.ndarray:
    """Operator proksimal norma-L1: sign(w) * max(|w| - t, 0)."""
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class LinearRegression:
    """Linear Regression dengan gradient descent, regularisasi L1/L2.

    Parameters
    ----------
    penalty : {None, "l1", "l2"}, default=None
        Jenis regularisasi. ``None`` = OLS biasa.
    alpha : float, default=0.0
        Kekuatan regularisasi (lihat fungsi objektif di docstring modul).
    solver : {"gd", "normal"}, default="gd"
        ``"gd"``: gradient descent. ``"normal"``: normal equation (hanya untuk
        ``penalty`` None atau "l2"), dipakai sebagai pembanding.
    learning_rate : float or None, default=None
        Learning rate. ``None`` = otomatis ``1 / L`` dengan ``L`` nilai eigen
        terbesar dari ``X^T X / n`` (+ alpha untuk L2), sehingga stabil.
    max_iter : int, default=5000
        Jumlah epoch maksimum (1 epoch = 1 kali melewati seluruh data latih).
    tol : float, default=1e-10
        Berhenti jika perubahan loss antar-epoch <= tol.
    batch_size : int or None, default=None
        ``None`` = batch gradient descent. Bilangan bulat = mini-batch.
    accelerated : bool, default=True
        Percepatan Nesterov (FISTA) dengan restart berbasis nilai loss, hanya
        untuk batch gradient descent (``batch_size=None``). Jauh lebih cepat
        konvergen pada fitur berkorelasi tinggi/kolinear. ``False`` = gradient
        descent biasa.
    standardize : bool, default=True
        Standarisasi fitur (mean 0, std 1) memakai statistik data latih.
        Set ``False`` jika preprocessing di luar model sudah distandarisasi.
    scale_columns : list or None, default=None
        Kolom yang distandarisasi (nama kolom bila input DataFrame, atau
        indeks). ``None`` = semua kolom. Kolom lain harus sudah berskala sebanding
        (mis. kolom one-hot 0/1), jika tidak gradient descent konvergen sangat lambat.
    shuffle : bool, default=True
        Acak urutan data tiap epoch (hanya berpengaruh pada mini-batch).
    random_state : int or None, default=None
        Seed untuk pengacakan mini-batch.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Koefisien pada skala fitur ASLI (siap dipakai pada data mentah).
    intercept_ : float
        Intercept pada skala fitur ASLI.
    coef_std_, intercept_std_ :
        Koefisien dan intercept pada ruang fitur terstandarisasi (untuk
        dibandingkan dengan scikit-learn yang dilatih pada data standar).
    mean_, scale_ : ndarray
        Statistik standarisasi dari data latih.
    loss_history_ : list of float
        Nilai objektif setiap epoch (indeks 0 = sebelum pelatihan).
    n_iter_ : int
        Jumlah epoch yang dijalankan.
    n_features_in_, feature_names_in_
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        penalty=None,
        alpha=0.0,
        solver="gd",
        learning_rate=None,
        max_iter=5000,
        tol=1e-10,
        batch_size=None,
        accelerated=True,
        standardize=True,
        scale_columns=None,
        shuffle=True,
        random_state=None,
    ):
        self.penalty = penalty
        self.alpha = alpha
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.accelerated = accelerated
        self.standardize = standardize
        self.scale_columns = scale_columns
        self.shuffle = shuffle
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # API ala scikit-learn
    # ------------------------------------------------------------------ #
    def get_params(self, deep: bool = True) -> dict:
        return {
            "penalty": self.penalty,
            "alpha": self.alpha,
            "solver": self.solver,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "batch_size": self.batch_size,
            "accelerated": self.accelerated,
            "standardize": self.standardize,
            "scale_columns": self.scale_columns,
            "shuffle": self.shuffle,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        valid = self.get_params()
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Parameter tidak dikenal: {key!r}")
            setattr(self, key, value)
        return self

    def __sklearn_tags__(self):
        """Tag estimator untuk scikit-learn >= 1.6 (cross_val_score, GridSearchCV, dll).

        scikit-learn hanya di-import di sini (lazy), jadi modul ini tetap murni
        NumPy/pandas selama tidak dipakai bersama scikit-learn.
        """
        from sklearn.base import BaseEstimator
        from sklearn.utils import RegressorTags

        tags = BaseEstimator.__sklearn_tags__(self)
        tags.estimator_type = "regressor"
        tags.regressor_tags = RegressorTags()
        tags.target_tags.required = True
        return tags

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"LinearRegression({args})"

    # ------------------------------------------------------------------ #
    # Validasi input
    # ------------------------------------------------------------------ #
    @staticmethod
    def _prepare_X(X):
        if isinstance(X, pd.DataFrame):
            names = [str(c) for c in X.columns]
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            names = None
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError("X harus berdimensi 2 (n_samples, n_features).")
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "X mengandung NaN/inf. Tangani missing value pada tahap preprocessing."
            )
        return arr, names

    @staticmethod
    def _prepare_y(y):
        arr = np.asarray(y, dtype=float).ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError("y mengandung NaN/inf.")
        return arr

    def _validate_params(self):
        if self.penalty not in (None, "l1", "l2"):
            raise ValueError("penalty harus None, 'l1', atau 'l2'.")
        if self.alpha < 0:
            raise ValueError("alpha harus >= 0.")
        if self.solver not in ("gd", "normal"):
            raise ValueError("solver harus 'gd' atau 'normal'.")
        if self.solver == "normal" and self.penalty == "l1":
            raise ValueError("Normal equation tidak mendukung L1; pakai solver='gd'.")
        if self.batch_size is not None and int(self.batch_size) < 1:
            raise ValueError("batch_size harus >= 1 atau None.")
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate harus > 0 atau None.")

    def _scale_mask(self, n_features: int, names) -> np.ndarray:
        mask = np.zeros(n_features, dtype=bool)
        if not self.standardize:
            return mask
        if self.scale_columns is None:
            mask[:] = True
            return mask
        for col in self.scale_columns:
            if isinstance(col, str):
                if names is None or col not in names:
                    raise ValueError(f"Kolom {col!r} tidak ditemukan pada X.")
                mask[names.index(col)] = True
            else:
                mask[int(col)] = True
        return mask

    # ------------------------------------------------------------------ #
    # Fungsi objektif
    # ------------------------------------------------------------------ #
    def _objective(self, Xs, y, w, b) -> float:
        resid = Xs @ w + b - y
        loss = 0.5 * float(np.mean(resid**2))
        if self.penalty == "l2":
            loss += 0.5 * self.alpha * float(w @ w)
        elif self.penalty == "l1":
            loss += self.alpha * float(np.abs(w).sum())
        return loss

    # ------------------------------------------------------------------ #
    # Pelatihan
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        self._validate_params()
        X_arr, names = self._prepare_X(X)
        y_arr = self._prepare_y(y)
        n, d = X_arr.shape
        if y_arr.shape[0] != n:
            raise ValueError("Jumlah baris X dan y tidak sama.")

        # Standarisasi (statistik hanya dari data latih; std populasi seperti StandardScaler)
        mean = np.zeros(d)
        scale = np.ones(d)
        mask = self._scale_mask(d, names)
        if mask.any():
            mean[mask] = X_arr[:, mask].mean(axis=0)
            std = X_arr[:, mask].std(axis=0)
            std[std == 0.0] = 1.0  # kolom konstan
            scale[mask] = std
        Xs = (X_arr - mean) / scale

        if self.solver == "normal":
            w, b, history, n_iter = self._fit_normal(Xs, y_arr)
        else:
            w, b, history, n_iter = self._fit_gd(Xs, y_arr)

        if self.solver == "gd" and n_iter >= int(self.max_iter):
            warnings.warn(
                f"Gradient descent belum konvergen setelah {n_iter} epoch (tol={self.tol}). "
                "Naikkan max_iter, aktifkan accelerated=True, atau gunakan alpha L2 lebih besar.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Simpan di ruang standar dan di ruang asli
        self.coef_std_ = w
        self.intercept_std_ = float(b)
        self.coef_ = w / scale
        self.intercept_ = float(b - np.sum(w * mean / scale))
        self.mean_ = mean
        self.scale_ = scale
        self.loss_history_ = history
        self.n_iter_ = n_iter
        self.n_features_in_ = d
        if names is not None:
            self.feature_names_in_ = np.array(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def _fit_normal(self, Xs, y):
        """Normal equation: (X^T X + n*alpha*I') theta = X^T y, I'[0,0] = 0 (bias bebas)."""
        n, d = Xs.shape
        Xb = np.hstack([np.ones((n, 1)), Xs])
        reg = np.zeros((d + 1, d + 1))
        if self.penalty == "l2":
            reg = n * self.alpha * np.eye(d + 1)
            reg[0, 0] = 0.0
        A = Xb.T @ Xb + reg
        rhs = Xb.T @ y
        try:
            theta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(A, rhs, rcond=None)[0]
        b, w = float(theta[0]), theta[1:]
        return w, b, [self._objective(Xs, y, w, b)], 0

    def _fit_gd(self, Xs, y):
        n, d = Xs.shape
        rng = np.random.default_rng(self.random_state)
        batch = n if self.batch_size is None else min(int(self.batch_size), n)

        lr = self.learning_rate
        if lr is None:
            lipschitz = float(np.linalg.eigvalsh(Xs.T @ Xs / n)[-1]) if d else 1.0
            if self.penalty == "l2":
                lipschitz += self.alpha
            lr = 1.0 / max(lipschitz, 1e-12)

        w = np.zeros(d)
        b = float(y.mean())
        prev = self._objective(Xs, y, w, b)
        history = [prev]
        n_iter = 0

        if self.accelerated and batch >= n:
            w, b, history, n_iter = self._fit_accelerated(Xs, y, w, b, lr, history)
            return w, b, history, n_iter

        for epoch in range(1, int(self.max_iter) + 1):
            order = rng.permutation(n) if (self.shuffle and batch < n) else np.arange(n)
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                Xi, yi = Xs[idx], y[idx]
                err = Xi @ w + b - yi
                grad_w = Xi.T @ err / len(idx)
                grad_b = float(err.mean())  # bias tidak diregularisasi
                if self.penalty == "l2":
                    grad_w = grad_w + self.alpha * w
                w = w - lr * grad_w
                b = b - lr * grad_b
                if self.penalty == "l1":
                    w = _soft_threshold(w, lr * self.alpha)  # langkah proksimal L1

            loss = self._objective(Xs, y, w, b)
            history.append(loss)
            n_iter = epoch
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Loss divergen (inf/NaN). Turunkan learning_rate atau pakai None (otomatis)."
                )
            if abs(prev - loss) <= self.tol:
                break
            prev = loss
        return w, b, history, n_iter

    def _fit_accelerated(self, Xs, y, w, b, lr, history):
        """Batch gradient descent dengan percepatan Nesterov (FISTA) + restart.

        Referensi: Beck & Teboulle (2009); restart berbasis nilai fungsi dari
        O'Donoghue & Candes, "Adaptive Restart for Accelerated Gradient
        Schemes", Found. Comput. Math., 2015.
        """
        n = Xs.shape[0]
        w_prev, b_prev, t = w.copy(), b, 1.0
        prev = history[-1]
        n_iter = 0
        for epoch in range(1, int(self.max_iter) + 1):
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next
            zw = w + beta * (w - w_prev)  # titik ekstrapolasi
            zb = b + beta * (b - b_prev)

            err = Xs @ zw + zb - y
            grad_w = Xs.T @ err / n
            if self.penalty == "l2":
                grad_w = grad_w + self.alpha * zw
            w_new = zw - lr * grad_w
            b_new = zb - lr * float(err.mean())
            if self.penalty == "l1":
                w_new = _soft_threshold(w_new, lr * self.alpha)

            loss = self._objective(Xs, y, w_new, b_new)
            n_iter = epoch
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Loss divergen (inf/NaN). Turunkan learning_rate atau pakai None (otomatis)."
                )
            if loss > prev:  # loss naik -> restart momentum, langkah berikutnya GD biasa
                t, w_prev, b_prev = 1.0, w.copy(), b
                history.append(prev)
                continue
            w_prev, b_prev, w, b, t = w, b, w_new, b_new, t_next
            history.append(loss)
            if abs(prev - loss) <= self.tol:
                break
            prev = loss
        return w, b, history, n_iter

    # ------------------------------------------------------------------ #
    # Prediksi dan evaluasi
    # ------------------------------------------------------------------ #
    def _check_fitted(self):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model belum dilatih. Panggil fit() terlebih dahulu.")

    def predict(self, X) -> np.ndarray:
        self._check_fitted()
        X_arr, _ = self._prepare_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X punya {X_arr.shape[1]} fitur, model dilatih dengan {self.n_features_in_}."
            )
        return X_arr @ self.coef_ + self.intercept_

    def score(self, X, y) -> float:
        """R^2 (sama seperti RegressorMixin.score di scikit-learn)."""
        return r2_score(self._prepare_y(y), self.predict(X))

    # ------------------------------------------------------------------ #
    # Save / load (JSON)
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        self._check_fitted()
        state = {
            "params": {k: v for k, v in self.get_params().items()},
            "coef_": self.coef_.tolist(),
            "intercept_": self.intercept_,
            "coef_std_": self.coef_std_.tolist(),
            "intercept_std_": self.intercept_std_,
            "mean_": self.mean_.tolist(),
            "scale_": self.scale_.tolist(),
            "loss_history_": [float(v) for v in self.loss_history_],
            "n_iter_": int(self.n_iter_),
            "n_features_in_": int(self.n_features_in_),
            "feature_names_in_": (
                self.feature_names_in_.tolist() if hasattr(self, "feature_names_in_") else None
            ),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f)

    @classmethod
    def load(cls, path: str) -> "LinearRegression":
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        model = cls(**state["params"])
        model.coef_ = np.asarray(state["coef_"], dtype=float)
        model.intercept_ = float(state["intercept_"])
        model.coef_std_ = np.asarray(state["coef_std_"], dtype=float)
        model.intercept_std_ = float(state["intercept_std_"])
        model.mean_ = np.asarray(state["mean_"], dtype=float)
        model.scale_ = np.asarray(state["scale_"], dtype=float)
        model.loss_history_ = list(state["loss_history_"])
        model.n_iter_ = int(state["n_iter_"])
        model.n_features_in_ = int(state["n_features_in_"])
        if state["feature_names_in_"] is not None:
            model.feature_names_in_ = np.array(state["feature_names_in_"], dtype=object)
        return model