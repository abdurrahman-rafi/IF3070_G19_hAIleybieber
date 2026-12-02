"""
DTL from scratch pake CART (Classification and Regression Tree).

Kenapa CART:
- Tiap split selalu jadi 2 cabang (kiri/kanan), jadi fitur angka sama kategori caranya sama aja.
- Bisa buat klasifikasi (gini/entropy) sekaligus regresi (MSE), jadi kepake juga buat data bola.
- Udah ada pruning bawaan namanya cost-complexity pruning (ccp_alpha).

Yang bisa dia handle:
- Fitur angka: cari ambang terbaik, kalo x <= ambang masuk kiri.
- Fitur kategori: kategorinya diurutin dari rata-rata target, terus dipotong kayak angka biasa.
  Buat target biner sama regresi, cara ini pasti dapet pembagian terbaik (Breiman dkk., 1984).
- NaN: baris kosong dicoba ditaro di kiri terus di kanan, pilih yang paling bagus.
  Arahnya disimpen di node biar pas prediksi tinggal ngikut. Kategori baru yang ga pernah
  keliatan pas training juga dianggep kosong.

Referensi:
- L. Breiman, J. Friedman, R. Olshen, C. Stone, "Classification and Regression Trees", 1984.
- Salindia kuliah IF3070 Decision Tree Learning.
- Ide arah default untuk nilai kosong: T. Chen dan C. Guestrin, "XGBoost: A Scalable Tree
  Boosting System", KDD 2016 (bagian sparsity-aware split finding).
"""
import copy

import numpy as np
import pandas as pd

from .base import BaseModel


class Node:
    # 1 simpul pohon, kalo left/right kosong berarti dia daun
    __slots__ = ('feature', 'threshold', 'categories', 'seen', 'missing_left', 'value', 'n', 'impurity',
                 'gain', 'left', 'right', 'depth')

    def __init__(self, value, n, impurity, depth):
        self.value = value          # klasifikasi: peluang tiap kelas, regresi: rata-rata
        self.n = n                  # berapa data latih yang nyampe sini
        self.impurity = impurity    # gini/entropy/mse di node ini
        self.depth = depth
        self.feature = None         # fitur yang dipake buat split
        self.threshold = None       # ambang buat fitur angka
        self.categories = None      # kategori yang masuk kiri
        self.seen = None            # kategori yang pernah nyampe sini pas training, sisanya ikut arah NaN
        self.missing_left = True    # NaN dilempar ke kiri atau kanan
        self.gain = 0.0             # seberapa turun impurity-nya (dikali jumlah data)
        self.left = None
        self.right = None

    @property
    def is_leaf(self):
        return self.left is None


class DecisionTree(BaseModel):
    """
    Parameter:
    - task: 'classification' atau 'regression'
    - criterion: 'gini'/'entropy' buat klasifikasi, regresi otomatis 'mse'
    - max_depth: maksimal kedalaman, None = bebas
    - min_samples_split: minimal data biar node boleh dipecah
    - min_samples_leaf: minimal data di tiap daun
    - min_impurity_decrease: split cuma dipake kalo impurity-nya turun minimal segini (sama kayak sklearn)
    - ccp_alpha: seberapa keras pruning-nya, 0 = ga dipotong
    - categorical_features: 'auto' (kolom bukan angka di DataFrame), None, atau list nama/indeks kolom
    """

    def __init__(self, task='classification', criterion=None, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, min_impurity_decrease=0.0, ccp_alpha=0.0, categorical_features='auto'):
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha
        self.categorical_features = categorical_features

    # ------------------------------------------------------------------ data

    def _to_frame(self, X):
        if isinstance(X, pd.DataFrame):
            return X.reset_index(drop=True)
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        names = getattr(self, 'feature_names_', None)
        if names is None or len(names) != X.shape[1]:
            names = [f'x{i}' for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=names)

    def _encode(self, X, fit):
        # X diubah jadi angka semua, kategori jadi kode 0..C-1, yang kosong/ga dikenal jadi NaN
        df = self._to_frame(X)
        if fit:
            self.feature_names_ = [str(c) for c in df.columns]
            cf = self.categorical_features
            if cf == 'auto':
                cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
            elif cf is None:
                cat_cols = []
            else:
                cat_cols = [df.columns[c] if isinstance(c, (int, np.integer)) else c for c in cf]
            self.cat_idx_ = [list(df.columns).index(c) for c in cat_cols]
            self.categories_ = {j: sorted(df.iloc[:, j].dropna().astype(str).unique()) for j in self.cat_idx_}
        elif df.shape[1] != len(self.feature_names_):
            raise ValueError(f'jumlah fitur {df.shape[1]}, model dilatih dengan {len(self.feature_names_)}')
        M = np.empty(df.shape, dtype=np.float64)
        for j in range(df.shape[1]):
            col = df.iloc[:, j]
            if j in self.categories_:
                kode = {c: i for i, c in enumerate(self.categories_[j])}
                M[:, j] = col.map(lambda v: kode.get(str(v), np.nan) if pd.notna(v) else np.nan).astype(float)
            else:
                M[:, j] = pd.to_numeric(col, errors='coerce').astype(float)
        return M

    # ------------------------------------------------------------- impurity

    def _impurity_sum(self, S):
        # hasilnya n * impurity biar kiri + kanan tinggal dijumlah
        if self.task == 'regression':
            n, s, ss = S[:, 0], S[:, 1], S[:, 2]
            return ss - s * s / np.maximum(n, 1)                 # jumlah kuadrat error (SSE)
        n = S.sum(axis=1)
        if self.criterion_ == 'gini':
            return n - (S * S).sum(axis=1) / np.maximum(n, 1)    # n * (1 - sum p^2)
        with np.errstate(divide='ignore', invalid='ignore'):  # entropy: n log n - sum c log c
            clogc = np.where(S > 0, S * np.log2(S), 0.0).sum(axis=1)
            return np.where(n > 0, n * np.log2(np.maximum(n, 1)) - clogc, 0.0)

    def _count(self, S):
        return S[:, 0] if self.task == 'regression' else S.sum(axis=1)

    def _leaf_value(self, s):
        if self.task == 'regression':
            return s[1] / s[0]
        return s / s.sum()

    # ---------------------------------------------------------------- fit

    def fit(self, X, y):
        X = self._encode(X, fit=True)
        y = np.asarray(y)
        if len(y) != len(X):
            raise ValueError('jumlah baris X dan y beda')
        if self.task == 'classification':
            self.criterion_ = self.criterion or 'gini'
            if self.criterion_ not in ('gini', 'entropy'):
                raise ValueError("criterion klasifikasi harus 'gini' atau 'entropy'")
            self.classes_, y_kode = np.unique(y, return_inverse=True)
            S = np.eye(len(self.classes_))[y_kode]                         # one-hot, (n, K)
        elif self.task == 'regression':
            self.criterion_ = 'mse'
            y = y.astype(float)
            S = np.column_stack([np.ones_like(y), y, y * y])             # (jumlah, sum, sum kuadrat)
        else:
            raise ValueError("task harus 'classification' atau 'regression'")

        self.n_features_in_ = X.shape[1]
        self._X, self._S, self._N = X, S, len(X)
        self._importance = np.zeros(X.shape[1])
        self.root_ = self._grow(np.arange(len(X)), depth=0)
        del self._X, self._S
        if self.ccp_alpha > 0:
            self._prune(self.ccp_alpha)
        self._compute_importances()
        return self

    def _grow(self, idx, depth):
        # bikin node, cek perlu dipecah ga, kalo iya cari split terbaik terus ulang ke kiri & kanan
        s = self._S[idx].sum(axis=0)
        n = len(idx)
        imp_sum = self._impurity_sum(s[None])[0]
        node = Node(self._leaf_value(s), n, imp_sum / n, depth)
        if (self.max_depth is not None and depth >= self.max_depth) or n < self.min_samples_split \
                or n < 2 * self.min_samples_leaf or imp_sum <= 1e-12:
            return node
        split = self._best_split(idx, s, imp_sum)
        if split is None:
            return node
        feature, threshold, categories, seen, missing_left, gain, go_left = split
        if gain / self._N < self.min_impurity_decrease:
            return node
        node.feature, node.threshold, node.categories, node.seen = feature, threshold, categories, seen
        node.missing_left, node.gain = missing_left, gain
        node.left = self._grow(idx[go_left], depth + 1)
        node.right = self._grow(idx[~go_left], depth + 1)
        return node

    def _best_split(self, idx, s_total, parent_imp):
        # tiap fitur diurutin sekali, terus cumsum biar semua ambang dicek sekaligus (ga satu-satu)
        X, S = self._X[idx], self._S[idx]
        leaf = self.min_samples_leaf
        best = None  # (gain, feature, kunci_split, missing_left)
        for j in range(X.shape[1]):
            x = X[:, j]
            miss = np.isnan(x)
            if miss.all():
                continue
            xm, Sm = x[~miss], S[~miss]
            s_miss = S[miss].sum(axis=0)
            is_cat = j in self.categories_
            if is_cat:
                # kategori diurutin dari rata-rata target, abis itu anggep aja angka
                kode = xm.astype(int)
                urutan = self._category_order(kode, Sm, len(self.categories_[j]))
                xm = urutan[kode].astype(float)
            order = np.argsort(xm, kind='mergesort')
            xs, Ss = xm[order], Sm[order]
            ada_kosong = miss.any()
            # motongnya cuma di antara 2 nilai yang beda. Kalo ada NaN, ada 1 kandidat tambahan:
            # yang keisi semua ke kiri, yang kosong semua ke kanan
            valid = np.append(xs[:-1] < xs[1:], ada_kosong)
            if not valid.any():
                continue
            left = np.cumsum(Ss, axis=0)
            right = Ss.sum(axis=0) - left
            for missing_left in ((True, False) if ada_kosong else (True,)):  # NaN coba ke kiri, terus ke kanan
                L = left + s_miss if missing_left else left
                R = right if missing_left else right + s_miss
                nL, nR = self._count(L), self._count(R)
                ok = valid & (nL >= leaf) & (nR >= leaf)
                if not ok.any():
                    continue
                child = self._impurity_sum(L) + self._impurity_sum(R)
                child = np.where(ok, child, np.inf)
                i = int(np.argmin(child))
                gain = parent_imp - child[i]
                if best is None or gain > best[0] + 1e-12:
                    ml = missing_left if ada_kosong else bool(nL[i] >= nR[i])  # ga ada NaN: lempar ke cabang yang gede
                    if is_cat:
                        kunci = ('cat', urutan, xs[i])
                    elif i == len(xs) - 1:
                        kunci = ('num', np.inf)               # kandidat "keisi vs kosong"
                    else:
                        kunci = ('num', (xs[i] + xs[i + 1]) / 2.0)
                    best = (gain, j, kunci, ml)
        if best is None or best[0] <= 1e-12:
            return None
        gain, j, kunci, ml = best
        seen = None
        if kunci[0] == 'cat':
            urutan, batas = kunci[1], kunci[2]
            x = X[:, j]
            seen = frozenset(int(k) for k in np.unique(x[~np.isnan(x)]))
            categories = frozenset(int(k) for k in np.flatnonzero(urutan <= batas)) & seen
            threshold = None
        else:
            categories, threshold = None, kunci[1]
        go_left = self._go_left(X[:, j], threshold, categories, ml, seen)
        return j, threshold, categories, seen, ml, gain, go_left

    def _category_order(self, kode, S, n_cat):
        # ranking kategori dari rata-rata target (klasifikasi: proporsi kelas terakhir)
        if self.task == 'regression':
            jumlah = np.bincount(kode, weights=S[:, 0], minlength=n_cat)
            skor = np.bincount(kode, weights=S[:, 1], minlength=n_cat)
        else:
            jumlah = np.bincount(kode, weights=S.sum(axis=1), minlength=n_cat)
            skor = np.bincount(kode, weights=S[:, -1], minlength=n_cat)
        rata = np.where(jumlah > 0, skor / np.maximum(jumlah, 1), np.inf)  # kategori yang ga muncul taro paling ujung
        urutan = np.empty(n_cat, dtype=int)
        urutan[np.argsort(rata, kind='mergesort')] = np.arange(n_cat)
        return urutan

    @staticmethod
    def _go_left(x, threshold, categories, missing_left, seen=None):
        miss = np.isnan(x)
        if categories is not None:
            kiri = np.isin(x, list(categories))
            if seen is not None:
                miss = miss | ~np.isin(x, list(seen))   # kategori yang belom pernah nyampe sini, anggep NaN
        else:
            with np.errstate(invalid='ignore'):
                kiri = x <= threshold
        return np.where(miss, missing_left, kiri)

    # ------------------------------------------------------------ pruning

    def _internal_nodes(self, node=None):
        node = node or self.root_
        if node.is_leaf:
            return []
        return [node] + self._internal_nodes(node.left) + self._internal_nodes(node.right)

    def _weakest_links(self):
        # g(t) = (R(t) - R(T_t)) / (jumlah daun T_t - 1), intinya "impurity yang dihemat per daun tambahan"
        # g(t) kecil = cabangnya ga terlalu guna
        hasil = []

        def kunjungi(node):
            r_node = node.n * node.impurity / self.n_train_
            if node.is_leaf:
                return r_node, 1
            rl, ll = kunjungi(node.left)
            rr, lr = kunjungi(node.right)
            r_sub, daun = rl + rr, ll + lr
            hasil.append(((r_node - r_sub) / (daun - 1), node))
            return r_sub, daun

        kunjungi(self.root_)
        return hasil

    def _prune(self, alpha):
        # potong node yang g(t)-nya paling kecil, ulang terus selama g(t) <= alpha
        self.n_train_ = self.root_.n
        while not self.root_.is_leaf:
            links = self._weakest_links()
            g_min = min(g for g, _ in links)
            if g_min > alpha + 1e-15:
                break
            for g, node in links:
                if g <= g_min + 1e-15:
                    node.left = node.right = None
                    node.feature = node.threshold = node.categories = node.seen = None
                    node.gain = 0.0

    def cost_complexity_pruning_path(self, X, y):
        """List alpha tempat pohonnya berubah, buat nyari ccp_alpha yang pas."""
        model = copy.deepcopy(self)
        model.ccp_alpha = 0.0
        model.fit(X, y)
        model.n_train_ = model.root_.n
        alphas = [0.0]
        while not model.root_.is_leaf:
            links = model._weakest_links()
            g_min = max(min(g for g, _ in links), 0.0)
            alphas.append(g_min)
            model._prune(g_min)
        return np.array(alphas)

    # ---------------------------------------------------------- prediksi

    def _leaf_values(self, X):
        X = self._encode(X, fit=False)
        if self.task == 'regression':
            out = np.empty(len(X))
        else:
            out = np.empty((len(X), len(self.classes_)))

        def turun(node, idx):
            # semua baris dibagi kiri/kanan sekaligus, ga diturunin satu-satu biar cepet
            if len(idx) == 0:
                return
            if node.is_leaf:
                out[idx] = node.value
                return
            kiri = self._go_left(X[idx, node.feature], node.threshold, node.categories, node.missing_left, node.seen)
            turun(node.left, idx[kiri])
            turun(node.right, idx[~kiri])

        turun(self.root_, np.arange(len(X)))
        return out

    def predict_proba(self, X):
        if self.task != 'classification':
            raise AttributeError('predict_proba hanya untuk klasifikasi')
        return self._leaf_values(X)

    def predict(self, X):
        v = self._leaf_values(X)
        if self.task == 'regression':
            return v
        return self.classes_[np.argmax(v, axis=1)]

    # ------------------------------------------------------------ info pohon

    def _compute_importances(self):
        imp = np.zeros(self.n_features_in_)
        for node in self._internal_nodes():
            imp[node.feature] += node.gain
        total = imp.sum()
        self.feature_importances_ = imp / total if total > 0 else imp

    def get_depth(self):
        def d(node):
            return 0 if node.is_leaf else 1 + max(d(node.left), d(node.right))
        return d(self.root_)

    def get_n_leaves(self):
        def h(node):
            return 1 if node.is_leaf else h(node.left) + h(node.right)
        return h(self.root_)

    def describe_split(self, node):
        # aturan split jadi teks, misal "usia_domain <= 120.5" atau "posisi_utama in {Kiper}"
        nama = self.feature_names_[node.feature]
        if node.categories is not None:
            kat = self.categories_[node.feature]
            isi = ', '.join(kat[k] for k in sorted(node.categories))
            aturan = f'{nama} in {{{isi}}}'
        else:
            aturan = f'{nama} <= {node.threshold:.4g}'
        return aturan + (' (kosong ke kiri)' if node.missing_left else ' (kosong ke kanan)')

    def describe_leaf(self, node):
        if self.task == 'regression':
            return f'nilai = {node.value:.3f}'
        k = int(np.argmax(node.value))
        return f'kelas = {self.classes_[k]} (p = {node.value[k]:.2f})'

    def export_text(self, max_depth=None):
        baris = []

        def tulis(node, indent):
            if node.is_leaf or (max_depth is not None and node.depth >= max_depth):
                baris.append(f'{indent}|--- {self.describe_leaf(node)} [n={node.n}]')
                return
            baris.append(f'{indent}|--- {self.describe_split(node)} [n={node.n}]')
            tulis(node.left, indent + '|   ')
            baris.append(f'{indent}|--- selain itu')
            tulis(node.right, indent + '|   ')

        tulis(self.root_, '')
        return '\n'.join(baris)
