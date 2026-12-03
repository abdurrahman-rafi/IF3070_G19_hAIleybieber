"""
Naive Bayes from scratch, ngikutin salindia kuliah IF3070 (Bayesian Learning / Naive Bayes).

Model nyari kelas dengan P(vj) * prod P(ai | vj), semua atribut dianggep saling bebas kalo kelasnya diketahui.
Tambahan di luar salindia:
- Laplace smoothing (alpha) biar gak ada probabilitas 0.
- Fitur dengan nilai unik banyak dibagi jadi bin kuantil, terus diperlakukan kayak atribut kategorikal.
- Perkalian probabilitas diganti jumlah log biar gak underflow.
- NaN dilewatin pas hitung, jadi gak ikut ngasih suara.
"""
import json

import numpy as np


class NaiveBayes:
    def __init__(self, alpha = 1.0, n_bins= 10, max_categories=20):
        #inisialisasi untuk menghitung probabilitas pada data
        #max_categories: berfungsi untuk menentukan apakah suatu fitur kontinu atau kategori. Nilai 20 digunakan berdasarkan benchmark jumlah nilai untik pada data
        #n_bins: banyaknya potongan pada sebuah fitur yang bernilai kontinu
        #alpha: laplace smoothing untuk mencegah probabilitas bernilai 0
        if alpha <= 0:
            raise ValueError('alpha harus positif')
        if n_bins < 1 or max_categories < 1:
            raise ValueError('n_bins dan max_categories harus >= 1')
        self.alpha = alpha
        self.n_bins = n_bins
        self.max_categories = max_categories

    def fit(self, X, y):
        # hitung prior tiap kelas, terus tabel P(nilai | kelas) per fitur (disimpen dalam bentuk log)
        X = self._check_X(X) #X ini merupakan tabel fitur (matriks 2 dimensi) (baris= data, kolom= fitur)
        y = np.asarray(y).ravel() #y ini nilai vektor yang menunjukkan target
        if len(X) != len(y): #setiap X harus memiliki tepat satu y
            raise ValueError('Jumlah baris X dan panjang y harus sama')

        self.classes_ = np.unique(y) #mengambil nilai di y
        n_kelas, n_fitur = len(self.classes_), X.shape[1] #n_kelas ini isi jumlah kelas (target), n_fitur: jumlah kolom X
        y_idx = np.searchsorted(self.classes_, y) #mencari posisi dimana nilai sudah tersimpan di daftar yang terurut
        jumlah_kelas = np.bincount(y_idx, minlength = n_kelas).astype(float)
        self.log_prior_ = np.log(jumlah_kelas/len(X))
        self.feature_spec_ = []
        self.log_likelihood_ = []

        for i in range (n_fitur):
            kolom = X[:, i] #mengambil kolom ke-i dari semua baris
            ada = ~np.isnan(kolom) #tanda ~ membalik true dan false (np.isnan memberi true untuk nilai yang NaN) 
            nilai_unik = np.unique(kolom[ada]) #mengambil nilai yang tidak kosong aja san unik akan mengambil nilai-nilai yang beda

            # nilai unik sedikit dianggep diskrit, selebihnya dibagi bin kuantil
            if len(nilai_unik) <= self.max_categories: #kalo nilai uniknya < dari max categories yang udah di set berarti dia masuk ke tipe kategori dan daftar nilainya dicatat
                spec = {'tipe' : 'diskrit', 'nilai' : nilai_unik.tolist()}
            else: #kalo ga dia mengajtifkan bin, jadi nanti bakal ada pengelompokan nilai di fitur ini
                kuantil = np.linspace (0, 1, self.n_bins + 1)[1: -1]
                batas = np.unique(np.quantile(kolom[ada], kuantil))
                spec = {'tipe' : 'bin', 'batas': batas.tolist()}

            kat = self._ke_kategori(kolom, spec) #nomor kategori untuk setiap baris, mengelompokkan nilai pada fitur
            n_kat = self._jumlah_kategori(spec)

            # kolom terakhir buat nilai yang gak pernah keliatan pas training
            hitung = np.zeros((n_kelas, n_kat + 1))
            valid = kat >= 0
            np.add.at(hitung, (y_idx[valid], kat[valid]), 1)

            total_kelas = hitung.sum(axis = 1, keepdims = True)
            # Laplace smoothing: P = (hitung + alpha) / (total + alpha * jumlah kategori)
            prob = (hitung + self.alpha)/(total_kelas + self.alpha * (n_kat + 1))

            self.feature_spec_.append(spec)
            self.log_likelihood_.append(np.log(prob))

        self.n_features_in_ = n_fitur
        return self

    def _joint_log_likelihood(self, X):
        # log P(vj) + jumlah log P(ai | vj) per baris, NaN gak ditambahin
        self._check_fitted()
        X = self._check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f'Model dilatih dengan {self.n_features_in_} fitur, tetapi X punya {X.shape[1]}')

        jll = np.tile(self.log_prior_, (len(X), 1))

        for i in range (self.n_features_in_):
            spec = self.feature_spec_[i]
            kat = self._ke_kategori(X[:, i], spec)
            ada = kat >= 0

            jll[ada] += self.log_likelihood_[i][:, kat[ada]].T
        return jll

    def predict_proba(self, X):
        # skor dikurangi nilai max dulu (log-sum-exp trick) biar exp-nya stabil
        jll = self._joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)

        skor = np.exp(jll)
        return skor/skor.sum(axis=1, keepdims=True)

    def predict(self, X, threshold = None):
        # tanpa threshold pilih kelas dengan proba tertinggi, biner boleh pake threshold sendiri
        proba = self.predict_proba(X)
        if threshold is None:
            return self.classes_[np.argmax(proba, axis = 1)]
        if len(self.classes_) !=2:
            raise ValueError('threshold hanya untuk klasifikasi biner')

        return self.classes_[(proba[:, 1] >= threshold).astype(int)]

    def get_params(self):
        return{'alpha' : self.alpha, 'n_bins' : self.n_bins, 'max_categories': self.max_categories}

    def save(self, path):
        # disimpen jadi JSON (tabel log-probabilitas aja), jadi gak tergantung versi python
        self._check_fitted()
        data = {
            'params' : self.get_params(),
            'classes' : self.classes_.tolist(),
            'log_prior' : self.log_prior_.tolist(),
            'feature_spec' : self.feature_spec_,
            'log_likelihood': [t.tolist() for t in self.log_likelihood_],
        }
        with open(path, 'w') as f:
            json.dump(data,f)

    @classmethod
    def load(cls,path):
        with open(path) as f:
            data = json.load(f)
        model = cls(**data['params'])
        model.classes_ = np.array(data['classes'])
        model.log_prior_ = np.array(data['log_prior'])
        model.feature_spec_ = data['feature_spec']
        model.log_likelihood_ = [np.array(t) for t in data ['log_likelihood']]
        model.n_features_in_ = len(model.feature_spec_)
        return model

    @staticmethod
    def _jumlah_kategori(spec):
        # jumlah kategori yang dikenal fitur ini (belum termasuk kategori 'tidak dikenal')
        return len(spec['nilai']) if spec ['tipe'] == 'diskrit' else len (spec['batas']) + 1

    def _ke_kategori(self, kolom, spec):
        # ubah nilai jadi indeks kategori, -1 buat NaN, indeks terakhir buat nilai yang belum pernah dilihat
        kat = np.full(len(kolom), -1, dtype=int)
        ada = ~np.isnan(kolom)
        n_kat = self._jumlah_kategori(spec)
        if spec['tipe'] == 'bin':
            kat[ada] = np.searchsorted(np.asarray(spec['batas']), kolom [ada], side = 'right')
        else:
            nilai = np.asarray(spec['nilai'])
            if len(nilai) == 0:
                kat[ada] = n_kat
            else:
                pos = np.clip(np.searchsorted(nilai, kolom[ada]), 0, len(nilai) - 1)
                cocok = nilai[pos] == kolom[ada]
                kat[ada] = np.where(cocok, pos, n_kat)
        return kat

    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=np.float64)
        return X.reshape(-1,1) if X.ndim == 1 else X

    def _check_fitted(self):
        if not hasattr(self, 'log_likelihood_'):
            raise RuntimeError('Model belum di fit, panggil fit(X, y) terlebih dahulu')