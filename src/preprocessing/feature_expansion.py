#Ini buat nambahin kolom baru ke data sebelum masuk ke logistic regression, modelnya sendiri ga diubah sama sekali
#Masalahnya logistic regression tu model linear, jadi cuma bisa bikin 1 garis lurus pemisah, ga bisa nangkep pola kombinasi antar fitur
#Triknya kita bikin sendiri fitur kombinasinya:
#1. Kuadrat (x^2) -> biar bisa nangkep pola "kekecilan atau kegedean sama-sama mencurigakan", misal url super pendek sama super panjang
#2. Interaksi (xi * xj) -> biar bisa nangkep pola kek "hyperlinknya banyak TAPI domainnya baru = curiga"
#Buat modelnya x^2 sama xi*xj tu cuma fitur biasa, jadi tetep z = w1*x1 + ... + b, cuma suku penjumlahannya makin banyak (namanya polynomial features / basis expansion)
#Hati-hati kalau fiturnya kebanyakan malah overfitting, dari CV top_k 30 paling bagus, kalau semua fitur (86) diinteraksiin AUC malah anjlok
# Referensi:
# scikit-learn, "PolynomialFeatures," scikit-learn documentation. [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html

from itertools import combinations

import numpy as np


class FeatureExpander: #sama kek class logreg, ada fit sama transform biar fitnya cuma di train, val/test cuma di-transform (biar ga leakage)

    def __init__(self, top_k=15, squares=True, interactions=True): #nilai default yess
        self.top_k = top_k #berapa fitur teratas (korelasi paling kuat sama target) yang diinteraksiin
        self.squares = squares #nambahin fitur kuadrat atau ngga
        self.interactions = interactions #nambahin fitur interaksi atau ngga

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64) #nyeragamin fitur jadi array numpy
        y = np.asarray(y, dtype=np.float64).ravel() #nyeragamin label jadi array numpy 1D

        self.square_cols_ = [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 2] #kolom yang dikuadratin cuma yang bukan biner, soalnya 0^2 = 0 dan 1^2 = 1 jadi kolom biner kalau dikuadratin hasilnya sama aja gaada faedahnya

        xc = X - X.mean(axis=0) #tiap fitur dikurangin rata-ratanya
        yc = y - y.mean() #label dikurangin rata-ratanya
        denom = np.sqrt((xc ** 2).sum(axis=0)) * np.sqrt((yc ** 2).sum()) #penyebut rumus korelasi pearson
        corr = np.divide(xc.T @ yc, denom, out=np.zeros(X.shape[1]), where=denom > 0) #korelasi tiap fitur sama target (-1 sampe 1), kalau penyebutnya 0 (fiturnya isinya sama semua) korelasinya diisi 0 biar ga error bagi 0
        self.top_cols_ = list(np.argsort(-np.abs(corr))[:self.top_k]) #ambil top_k fitur yang korelasinya paling kuat (pake abs soalnya korelasi negatif kuat juga penting)
        self.pairs_ = list(combinations(sorted(self.top_cols_), 2)) #semua pasangan dari fitur teratas, misal 30 fitur -> 30*29/2 = 435 pasangan

        Z = self._build(X) #bikin fitur lengkapnya (asli + kuadrat + interaksi)
        self.mean_ = Z.mean(axis=0) #simpen rata-rata tiap kolom dari train buat standardisasi
        self.std_ = Z.std(axis=0) #simpen standar deviasi tiap kolom dari train buat standardisasi
        self.std_[self.std_ == 0] = 1.0 #kalau std-nya 0 diganti 1 biar ga error bagi 0
        return self
    #kenapa distandardisasi lagi? soalnya hasil perkalian fitur skalanya beda-beda, padahal gradient descent sama regularisasi butuh skala yang seragam

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (self._build(X) - self.mean_) / self.std_ #bikin fitur baru terus distandardisasi pake mean sama std dari TRAIN, bukan dari data ini sendiri (biar ga leakage)

    def fit_transform(self, X, y): #shortcut fit terus transform sekaligus, cuma dipake buat data train
        return self.fit(X, y).transform(X)

    def _build(self, X): #nyusun fitur akhirnya urutannya [fitur asli | kuadrat | interaksi]
        parts = [X]
        if self.squares:
            parts.append(X[:, self.square_cols_] ** 2) #fitur kuadrat
        if self.interactions and self.pairs_: #pairs_ dicek juga soalnya kalau top_k < 2 gaada pasangannya
            parts.append(np.column_stack([X[:, i] * X[:, j] for i, j in self.pairs_])) #fitur interaksi, tiap pasangan dikali terus disusun jadi kolom-kolom
        return np.hstack(parts) #gabungin semua bagian ke samping jadi 1 matriks

    def get_feature_names(self, names): #bikin nama buat tiap fitur baru, misal 'panjang_url^2' atau 'indeks_google x jumlah_hyperlink', buat error analysis biar keliatan fitur kombinasi mana yang paling ngaruh
        out = list(names)
        if self.squares:
            out += [f'{names[j]}^2' for j in self.square_cols_]
        if self.interactions and self.pairs_:
            out += [f'{names[i]} x {names[j]}' for i, j in self.pairs_]
        return out
