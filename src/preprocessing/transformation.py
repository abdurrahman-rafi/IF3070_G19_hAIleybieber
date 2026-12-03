# cleaning, transformasi, dan encoding buat dataset phishing dan bola
import numpy as np
import pandas as pd


# umum

class MedianImputer:
    # isi nilai kosong pakai median dari train
    def fit(self, X, y=None):
        self.medians_ = X.median(numeric_only=True)
        return self

    def transform(self, X):
        return X.fillna(self.medians_)


class OutlierClipper:
    # potong nilai ekstrem ke batas kuantil train, kolom biner gak disentuh
    def __init__(self, lower=0.01, upper=0.99, cols=None):
        self.lower = lower
        self.upper = upper
        self.cols = cols

    def fit(self, X, y=None):
        cols = self.cols if self.cols is not None else X.columns
        cols = [c for c in cols if X[c].nunique() > 2]
        self.low_ = X[cols].quantile(self.lower)
        self.high_ = X[cols].quantile(self.upper)
        return self

    def transform(self, X):
        X = X.copy()
        cols = self.low_.index
        X[cols] = X[cols].clip(lower=self.low_, upper=self.high_, axis=1)
        return X


class StandardScaler:
    # z score pakai mean dan std train
    def fit(self, X, y=None):
        self.mean_ = X.mean()
        self.std_ = X.std(ddof=0).replace(0, 1.0)  # biar gak bagi nol
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


class MinMaxScaler:
    # skala ke 0 sampai 1 pakai min max train
    def fit(self, X, y=None):
        self.min_ = X.min()
        self.range_ = (X.max() - X.min()).replace(0, 1.0)
        return self

    def transform(self, X):
        return (X - self.min_) / self.range_


# phishing

class Log1pTransformer:
    # log(1 + x) buat kolom yang miring, kolomnya dipilih dari skewness train
    def __init__(self, skew_threshold=1.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        self.cols_ = []
        for c in X.columns:
            s = X[c].dropna()
            if s.nunique() > 2 and s.min() >= 0 and abs(s.skew()) > self.skew_threshold:
                self.cols_.append(c)
        return self

    def transform(self, X):
        X = X.copy()
        X[self.cols_] = np.log1p(X[self.cols_].clip(lower=0))
        return X


class DataErrorFixer:
    # benerin nilai yang gak masuk akal, gak ada statistik yang dipelajari
    def __init__(self, sentinel_cols, ratio_cols, percent_cols):
        self.sentinel_cols = sentinel_cols
        self.ratio_cols = ratio_cols
        self.percent_cols = percent_cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.sentinel_cols:
            kosong = X[c] == -1
            X[c + '_unknown'] = kosong.astype(float)  # infonya tetap disimpan
            X.loc[kosong, c] = np.nan
        X[self.ratio_cols] = X[self.ratio_cols].clip(0, 1)
        X[self.percent_cols] = X[self.percent_cols].clip(0, 100)
        return X


class AttributeConstructor:
    # fitur turunan dari fitur yang udah ada
    karakter_spesial = ['jumlah_tanda_hubung', 'jumlah_at', 'jumlah_tanda_tanya', 'jumlah_dan',
                        'jumlah_sama_dengan', 'jumlah_garis_bawah', 'jumlah_tilde', 'jumlah_persen',
                        'jumlah_bintang', 'jumlah_titik_dua', 'jumlah_koma', 'jumlah_titik_koma',
                        'jumlah_dolar', 'jumlah_spasi']
    tanda_bahaya = ['alamat_ip', 'domain_punycode', 'port_nonstandar', 'tld_di_path', 'tld_di_subdomain',
                    'subdomain_abnormal', 'awalan_akhiran', 'domain_acak', 'layanan_pemendek', 'tld_mencurigakan']

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['rasio_host_url'] = X['panjang_hostname'] / X['panjang_url'].where(X['panjang_url'] > 0)
        X['jumlah_karakter_spesial'] = X[self.karakter_spesial].sum(axis=1, min_count=1)
        X['jumlah_tanda_bahaya'] = X[self.tanda_bahaya].sum(axis=1)
        return X


# bola

KIPER = ['kiper_menyelam', 'kiper_menangkap', 'kiper_menendang', 'kiper_posisi', 'kiper_refleks']
META = ['potensi', 'nilai_pasar', 'gaji', 'usia', 'tinggi_cm', 'berat_kg', 'level_liga', 'kaki_lemah',
        'gerakan_skill', 'reputasi_internasional', 'klausul_pelepasan']
SKILL = ['umpan_silang', 'penyelesaian', 'akurasi_sundulan', 'umpan_pendek', 'tendangan_voli', 'skill_dribel',
         'lengkung_bola', 'akurasi_tendangan_bebas', 'umpan_panjang', 'kontrol_bola', 'akselerasi',
         'kecepatan_sprint', 'kelincahan', 'reaksi', 'keseimbangan', 'kekuatan_tembakan', 'lompatan', 'stamina',
         'kekuatan', 'tembakan_jarak_jauh', 'agresivitas', 'intersepsi', 'posisi_mental', 'visi', 'penalti',
         'ketenangan', 'kesadaran_menjaga', 'tekel_berdiri', 'tekel_meluncur']
UANG = ['nilai_pasar', 'gaji', 'klausul_pelepasan']

class DropCols:
    # buang kolom yang gak dipakai
    def __init__(self, cols):
        self.cols = list(cols)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.cols if c in X.columns])


class BolaErrorFixer:
    # benerin nilai yang gak masuk akal
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['level_liga'] = X['level_liga'].round().clip(1, 4)  # harusnya bulat 1 sampai 4
        X[SKILL + KIPER] = X[SKILL + KIPER].clip(0, 99)
        X[UANG] = X[UANG].clip(lower=0)
        X['bentuk_badan'] = X['tipe_badan'].str.split(' ').str[0]  # ambil kurus, normal, kekar, unik
        return X.drop(columns=['tipe_badan'])


class PositionImputer:
    # posisi kosong ditebak dari pola atributnya, pakai centroid tiap posisi di train
    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        self.medians_ = X[self.cols].median()
        ada = X['posisi_utama'].notna()
        self.centroids_ = self._profil(X[ada]).groupby(X.loc[ada, 'posisi_utama']).mean()
        return self

    def _profil(self, X):
        A = X[self.cols].fillna(self.medians_)
        return A.sub(A.mean(axis=1), axis=0)  # dikurangi rata rata biar yang dibandingin polanya, bukan levelnya

    def transform(self, X):
        X = X.copy()
        X['posisi_utama'] = X['posisi_utama'].astype(object)
        kosong = X['posisi_utama'].isna()
        X['posisi_ditebak'] = kosong.astype(float)
        if kosong.any():
            P = self._profil(X[kosong]).values
            jarak = ((P[:, None, :] - self.centroids_.values[None]) ** 2).sum(axis=2)
            X.loc[kosong, 'posisi_utama'] = self.centroids_.index[jarak.argmin(axis=1)]
        return X


class LogUang:
    # nilai pasar, gaji, klausul di log biar hubungannya ke rating lebih linear
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[UANG] = np.log1p(X[UANG])
        return X


class CategoricalEncoder:
    # one hot posisi dan bentuk badan, kaki dominan jadi 0/1
    # kategori diambil dari train, yang gak dikenal jadi nol semua
    def fit(self, X, y=None):
        self.posisi_ = sorted(X['posisi_utama'].dropna().unique())
        self.badan_ = sorted(X['bentuk_badan'].dropna().unique())
        return self

    def transform(self, X):
        X = X.copy()
        for p in self.posisi_:
            X['pos_' + p.lower().replace(' ', '_')] = (X['posisi_utama'] == p).astype(float)
        for b in self.badan_:
            X['badan_' + b.lower()] = (X['bentuk_badan'] == b).astype(float)
        X['kaki_kiri'] = (X['kaki_dominan'] == 'Kiri').astype(float)
        return X.drop(columns=['posisi_utama', 'bentuk_badan', 'kaki_dominan'])


class BolaAttributeConstructor:
    # fitur turunan
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['rata_kiper'] = X[KIPER].mean(axis=1)
        X['top5_skill'] = np.sort(X[SKILL].values, axis=1)[:, -5:].mean(axis=1)  # rating biasanya ditentukan skill andalan
        X['rata_skill'] = X[SKILL].mean(axis=1)
        X['usia_kuadrat'] = X['usia'] ** 2  # rating naik pas muda terus turun pas tua
        X['selisih_potensi'] = X['potensi'] - X['top5_skill']
        X['bmi'] = X['berat_kg'] / (X['tinggi_cm'] / 100) ** 2
        return X


class PositionInteraction:
    # tiap atribut dikali penanda posisi, jadi bobot atributnya bisa beda per posisi
    # kiper_cuma_kiper=True: atribut kiper cuma dikali penanda posisi kiper (dipakai BolaPreparation / versi baru)
    # default False biar pipeline versi lama tetep sama persis kayak sebelumnya
    def __init__(self, kiper_cuma_kiper=False):
        self.kiper_cuma_kiper = kiper_cuma_kiper

    def fit(self, X, y=None):
        self.pos_cols_ = [c for c in X.columns if c.startswith('pos_')]
        return self

    def transform(self, X):
        parts = [X]
        for p in self.pos_cols_:
            base = X[SKILL + KIPER] if (p == 'pos_kiper' or not self.kiper_cuma_kiper) else X[SKILL]
            inter = base.mul(X[p], axis=0)
            inter.columns = [f'{c}_x_{p}' for c in base.columns]
            parts.append(inter)
        return pd.concat(parts, axis=1)
