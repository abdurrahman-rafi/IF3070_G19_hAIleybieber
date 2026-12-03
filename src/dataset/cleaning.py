import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ..preprocessing.dimensionality_reduction import PCA, n_components_for
from ..preprocessing.feature_selection import FeatureSelector
from ..preprocessing.pipeline import percent_cols, ratio_cols, sentinel_cols
from .loader import load_data, load_sample_submission
from .row_cleaning import hapus_duplikat, seleksi_record
from ..preprocessing.transformation import (KIPER, META, SKILL, UANG, AttributeConstructor, BolaAttributeConstructor,
                                            DataErrorFixer, DropCols, Log1pTransformer, LogUang, MedianImputer,
                                            MinMaxScaler, PositionImputer, PositionInteraction, StandardScaler)

SEED = 42
TARGET = 'target'
ID = 'id'

# daftar langkah for checklist
LANGKAH = [
    ('1a', 'Pemilihan Data', 'Record selection'),
    ('1b', 'Pemilihan Data', 'Feature selection'),
    ('2a', 'Perbaikan Data', 'Mengisi missing values'),
    ('2b', 'Perbaikan Data', 'Perbaikan error'),
    ('2c', 'Perbaikan Data', 'Penanganan outlier'),
    ('2d', 'Perbaikan Data', 'Penghapusan duplikasi'),
    ('3a', 'Konstruksi Data', 'Transformasi data'),
    ('3b', 'Konstruksi Data', 'Encoding'),
    ('3c', 'Konstruksi Data', 'Dimensionality reduction'),
    ('4a', 'Integrasi Data', 'Data join'),
    ('4b', 'Integrasi Data', 'Append'),
]

# deteksi outlier

def iqr_bounds(s, k=1.5):
    # di bawah Q1 - 1.5 IQR atau di atas Q3 + 1.5 IQR
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def std_bounds(s, k=3):
    # di luar mean +- 3 std
    return s.mean() - k * s.std(), s.mean() + k * s.std()


def outlier_report(X, cols=None):
    # hitung outlier tiap kolom, kolom biner skip
    cols = [c for c in (cols if cols is not None else X.select_dtypes('number').columns) if X[c].nunique() > 2]
    rows = []
    for c in cols:
        s = X[c].dropna()
        lo, hi = iqr_bounds(s)
        lo3, hi3 = std_bounds(s)
        rows.append({'kolom': c, 'outlier_iqr': int(((s < lo) | (s > hi)).sum()),
                     'outlier_3std': int(((s < lo3) | (s > hi3)).sum())})
    return pd.DataFrame(rows).set_index('kolom').sort_values('outlier_iqr', ascending=False)


# 1b. feature selection

class VarianceFilter:
    # kolom yang isinya sama semua gak ada gunanya, buang
    def __init__(self, min_std=1e-8):
        self.min_std = min_std

    def fit(self, X, y=None):
        std = X.std(numeric_only=True)
        self.buang_ = std[std <= self.min_std].index.tolist()
        self.catatan_ = f'{len(self.buang_)} kolom konstan dibuang'
        return self

    def transform(self, X):
        return X.drop(columns=self.buang_)


# 2a. missing values

class MissingFlagger:
    # kolom yang banyak kosongnya dikasih penanda dulu sebelum diisi
    def __init__(self, min_rate=0.05):
        self.min_rate = min_rate

    def fit(self, X, y=None):
        rate = X.isna().mean()
        self.cols_ = [c for c in rate.index if rate[c] >= self.min_rate and c + '_unknown' not in X.columns]
        self.catatan_ = f'penanda _kosong buat {self.cols_}'
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[c + '_kosong'] = X[c].isna().astype(float)
        return X


class RegressionImputer:
    # nilai kosong ditebak pakai regresi dari kolom yang korelasinya tinggi
    # kalau prediktor pertama kosong juga, coba prediktor berikutnya
    def __init__(self, min_corr=0.8, max_pred=3):
        self.min_corr = min_corr
        self.max_pred = max_pred

    def fit(self, X, y=None):
        num = X.select_dtypes('number')
        corr = num.corr().abs()
        self.models_ = {}
        for c in num.columns[num.isna().any()]:
            kandidat = corr[c].drop(c).dropna().sort_values(ascending=False)
            kandidat = kandidat[[num[k].nunique() > 2 for k in kandidat.index]]  # kolom 0/1 gak dipakai buat nebak
            kandidat = kandidat[kandidat >= self.min_corr].index[:self.max_pred]
            daftar = []
            for p in kandidat:
                ok = num[c].notna() & num[p].notna()
                lr = LinearRegression().fit(num.loc[ok, [p]], num.loc[ok, c])
                daftar.append((p, lr))
            if daftar:
                self.models_[c] = (daftar, num[c].min(), num[c].max())
        self.catatan_ = 'ditebak dari kolom pasangan: ' + ', '.join(
            f"{c}<-{[p for p, _ in d]}" for c, (d, _, _) in self.models_.items())
        return self

    def transform(self, X):
        X = X.copy()
        for c, (daftar, lo, hi) in self.models_.items():
            for p, lr in daftar:
                isi = X[c].isna() & X[p].notna()
                if isi.any():
                    X.loc[isi, c] = np.clip(lr.predict(X.loc[isi, [p]]), lo, hi)
        return X


class ModeImputer:
    # kolom kategori yang kosong diisi modus dari train
    def fit(self, X, y=None):
        cat = X.select_dtypes(exclude='number')
        self.modes_ = {c: cat[c].mode().iloc[0] for c in cat.columns if cat[c].notna().any()}
        return self

    def transform(self, X):
        return X.fillna(self.modes_)


class HeightFiller:
    # tipe_badan ada info tingginya, jadi tinggi_cm sama kelas_tinggi bisa saling ngisi
    bins = [-np.inf, 170, 185, np.inf]
    labels = ['170-', '170-185', '185+']

    def fit(self, X, y=None):
        self.median_ = X.groupby('kelas_tinggi')['tinggi_cm'].median()
        return self

    def transform(self, X):
        X = X.copy()
        dari_tinggi = pd.cut(X['tinggi_cm'], self.bins, labels=self.labels, right=False).astype(object)
        X['kelas_tinggi'] = X['kelas_tinggi'].fillna(dari_tinggi)
        X['tinggi_cm'] = X['tinggi_cm'].fillna(X['kelas_tinggi'].map(self.median_))
        return X


class BeratFiller:
    # berat kosong ditebak dari tinggi pakai regresi garis lurus dari train (korelasinya 0.73)
    # korelasinya di bawah 0.8 jadi gak kepilih RegressionImputer, tapi tetep jauh lebih masuk akal dari median
    def fit(self, X, y=None):
        ok = X['tinggi_cm'].notna() & X['berat_kg'].notna()
        self.slope_, self.intercept_ = np.polyfit(X.loc[ok, 'tinggi_cm'], X.loc[ok, 'berat_kg'], 1)
        self.catatan_ = f'berat = {self.slope_:.3f} x tinggi + {self.intercept_:.1f}'
        return self

    def transform(self, X):
        X = X.copy()
        isi = X['berat_kg'].isna() & X['tinggi_cm'].notna()
        X.loc[isi, 'berat_kg'] = self.slope_ * X.loc[isi, 'tinggi_cm'] + self.intercept_
        return X


class TanpaKlubFiller:
    # pemain tanpa klub (penanda tanpa_klub) gak punya liga sama gaji, jadi jangan diisi median
    # (sebelumnya level_liga keisi 1 = liga teratas, gaji keisi gaji median)
    # level_liga = 0 artinya "gak ada liga", gaji = 0 (udah di skala log, log1p(0) = 0)
    # bedanya sama pemain biasa tetep ketangkep sama kolom tanpa_klub
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        tk = X['tanpa_klub'] == 1
        X.loc[tk, 'level_liga'] = 0.0
        X.loc[tk, 'gaji'] = 0.0
        return X


# 2b. perbaikan error

class CategoricalCleaner:
    # rapihin teks kategori: spasi lebih, huruf besar kecil
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in X.select_dtypes(exclude='number').columns:
            if c == ID:
                continue
            s = X[c].astype('string').str.strip().str.replace(r'\s+', ' ', regex=True).str.title()
            X[c] = s.astype(object).where(s.notna(), np.nan)
        return X


class NonNegative:
    # jumlah sama panjang gak mungkin negatif
    def fit(self, X, y=None):
        self.cols_ = [c for c in X.select_dtypes('number').columns if c not in sentinel_cols]
        return self

    def transform(self, X):
        X = X.copy()
        X[self.cols_] = X[self.cols_].clip(lower=0)
        return X


class BolaErrorFix:
    # kayak BolaErrorFixer tapi kelas tinggi dari tipe_badan disimpen juga
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['level_liga'] = X['level_liga'].round().clip(1, 4)  # aslinya bulat 1 sampai 4, ada yang 1.00003
        X[SKILL + KIPER] = X[SKILL + KIPER].clip(0, 99)
        X[UANG] = X[UANG].clip(lower=0)
        # gaji 0 selalu barengan sama level_liga kosong, jadi ini pemain tanpa klub, bukan gajinya beneran 0
        # nilai 0-nya dijadiin kosong biar gak dipakai buat nebak nilai pasar
        X['tanpa_klub'] = ((X['gaji'] == 0) | X['level_liga'].isna()).astype(float)
        X.loc[X['gaji'] == 0, 'gaji'] = np.nan
        X.loc[X['nilai_pasar'] == 0, 'nilai_pasar'] = np.nan
        X.loc[~X['tinggi_cm'].between(140, 220), 'tinggi_cm'] = np.nan  # di luar ini pasti salah input
        X.loc[~X['berat_kg'].between(40, 130), 'berat_kg'] = np.nan
        X['bentuk_badan'] = X['tipe_badan'].str.split(' ').str[0]
        X['kelas_tinggi'] = X['tipe_badan'].str.extract(r'\((.*)\)', expand=False)
        return X.drop(columns=['tipe_badan'])


# 2c. outlier

class OutlierHandler:
    # outlier dihitung pakai IQR, terus di-clip
    # quantile: clip ke kuantil train, iqr: clip ke batas IQR, None: cuma dihitung, datanya gak diubah
    def __init__(self, lower=0.01, upper=0.99, cols=None, method='quantile'):
        self.lower = lower
        self.upper = upper
        self.cols = cols
        self.method = method

    def fit(self, X, y=None):
        cols = self.cols if self.cols is not None else X.select_dtypes('number').columns
        cols = [c for c in cols if X[c].nunique() > 2]
        self.laporan_ = outlier_report(X, cols)
        n = self.laporan_['outlier_iqr'].sum()
        if self.method is None:
            self.low_ = self.high_ = pd.Series(dtype=float)
            self.catatan_ = f'{n} nilai kedeteksi outlier (IQR) di {len(cols)} kolom, dibiarin (clip bikin skor turun)'
            return self
        if self.method == 'iqr':
            batas = {c: iqr_bounds(X[c].dropna()) for c in cols}
            self.low_ = pd.Series({c: b[0] for c, b in batas.items()})
            self.high_ = pd.Series({c: b[1] for c, b in batas.items()})
        else:
            self.low_ = X[cols].quantile(self.lower)
            self.high_ = X[cols].quantile(self.upper)
        self.catatan_ = f'{n} nilai kedeteksi outlier (IQR) di {len(cols)} kolom, di-clip ({self.method})'
        return self

    def transform(self, X):
        if self.low_.empty:
            return X
        X = X.copy()
        cols = self.low_.index
        X[cols] = X[cols].clip(lower=self.low_, upper=self.high_, axis=1)
        return X


# 3a. transformasi

class Discretizer:
    # angka dipotong jadi kategori pakai batas yang udah ditentuin
    # unknown_label: nilai kosong dikasih kategori sendiri (misal 'tidak_diketahui'), bukan ikut kategori lain
    def __init__(self, col, bins, labels, new_col, unknown_label=None):
        self.col = col
        self.bins = bins
        self.labels = labels
        self.new_col = new_col
        self.unknown_label = unknown_label

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[self.new_col] = pd.cut(X[self.col], self.bins, labels=self.labels, right=False).astype(object)
        if self.unknown_label is not None:
            X[self.new_col] = X[self.new_col].fillna(self.unknown_label)
        return X


class UrlLengthFixer:
    # panjang_url gak mungkin lebih pendek dari panjang_hostname (hostname itu bagian dari url)
    # dipasang setelah imputasi, soalnya median panjang_url (47) bisa lebih kecil dari hostname yang panjang
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        kurang = X['panjang_url'] < X['panjang_hostname']
        self.catatan_ = f'{int(kurang.sum())} baris panjang_url dinaikin ke panjang_hostname'
        X.loc[kurang, 'panjang_url'] = X.loc[kurang, 'panjang_hostname']
        return X


# 3b. encoding

class Encoder:
    # one hot buat kategori biasa, ordinal kalau ada urutannya, biner kalau cuma dua nilai
    # kategori yang gak ada di train jadi nol semua
    def __init__(self, onehot=None, ordinal=None, biner=None):
        self.onehot = onehot or {}
        self.ordinal = ordinal or {}
        self.biner = biner or {}

    def fit(self, X, y=None):
        self.kategori_ = {c: sorted(X[c].dropna().unique()) for c in self.onehot}
        return self

    def transform(self, X):
        X = X.copy()
        for c, prefix in self.onehot.items():
            for v in self.kategori_[c]:
                X[f"{prefix}_{str(v).lower().replace(' ', '_')}"] = (X[c] == v).astype(float)
        for c, urutan in self.ordinal.items():
            X[c] = X[c].map({v: i for i, v in enumerate(urutan)}).astype(float)
        for c, (nama, positif) in self.biner.items():
            X[nama] = (X[c] == positif).astype(float)
        return X.drop(columns=list(self.onehot) + list(self.biner))


# 3c. dimensionality reduction

class PCAReducer:
    # None: cuma ngecek butuh berapa komponen, datanya gak diubah
    # int: jumlah komponen, float < 1: ambil komponen sampai variansinya segitu
    def __init__(self, n_components=None, threshold=0.90):
        self.n_components = n_components
        self.threshold = threshold

    def fit(self, X, y=None):
        n90 = n_components_for(X, self.threshold)
        if self.n_components is None:
            self.pca_ = None
            self.catatan_ = (f'dicek: butuh {n90} dari {X.shape[1]} komponen buat {self.threshold:.0%} variansi, '
                             f'gak dipakai biar fiturnya tetap bisa dibaca (aktifin pakai pca=...)')
            return self
        n = self.n_components
        if isinstance(n, float) and n < 1:
            n = n_components_for(X, n)
        self.pca_ = PCA(n).fit(X)
        self.catatan_ = f'PCA {X.shape[1]} -> {n} komponen'
        return self

    def transform(self, X):
        if self.pca_ is None:
            return X
        Z = self.pca_.transform(X)
        Z.index = X.index
        return Z


# 4a. data join

POSISI_LINI = pd.DataFrame({
    'posisi_utama': ['Kiper', 'Bek Tengah', 'Bek Kanan', 'Bek Kiri', 'Gelandang Bertahan', 'Gelandang Tengah',
                     'Gelandang Serang', 'Gelandang Kanan', 'Gelandang Kiri', 'Penyerang Tengah',
                     'Penyerang Sayap Kanan', 'Penyerang Sayap Kiri'],
    'lini': ['Kiper', 'Bek', 'Bek', 'Bek', 'Gelandang', 'Gelandang', 'Gelandang', 'Gelandang', 'Gelandang',
             'Penyerang', 'Penyerang', 'Penyerang'],
})


class LiniJoiner:
    # posisi digabung ke lini (bek, gelandang, dll), terus tambahin median potensi per lini dari train
    def fit(self, X, y=None):
        tmp = X[['posisi_utama', 'potensi']].merge(POSISI_LINI, on='posisi_utama', how='left')
        self.tabel_lini_ = (tmp.groupby('lini')['potensi'].median()
                            .rename('median_potensi_lini').reset_index())
        self.catatan_ = 'left join posisi_utama -> lini, lalu lini -> median_potensi_lini (statistik train)'
        return self

    def transform(self, X):
        out = (X.merge(POSISI_LINI, on='posisi_utama', how='left')
               .merge(self.tabel_lini_, on='lini', how='left'))
        out.index = X.index  # merge ngereset index, balikin lagi
        out['lini'] = out['lini'].fillna('Gelandang')
        out['potensi_vs_lini'] = out['potensi'] - out['median_potensi_lini'].fillna(out['potensi'].median())
        return out.drop(columns='median_potensi_lini')


def join_submission(test_df, sample_sub):
    # cek id test sama sample_submission cocok, biar submisi gak salah baris
    gabung = sample_sub[[ID]].astype({ID: str}).merge(test_df[[ID]].astype({ID: str}), on=ID, how='outer',
                                                      indicator=True)
    return {
        'cocok': int((gabung['_merge'] == 'both').sum()),
        'cuma_di_sample': int((gabung['_merge'] == 'left_only').sum()),
        'cuma_di_test': int((gabung['_merge'] == 'right_only').sum()),
        'urutan_sama': bool((sample_sub[ID].astype(str).values == test_df[ID].astype(str).values).all())
        if len(sample_sub) == len(test_df) else False,
    }


# 4b. append

def append_train_test(train_df, test_df):
    # tumpuk train sama test buat dicek bareng
    return pd.concat([train_df.assign(_sumber='train'), test_df.assign(_sumber='test')],
                     axis=0, ignore_index=True)


# class utama

class DataPreparation:
    # dipakai phishing sama bola, sekalian nyatet tiap langkah buat checklist
    klasifikasi = True

    def __init__(self, scaler='standard', pca=None, outlier='quantile', max_missing=0.5, sample_frac=None,
                 seed=SEED):
        self.scaler = scaler
        self.pca = pca
        self.outlier = outlier
        self.max_missing = max_missing
        self.sample_frac = sample_frac
        self.seed = seed

    def _steps(self):
        raise NotImplementedError

    def _catat(self, kode, nama, berubah, info):
        self.laporan_[kode].append((nama, berubah, info))

    # 1a. pilih baris, train aja (isinya di row_cleaning.py biar dipakai pipeline juga)
    def pilih_record(self, df):
        df, info, berubah = seleksi_record(df, self.klasifikasi, self.max_missing, self.sample_frac, self.seed)
        self._catat('1a', 'seleksi record', berubah, info)
        return df

    # 2d. duplikat, train aja
    def hapus_duplikat(self, df):
        df, info, berubah = hapus_duplikat(df, self.klasifikasi)
        self._catat('2d', 'hapus duplikat', berubah, info)
        return df

    # 4b. cek train sama test
    def cek_append(self, train_df, test_df):
        semua = append_train_test(train_df, test_df)
        fitur = [c for c in test_df.columns if c != ID]
        bocor = int(semua.duplicated(subset=fitur, keep=False)[semua['_sumber'] == 'test'].sum())
        kat = semua.drop(columns=[ID, '_sumber']).select_dtypes(exclude='number').columns
        baru = {c: sorted(set(semua.loc[semua._sumber == 'test', c].dropna())
                          - set(semua.loc[semua._sumber == 'train', c].dropna())) for c in kat}
        baru = {c: v for c, v in baru.items() if v}
        self.append_ = semua
        info = (f'train {len(train_df)} + test {len(test_df)} = {len(semua)} baris, '
                f'{bocor} baris test kembar sama train, kategori baru di test: {baru or "gak ada"}')
        self._catat('4b', 'append train+test', False, info)  # cuma buat ngecek, datanya gak berubah

    def fit(self, train_df, test_df=None, sample_sub=None):
        self.laporan_ = {k: [] for k, _, _ in LANGKAH}
        if test_df is not None:
            self.cek_append(train_df, test_df)
        df = self.pilih_record(train_df.copy())
        df = self.hapus_duplikat(df)
        y = df[TARGET]
        X = df.drop(columns=[TARGET])

        self.steps_ = self._steps()
        for kode, nama, step in self.steps_:
            sebelum = X
            X = step.fit(X, y).transform(X)
            berubah, info = _bandingin(sebelum, X)
            catatan = getattr(step, 'catatan_', None)
            self._catat(kode, nama, berubah, f'{catatan}; {info}' if catatan else info)

        if test_df is not None and sample_sub is not None:
            hasil = join_submission(test_df, sample_sub)
            self._catat('4a', 'join id test ke sample_submission', False, str(hasil))

        self.feature_names_ = list(X.columns)
        self.X_train_ = X
        self.y_train_ = y.values.astype(int if self.klasifikasi else float)
        return self

    def transform(self, df, as_numpy=False):
        X = df.drop(columns=[TARGET], errors='ignore')
        for _, _, step in self.steps_:
            X = step.transform(X)
        X = X[self.feature_names_]
        return np.asarray(X, dtype=np.float64) if as_numpy else X

    def fit_transform(self, train_df, test_df=None, sample_sub=None, as_numpy=False):
        # balikin train yang udah bersih sama targetnya
        self.fit(train_df, test_df, sample_sub)
        X = np.asarray(self.X_train_, dtype=np.float64) if as_numpy else self.X_train_
        return X, self.y_train_

    def checklist(self, tampilkan=True):
        # ✅ udah, ☑️ udah dicek tapi gak ada yang diubah, ❌ belum
        rows = []
        for kode, tahap, langkah in LANGKAH:
            isi = self.laporan_.get(kode, [])
            status = '❌' if not isi else ('✅' if any(b for _, b, _ in isi) else '☑️')
            ket = ' | '.join(f'{n}: {i}' for n, _, i in isi) or 'belum dikerjain'
            rows.append({'kode': kode, 'tahap': tahap, 'langkah': langkah, 'status': status, 'keterangan': ket})
        tabel = pd.DataFrame(rows)
        if tampilkan:
            print(f'\nChecklist data preparation {self.__class__.__name__}')
            for r in rows:
                print(f"{r['status']}  {r['kode']} {r['tahap']} - {r['langkah']}")
                print(f"      {r['keterangan']}")
            belum = tabel[tabel.status == '❌']
            print('\nSemua langkah udah dikerjain' if belum.empty
                  else f"\nMasih ada yang belum: {', '.join(belum.kode)}")
        return tabel


def _bandingin(sebelum, sesudah):
    # apa aja yang berubah di satu langkah
    baru = [c for c in sesudah.columns if c not in sebelum.columns]
    buang = [c for c in sebelum.columns if c not in sesudah.columns]
    sama = [c for c in sebelum.columns if c in sesudah.columns]
    a, b = sebelum[sama], sesudah.loc[sebelum.index, sama] if len(sesudah) == len(sebelum) else sesudah[sama]
    n_sel = 0
    if len(a) == len(b):
        beda = ~((a.values == b.values) | (pd.isna(a.values) & pd.isna(b.values)))
        n_sel = int(beda.sum())
    nan0, nan1 = int(sebelum.isna().sum().sum()), int(sesudah.isna().sum().sum())
    bagian = []
    if baru:
        bagian.append(f'+{len(baru)} kolom' + (f' {baru}' if len(baru) <= 8 else ''))
    if buang:
        bagian.append(f'-{len(buang)} kolom' + (f' {buang}' if len(buang) <= 8 else ''))
    if n_sel:
        bagian.append(f'{n_sel} sel berubah')
    if nan0 != nan1:
        bagian.append(f'NaN {nan0} -> {nan1}')
    berubah = bool(baru or buang or n_sel)
    return berubah, ', '.join(bagian) or 'gak ada yang berubah'


def _skaler(nama):
    return {'standard': StandardScaler, 'minmax': MinMaxScaler}[nama]()


class PhishingPreparation(DataPreparation):
    # phishing, fiturnya angka semua
    klasifikasi = True

    def __init__(self, k_fitur=None, corr_threshold=0.95, **kwargs):
        super().__init__(**kwargs)
        self.k_fitur = k_fitur
        self.corr_threshold = corr_threshold

    def _steps(self):
        steps = [
            ('1b', 'buang kolom id (cuma penanda)', DropCols([ID])),
            ('2b', 'sentinel -1, rasio dan persen di luar rentang', DataErrorFixer(sentinel_cols, ratio_cols,
                                                                                  percent_cols)),
            ('2b', 'kolom hitungan gak boleh negatif', NonNegative()),
            # diskretisasi SEBELUM imputasi: usia_domain -1 (15% data) udah jadi NaN di sini, jadi dapet kategori
            # sendiri 'tidak_diketahui' dan gak ikut keisi median (~14 tahun) terus nyasar ke kategori '>3thn'
            ('3a', 'diskretisasi usia domain', Discretizer('usia_domain', [-np.inf, 30, 180, 365, 1095, np.inf],
                                                           ['<1bln', '1-6bln', '6-12bln', '1-3thn', '>3thn'],
                                                           'kategori_usia_domain', unknown_label='tidak_diketahui')),
            ('2a', 'penanda missing', MissingFlagger(0.05)),
            ('2a', 'imputasi regresi', RegressionImputer()),
            ('2a', 'imputasi median', MedianImputer()),
            ('2b', 'panjang_url minimal sepanjang hostname', UrlLengthFixer()),
            ('2c', 'outlier', OutlierHandler(0.01, 0.99, method=self.outlier)),
            ('3a', 'attribute construction + agregasi', AttributeConstructor()),
            # one hot, bukan ordinal: % phishing per kategori gak berurutan (<1bln 87%, 1-3thn 93%, >3thn 43%,
            # tidak diketahui 55%), jadi gak bisa diwakili satu angka berurutan
            ('3b', 'one hot kategori usia domain', Encoder(onehot={'kategori_usia_domain': 'usia_domain'})),
            ('3a', 'log1p kolom yang miring (smoothing)', Log1pTransformer()),
            ('1b', 'buang kolom konstan', VarianceFilter()),
            ('1b', 'seleksi fitur (korelasi kembar + mutual information)',
             FeatureSelector(drop_cols=(), corr_threshold=self.corr_threshold, k=self.k_fitur, seed=self.seed)),
        ]
        if self.scaler:
            steps.append(('3a', f'normalisasi {self.scaler}', _skaler(self.scaler)))
        steps.append(('3c', 'PCA', PCAReducer(self.pca)))
        return steps


class BolaPreparation(DataPreparation):
    # bola, ada kolom kategori posisi, kaki, tipe badan
    klasifikasi = False

    # corr_threshold gak dipakai, pas dicoba RMSE linreg malah naik 0.45 -> 0.81 soalnya fitur interaksinya kebuang
    def __init__(self, interaksi=True, corr_threshold=None, **kwargs):
        kwargs.setdefault('outlier', None)  # clip bikin RMSE linreg naik dikit, jadi outlier cuma dihitung
        super().__init__(**kwargs)
        self.interaksi = interaksi
        self.corr_threshold = corr_threshold

    def _steps(self):
        usia_label = ['<21', '21-24', '25-28', '29-32', '33+']
        steps = [
            ('1b', 'buang kolom id (cuma penanda)', DropCols([ID])),
            ('2b', 'rapikan teks kategori', CategoricalCleaner()),
            ('2b', 'nilai gak masuk akal + pecah tipe_badan', BolaErrorFix()),
            ('3a', 'log nilai uang', LogUang()),  # duluan biar imputasi regresi uangnya di skala log
            ('2a', 'penanda missing', MissingFlagger(0.05)),
            ('2a', 'tebak posisi dari pola atribut', PositionImputer(SKILL + KIPER)),
            ('2a', 'tinggi_cm <-> kelas_tinggi saling ngisi', HeightFiller()),
            ('2a', 'berat dari tinggi', BeratFiller()),
            ('2a', 'imputasi regresi', RegressionImputer()),
            ('2a', 'imputasi median', MedianImputer()),
            ('2a', 'liga sama gaji pemain tanpa klub', TanpaKlubFiller()),
            ('2a', 'imputasi modus kategori', ModeImputer()),
            ('2c', 'outlier kolom meta', OutlierHandler(0.005, 0.995, cols=META, method=self.outlier)),
            ('4a', 'join tabel lini posisi', LiniJoiner()),
            ('3a', 'diskretisasi usia', Discretizer('usia', [-np.inf, 21, 25, 29, 33, np.inf], usia_label,
                                                    'kelompok_usia')),
            ('3a', 'attribute construction + agregasi', BolaAttributeConstructor()),
            ('3b', 'one hot + ordinal + biner', Encoder(
                onehot={'posisi_utama': 'pos', 'bentuk_badan': 'badan', 'lini': 'lini'},
                ordinal={'kelas_tinggi': ['170-', '170-185', '185+'], 'kelompok_usia': usia_label},
                biner={'kaki_dominan': ('kaki_kiri', 'Kiri')})),
        ]
        if self.interaksi:
            # atribut kiper cuma dikaliin sama posisi Kiper: buat non-kiper atribut kiper gak bermakna
            # (rata-rata 10 vs 64), interaksinya cuma noise yang jadi gede banget pas distandardisasi
            steps.append(('3a', 'interaksi atribut x posisi', PositionInteraction(kiper_cuma_kiper=True)))
        steps.append(('1b', 'buang kolom konstan', VarianceFilter()))
        if self.corr_threshold is not None:
            steps.append(('1b', 'seleksi fitur (buang fitur kembar)',
                          FeatureSelector(drop_cols=(), corr_threshold=self.corr_threshold)))
        if self.scaler:
            steps.append(('3a', f'normalisasi {self.scaler}', _skaler(self.scaler)))
        steps.append(('3c', 'PCA', PCAReducer(self.pca)))
        return steps


PREPARATION = {'phishing': PhishingPreparation, 'bola': BolaPreparation}


def prepare(dataset, tampilkan_checklist=True, **kwargs):
    # baca data, fit, transform test, terus print checklist
    train_df, test_df = load_data(dataset)
    sample_sub = load_sample_submission(dataset)
    prep = PREPARATION[dataset](**kwargs)
    X_train, y_train = prep.fit_transform(train_df, test_df, sample_sub)
    X_test = prep.transform(test_df)
    if tampilkan_checklist:
        prep.checklist()
    return X_train, y_train, X_test, prep


if __name__ == '__main__':
    # python -m src.dataset.cleaning
    for nama in PREPARATION:
        X_tr, y_tr, X_te, _ = prepare(nama)
        print(f'{nama}: X_train {X_tr.shape}, X_test {X_te.shape}\n')
