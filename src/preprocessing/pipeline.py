# bikin semua langkah jadi satu pipeline per dataset jd sama kayak bagian Preparation Pipeline di notebook

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .dimensionality_reduction import PCA, PCAStep
from .feature_selection import FeatureSelector
from .transformation import (META, SKILL, KIPER, AttributeConstructor, BolaAttributeConstructor, BolaErrorFixer,
                             CategoricalEncoder, DataErrorFixer, DropCols, Log1pTransformer, LogUang,
                             MedianImputer, MinMaxScaler, OutlierClipper, PositionImputer, PositionInteraction,
                             StandardScaler)

SEED = 42
TARGET = 'target'
VAL_SIZE = 0.2

# lokasi data mentah, dihitung dari root repo jadi aman dipanggil dari notebook maupun script
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / 'data' / 'raw'
DATA_DIRS = {
    'phishing': RAW_DIR / 'phishing',
    'bola': RAW_DIR / 'bola',
}

# kolom khusus phishing (hasil Data Understanding)
sentinel_cols = ['usia_domain', 'durasi_registrasi_domain']
ratio_cols = ['rasio_digit_url', 'rasio_digit_host', 'rasio_hyperlink_internal', 'rasio_hyperlink_eksternal',
              'rasio_redirect_eksternal', 'rasio_error_eksternal']
percent_cols = ['tautan_dalam_tag', 'rasio_media_internal', 'rasio_media_eksternal', 'anchor_aman']

# jumlah fitur terbaik phishing hasil cv 5 fold di notebook
BEST_K = {'knn': 40, 'nb': 10}

PHISHING_PREP = {
    'logreg': dict(model='logreg'),
    'knn': dict(model='knn', k=BEST_K['knn']),
    'nb': dict(model='nb', k=BEST_K['nb']),
    'dtl': dict(model='dtl'),
}


def to_matrix(X):
    # model from scratch cukup terima numpy float64
    return np.asarray(X, dtype=np.float64)


class PrepPipeline:
    # ngerangkai semua langkah, fit cuma sekali di train
    def __init__(self, steps, target=TARGET):
        self.steps = steps
        self.target = target

    def fit(self, df):
        y = df[self.target].values
        X = df.drop(columns=[self.target])
        for _, step in self.steps:
            X = step.fit(X, y).transform(X)
        self.feature_names_ = list(X.columns)
        return self

    def transform(self, df, as_numpy=True):
        X = df.drop(columns=[self.target], errors='ignore')
        for _, step in self.steps:
            X = step.transform(X)
        X = X[self.feature_names_]
        return to_matrix(X) if as_numpy else X

    def fit_transform(self, df, as_numpy=True):
        return self.fit(df).transform(df, as_numpy)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)


def load_data(dataset):
    # dataset: 'phishing' / 'bola' (otomatis ambil dari data/raw), atau path folder lain
    # id dibaca sebagai teks soalnya ada yang mirip angka
    data_dir = DATA_DIRS[dataset] if dataset in DATA_DIRS else Path(dataset)
    if not (data_dir / 'train.csv').exists():
        raise FileNotFoundError(f'train.csv tidak ditemukan di {data_dir}')
    train_df = pd.read_csv(data_dir / 'train.csv', dtype={'id': str})
    test_df = pd.read_csv(data_dir / 'test.csv', dtype={'id': str})
    return train_df, test_df


def split_train_val(train_df, stratify=True):
    # phishing pakai stratify, bola (regresi) nggak
    strat = train_df[TARGET] if stratify else None
    train_set, val_set = train_test_split(train_df, test_size=VAL_SIZE, stratify=strat, random_state=SEED)
    return train_set.reset_index(drop=True), val_set.reset_index(drop=True)


def build_phishing_pipeline(model='logreg', k=None, pca_components=None, scaler='standard'):
    # logreg: semua fitur, knn dan nb: k fitur terbaik, dtl: null dibiarin dan tanpa scaling
    steps = [
        ('fix_errors', DataErrorFixer(sentinel_cols, ratio_cols, percent_cols)),
        ('construct', AttributeConstructor()),
    ]
    if model == 'dtl':
        steps.append(('select', FeatureSelector(drop_cols=['id'])))
        return PrepPipeline(steps)

    corr_thr = 0.95 if model in ('knn', 'nb') else None
    steps += [
        ('select', FeatureSelector(drop_cols=['id'], corr_threshold=corr_thr, k=k)),
        ('impute', MedianImputer()),
        ('clip', OutlierClipper(0.01, 0.99)),
        ('log', Log1pTransformer()),
        ('scale', StandardScaler() if scaler == 'standard' else MinMaxScaler()),
    ]
    if pca_components:
        steps.append(('pca', PCAStep(pca_components)))
    return PrepPipeline(steps)


def build_bola_pipeline(model='linreg', interaksi=True, scale=True):
    # linreg: lengkap pakai interaksi posisi dan standardisasi, dtl: tanpa interaksi dan tanpa scaling
    if model == 'dtl':
        interaksi, scale = False, False
    steps = [
        ('drop_id', DropCols(['id'])),
        ('fix_errors', BolaErrorFixer()),
        ('posisi', PositionImputer(SKILL + KIPER)),
        ('impute', MedianImputer()),
        ('log_uang', LogUang()),
        ('clip', OutlierClipper(0.005, 0.995, cols=META)),
        ('encode', CategoricalEncoder()),
        ('construct', BolaAttributeConstructor()),
    ]
    if interaksi:
        steps.append(('interaksi', PositionInteraction()))
    if scale:
        steps.append(('scale', StandardScaler()))
    return PrepPipeline(steps)


def get_model_data(dataset, name, train_set, val_set, test_df, train_df=None, final=False, **kwargs):
    # dataset 'phishing' atau 'bola', name nama model
    # final=False: fit di train_set, balikin X_train, X_val, y_train, y_val, X_test, pipe
    # final=True: fit ulang ke seluruh train_df, balikin X_full, y_full, X_test, pipe
    if dataset == 'phishing':
        pipe = build_phishing_pipeline(**{**PHISHING_PREP[name], **kwargs})
        cast = int
    else:
        pipe = build_bola_pipeline(name, **kwargs)
        cast = float
    if final:
        X_full = pipe.fit_transform(train_df)
        return X_full, train_df[TARGET].values.astype(cast), pipe.transform(test_df), pipe
    X_tr = pipe.fit_transform(train_set)
    return (X_tr, pipe.transform(val_set), train_set[TARGET].values.astype(cast),
            val_set[TARGET].values.astype(cast), pipe.transform(test_df), pipe)
