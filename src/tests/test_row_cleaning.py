import numpy as np
import pandas as pd
import pytest

from src.dataset.row_cleaning import bersihkan_train, hapus_duplikat, seleksi_record
from src.preprocessing import pipeline
from src.preprocessing.pipeline import get_model_data, split_train_val


def frame(n=6, target=None):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'id': [f'a{i}' for i in range(n)], 'f1': rng.normal(size=n), 'f2': rng.normal(size=n)})
    df['target'] = target if target is not None else [0, 1] * (n // 2)
    return df


def test_duplikat_dibuang_tanpa_menghitung_id():
    df = frame()
    df = pd.concat([df, df.iloc[[0]].assign(id='baru')], ignore_index=True)
    bersih, info, berubah = hapus_duplikat(df)
    assert len(bersih) == 6
    assert berubah
    assert '1 baris duplikat' in info


def test_data_bersih_tidak_berubah():
    df = frame()
    bersih, _, berubah = hapus_duplikat(df)
    assert not berubah
    pd.testing.assert_frame_equal(bersih, df)


def test_label_kontradiksi_klasifikasi_dibuang():
    df = frame()
    df = pd.concat([df, df.iloc[[0]].assign(id='baru', target=1 - df.loc[0, 'target'])], ignore_index=True)
    bersih = hapus_duplikat(df, klasifikasi=True)[0]
    assert len(bersih) == 5
    assert not (bersih[['f1', 'f2']] == df.loc[0, ['f1', 'f2']]).all(axis=1).any()


def test_duplikat_regresi_target_dirata_ratakan():
    df = frame(target=[60.0, 70.0, 65.0, 80.0, 75.0, 90.0])
    df = pd.concat([df, df.iloc[[0]].assign(id='baru', target=64.0)], ignore_index=True)
    bersih = hapus_duplikat(df, klasifikasi=False)[0]
    assert len(bersih) == 6
    assert bersih.loc[bersih['id'] == 'a0', 'target'].iloc[0] == pytest.approx(62.0)


def test_seleksi_record_buang_target_kosong_dan_terlalu_kosong():
    df = frame(8)
    df.loc[0, 'target'] = np.nan
    df.loc[1, ['f1', 'f2']] = np.nan
    bersih, _, berubah = seleksi_record(df)
    assert berubah
    assert set(bersih['id']) == {f'a{i}' for i in range(2, 8)}


def test_seleksi_record_regresi_rating_di_luar_1_sampai_99():
    df = frame(target=[50.0, 0.0, 100.0, 70.0, 99.0, 1.0])
    bersih = seleksi_record(df, klasifikasi=False)[0]
    assert sorted(bersih['target']) == [1.0, 50.0, 70.0, 99.0]


def test_seleksi_record_klasifikasi_tidak_cek_rentang_rating():
    df = frame(target=[0, 1, 0, 1, 0, 1])
    assert len(seleksi_record(df, klasifikasi=True)[0]) == 6


def test_split_train_val_membuang_duplikat_sebelum_dibagi():
    df = frame(20)
    df = pd.concat([df, df.iloc[:5].assign(id=[f'd{i}' for i in range(5)])], ignore_index=True)
    train_set, val_set = split_train_val(df)
    assert len(train_set) + len(val_set) == 20
    kunci = pd.concat([train_set, val_set])[['f1', 'f2']].round(12).apply(tuple, axis=1)
    assert kunci.is_unique


class FakePipe:
    def __init__(self):
        self.fit_rows = None

    def fit_transform(self, df):
        self.fit_rows = len(df)
        return np.zeros((len(df), 1))

    def transform(self, df):
        return np.zeros((len(df), 1))


@pytest.fixture
def fake_pipe(monkeypatch):
    pipe = FakePipe()
    monkeypatch.setattr(pipeline, 'build_phishing_pipeline', lambda **kw: pipe)
    return pipe


def test_get_model_data_hanya_membersihkan_data_latih(fake_pipe):
    train = frame(10)
    train = pd.concat([train, train.iloc[:2].assign(id=['x', 'y'])], ignore_index=True)
    val = pd.concat([frame(4), frame(4)], ignore_index=True)
    test = pd.concat([frame(4), frame(2)], ignore_index=True)
    X_tr, X_val, y_tr, y_val, X_te, _ = get_model_data('phishing', 'logreg', train, val, test)
    assert fake_pipe.fit_rows == 10
    assert len(y_tr) == 10
    assert len(X_val) == len(y_val) == 8
    assert len(X_te) == 6


def test_get_model_data_final_membersihkan_train_lengkap(fake_pipe):
    train = frame(10)
    train = pd.concat([train, train.iloc[:3].assign(id=['x', 'y', 'z'])], ignore_index=True)
    X_full, y_full, X_te, _ = get_model_data('phishing', 'logreg', None, None, frame(4), train_df=train, final=True)
    assert len(X_full) == len(y_full) == 10


def test_bersihkan_train_tidak_mengubah_data_asli():
    df = frame()
    asli = df.copy()
    bersihkan_train(df)
    pd.testing.assert_frame_equal(df, asli)
