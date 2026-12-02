# cleaning level baris (seleksi record sama hapus duplikat), cuma buat data latih
# dipisah dari cleaning.py biar pipeline.py bisa manggil tanpa import melingkar

TARGET = 'target'
ID = 'id'


def seleksi_record(df, klasifikasi=True, max_missing=0.5, sample_frac=None, seed=42):
    # buang baris yang targetnya kosong, fiturnya kosong lebih dari max_missing, atau rating di luar 1 sampai 99
    n0 = len(df)
    df = df[df[TARGET].notna()]
    fitur = [c for c in df.columns if c not in (ID, TARGET)]
    terlalu_kosong = df[fitur].isna().mean(axis=1) > max_missing
    df = df[~terlalu_kosong]
    if not klasifikasi:
        df = df[df[TARGET].between(1, 99)]  # rating pemain valid cuma 1 sampai 99
    if sample_frac:
        # sampling kalau datanya kegedean, klasifikasi pakai stratified
        grup = df.groupby(TARGET, group_keys=False) if klasifikasi else None
        df = (grup.apply(lambda g: g.sample(frac=sample_frac, random_state=seed)) if grup is not None
              else df.sample(frac=sample_frac, random_state=seed))
    info = (f'{n0} -> {len(df)} baris (cek target kosong/di luar rentang, fitur kosong > {max_missing:.0%}'
            + (f', sampling {sample_frac:.0%}' if sample_frac else '; datanya kecil jadi gak di-sampling')
            + ')')
    return df.reset_index(drop=True), info, len(df) != n0


def hapus_duplikat(df, klasifikasi=True):
    # baris kembar (id beda gak dihitung) dibuang, yang fiturnya sama tapi targetnya beda ditangani
    fitur = [c for c in df.columns if c not in (ID, TARGET)]
    n0 = len(df)
    df = df.drop_duplicates(subset=fitur + [TARGET])
    dup = df.duplicated(subset=fitur, keep=False)
    n_konflik = 0
    if dup.any():
        # fitur sama tapi labelnya beda
        if klasifikasi:
            beda = df[dup].groupby(fitur, dropna=False)[TARGET].transform('nunique') > 1
            n_konflik = int(beda.sum())
            df = df.drop(index=beda[beda].index)
        else:
            n_konflik = int(dup.sum())
            df = df.copy()
            df[TARGET] = df.groupby(fitur, dropna=False)[TARGET].transform('mean')
            df = df.drop_duplicates(subset=fitur)
    n_hapus = n0 - len(df)
    info = f'{n_hapus} baris duplikat dibuang, {n_konflik} baris label kontradiksi ditangani'
    return df.reset_index(drop=True), (info if n_hapus else info + ' (datanya udah bersih)'), n_hapus > 0


def bersihkan_train(df, klasifikasi=True, max_missing=0.5):
    # dipanggil pipeline sebelum fit, test gak boleh lewat sini karena barisnya harus tetap utuh
    df, _, _ = seleksi_record(df, klasifikasi, max_missing)
    df, _, _ = hapus_duplikat(df, klasifikasi)
    return df

