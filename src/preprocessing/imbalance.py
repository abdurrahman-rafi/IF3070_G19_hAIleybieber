# cek keseimbangan kelas
# phishing rasionya hampir 1:1 jadi gak ada resampling, bola regresi jadi gak ada kelas

import numpy as np
import pandas as pd


def class_distribution(y):
    # jumlah dan proporsi tiap kelas plus rasio mayoritas banding minoritas
    counts = pd.Series(y).value_counts().sort_index()
    tabel = pd.DataFrame({'jumlah': counts, 'proporsi': (counts / counts.sum()).round(4)})
    return tabel, round(counts.max() / counts.min(), 3)


def is_imbalanced(y, threshold=1.5):
    # dianggap gak seimbang kalau rasionya di atas threshold
    _, rasio = class_distribution(y)
    return rasio > threshold


def target_bins(y, bins=(0, 55, 60, 65, 70, 75, 80, 100)):
    # versi regresi: sebaran target per rentang, sama kayak cek di notebook bola
    return pd.cut(pd.Series(y), bins=list(bins)).value_counts().sort_index()