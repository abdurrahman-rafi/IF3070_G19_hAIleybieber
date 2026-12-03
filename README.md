# IF3070 Tugas Besar 2: Supervised Learning

Tugas besar 2 IF3070 Dasar Inteligensi Artifisial oleh kelompok G19 (hAIley bieber). Repository ini berisi implementasi from scratch Decision Tree Learning (CART), Logistic Regression, Naive Bayes, dan Linear Regression, beserta perbandingannya dengan scikit-learn, untuk dua persoalan:

1. Deteksi situs phishing (klasifikasi).
2. Prediksi rating pemain sepak bola (regresi).

Kode ada di `src/`, laporan di `docs/`, dan hasil run (model, submisi, gambar) di `output/`.

## Cara setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Unduh dataset dari Kaggle ([klasifikasi](https://www.kaggle.com/t/c3826d3b82944c7f9d54f2effbe5a8de) dan [regresi](https://www.kaggle.com/t/873ab2297df6486b9ed2fa40d7c8f293)), lalu taruh `train.csv`, `test.csv`, dan `sample_submission.csv` di:

```
data/raw/phishing/
data/raw/bola/
```

## Cara menjalankan

Buka `src/notebooks/notebook.ipynb`, lalu jalankan semua sel dari atas sampai bawah. Model tersimpan di `output/models/`, file submisi di `output/submission/` (`final_phishing.csv` dan `final_bola.csv`), dan gambar di `output/figures/`.

Notebook yang sama juga bisa dijalankan di Kaggle: tambahkan folder `src` sebagai Kaggle Dataset dan kedua data kompetisi sebagai input. Hasilnya tersimpan di `/kaggle/working/`.

Unit test:

```bash
pip install pytest
python -m pytest src/tests
```

## Pembagian tugas

| Anggota | NIM | Tugas |
|---|---|---|
| Muhammad Rafi' Abdurrahman | 18224004 | Inisialisasi repository, Decision Tree Learning (CART) untuk klasifikasi dan regresi, bonus visualisasi percabangan DTL |
| M.B. Adyanti Narandita | 18224026 | Naive Bayes dan pembanding scikit-learn, penggabungan notebook final |
| Derren Christopher Boenardi | 18224040 | Logistic Regression (batch, stochastic, mini-batch GD, regularisasi L1, L2, Elastic Net), feature expansion, finalisasi notebook |
| Rafeyfa Dea Putri Ramadhani | 18224044 | Data cleaning dan preprocessing kedua dataset |
| Rachel Elnora Manuelle S. | 18224125 | Linear Regression (gradient descent, regularisasi L1 dan L2, percepatan Nesterov) dan pembanding scikit-learn |
