# src/dataset

Membaca dan membersihkan data.

- `loader.py`: membaca file dari `data/raw` (`load_data`, `load_sample_submission`).
- `row_cleaning.py`: cleaning level baris pada data latih saja (seleksi record dan penghapusan duplikat). Dipanggil `split_train_val` dan `get_model_data` di `src/preprocessing/pipeline.py`, jadi berlaku untuk semua model.
- `cleaning.py`: `DataPreparation` (`PhishingPreparation`, `BolaPreparation`) yang menjalankan seluruh langkah data preparation sekaligus beserta checklist-nya.
