# src/preprocessing

Langkah praproses. Data latih dan data uji diproses terpisah dan tidak boleh digabung.

- `transformation.py`: encoding, normalisasi, dan standarisasi.
- `imbalance.py`: menangani kelas yang tidak seimbang (hanya untuk data latih).
- `feature_selection.py`: memilih fitur yang berpengaruh.
- `dimensionality_reduction.py`: mengurangi jumlah fitur, misalnya dengan PCA.
- `pipeline.py`: menyatukan semua langkah di atas.
