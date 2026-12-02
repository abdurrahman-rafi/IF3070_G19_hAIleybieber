# baca dataset phishing sama bola dari data/raw

from pathlib import Path

import pandas as pd

# path dihitung dari root repo biar aman dipanggil dari notebook maupun script
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / 'data' / 'raw'
DATA_DIRS = {
    'phishing': RAW_DIR / 'phishing',
    'bola': RAW_DIR / 'bola',
}


def load_data(dataset):
    # dataset: 'phishing' / 'bola', atau path folder lain
    # id dibaca sebagai teks soalnya ada yang mirip angka
    data_dir = DATA_DIRS[dataset] if dataset in DATA_DIRS else Path(dataset)
    if not (data_dir / 'train.csv').exists():
        raise FileNotFoundError(f'train.csv tidak ditemukan di {data_dir}')
    train_df = pd.read_csv(data_dir / 'train.csv', dtype={'id': str})
    test_df = pd.read_csv(data_dir / 'test.csv', dtype={'id': str})
    return train_df, test_df


def load_sample_submission(dataset):
    data_dir = DATA_DIRS[dataset] if dataset in DATA_DIRS else Path(dataset)
    return pd.read_csv(data_dir / 'sample_submission.csv', dtype={'id': str})
