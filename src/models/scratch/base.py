"""
Kelas dasar buat model from scratch, isinya cuma save sama load pake pickle.
"""
import pickle
from pathlib import Path


class BaseModel:
    def save(self, path):
        # simpen semua isi model (setelan + hasil training) ke 1 file
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f'file {path} berisi {type(model).__name__}, bukan {cls.__name__}')
        return model

    def __repr__(self):
        params = ', '.join(f'{k}={v!r}' for k, v in self.__dict__.items() if not k.endswith('_'))
        return f'{type(self).__name__}({params})'
