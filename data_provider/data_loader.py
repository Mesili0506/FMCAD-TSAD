"""Read the same preprocessed file layout used by the submitted code."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def load_benchmark(root, dataset, channels):
    path = root / dataset
    if dataset == 'PSM':
        train = np.nan_to_num(pd.read_csv(path / 'train.csv').to_numpy()[:, 1:])
        test = np.nan_to_num(pd.read_csv(path / 'test.csv').to_numpy()[:, 1:])
        labels = pd.read_csv(path / 'test_label.csv').to_numpy()[:, 1:]
    elif dataset == 'SWaT':
        if not path.is_dir() and (root / 'SWAT').is_dir():
            path = root / 'SWAT'
        train = pd.read_csv(path / 'swat_train2.csv').to_numpy()[:, :-1]
        test_table = pd.read_csv(path / 'swat2.csv').to_numpy()
        test, labels = test_table[:, :-1], test_table[:, -1]
    elif dataset == 'MSL':
        train, test, labels = (np.load(path / f'MSL_{suffix}.npy', allow_pickle=False)
                               for suffix in ('train', 'test', 'test_label'))
    else:
        raise ValueError(f'Unsupported dataset: {dataset}')
    labels = np.asarray(labels).reshape(-1)
    if any(data.ndim != 2 or data.shape[1] != channels for data in (train, test)):
        raise ValueError(f'{dataset} requires {channels} input channels in both splits.')
    if len(labels) != len(test) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f'{dataset} needs one binary label per test timestamp.')
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError(f'{dataset} inputs must contain finite values.')
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test), labels.astype(np.int8)


class Windows(Dataset):
    def __init__(self, values, length, median_window=None):
        if len(values) < length:
            raise ValueError(f'Need {length} observations per split, received {len(values)}.')
        self.values = values.astype(np.float32, copy=False)
        self.length = length
        self.trend = None
        if median_window is not None:
            self.trend = (pd.DataFrame(values).rolling(median_window, center=True, min_periods=1)
                          .median().to_numpy(dtype=np.float32, copy=True))

    def __len__(self):
        return len(self.values) - self.length + 1

    def __getitem__(self, index):
        span = slice(index, index + self.length)
        values = self.values[span]
        if self.trend is not None:
            return values, self.trend[span]
        return values
