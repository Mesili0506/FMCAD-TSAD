from torch.utils.data import DataLoader

from data_provider.data_loader import Windows, load_benchmark


def data_provider(config, root):
    train, test, labels = load_benchmark(root, config['dataset'], config['enc_in'])
    length = config['seq_len']
    options = dict(batch_size=config['batch_size'], num_workers=config['num_workers'])
    loaders = {
        'train': DataLoader(Windows(train, length, config['med_window']), shuffle=True, **options),
        'val': DataLoader(Windows(train[int(len(train) * 0.8):], length), **options),
        'train_score': DataLoader(Windows(train, length), **options),
        'test': DataLoader(Windows(test, length), **options),
    }
    return loaders, labels
