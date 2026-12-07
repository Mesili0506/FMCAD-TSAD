import json
import math
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from data_provider.data_factory import data_provider
from utils.evaluate import affiliation, spot_threshold


def loss_for_window(stable, reconstruction, trend, values, target, config):
    reconstruction_loss = F.smooth_l1_loss(reconstruction, values, beta=config['huber_beta'])
    trend_loss = F.mse_loss(trend, target)
    weight = config['trend_freq_weight']
    if weight == 0:
        return reconstruction_loss + trend_loss
    trend_power = torch.fft.rfft(trend, dim=1).abs().square()
    residual_power = torch.fft.rfft(stable, dim=1).abs().square()
    freqs = torch.fft.rfftfreq(values.shape[1], d=0.5, device=values.device)
    low = freqs <= config['trend_freq_cutoff']
    frequency_loss = trend_power[:, ~low].mean() + residual_power[:, low].mean()
    return reconstruction_loss + trend_loss + weight * frequency_loss


@torch.inference_mode()
def validation_loss(model, loader, device, beta):
    model.eval()
    errors = []
    for values in loader:
        values = values.to(device)
        _, reconstruction, _ = model(values)
        errors.append(F.smooth_l1_loss(reconstruction, values, beta=beta).item())
    return float(np.mean(errors))


@torch.inference_mode()
def score_windows(model, loader, device):
    model.eval()
    results = []
    for values in loader:
        values = values.to(device)
        _, reconstruction, _ = model(values)
        results.append((reconstruction[:, -1] - values[:, -1]).square().mean(dim=-1).cpu().numpy())
    return np.concatenate(results)


class Exp_Anomaly_Detection:
    def __init__(self, config, root, gpus):
        if not 1 <= gpus <= torch.cuda.device_count():
            raise ValueError(f'Requested {gpus} GPUs, found {torch.cuda.device_count()} visible CUDA devices.')
        from models.FMCAD import Model

        self.config = config
        self.gpus = gpus
        self.device = torch.device('cuda:0')
        seed = config['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.loaders, self.labels = data_provider(config, root)
        self.core = Model(SimpleNamespace(**config)).to(self.device)
        self.model = torch.nn.DataParallel(self.core, list(range(gpus))) if gpus > 1 else self.core

    def train(self, output):
        config = self.config
        optimizer = torch.optim.Adam(self.model.parameters(), lr=config['learning_rate'])
        output.mkdir(parents=True, exist_ok=False)
        (output / 'config.json').write_text(json.dumps({**config, 'gpus': self.gpus}, indent=2) + '\n',
                                           encoding='utf-8')
        checkpoint = output / 'checkpoint.pt'
        best_loss, best_epoch, stale = math.inf, 0, 0
        for epoch in range(1, config['train_epochs'] + 1):
            self.model.train()
            for values, target in self.loaders['train']:
                values, target = values.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                stable, reconstruction, trend = self.model(values)
                loss = loss_for_window(stable, reconstruction, trend, values, target, config)
                loss.backward()
                optimizer.step()
            current = validation_loss(self.model, self.loaders['val'], self.device, config['huber_beta'])
            if not math.isfinite(current):
                raise ValueError(f'Non-finite validation loss at epoch {epoch}.')
            print(f'Epoch {epoch}: validation Smooth L1 = {current:.8g}', flush=True)
            if current <= best_loss:
                best_loss, best_epoch, stale = current, epoch, 0
                torch.save(self.core.state_dict(), checkpoint)
            else:
                stale += 1
                if stale >= config['patience']:
                    break
            for group in optimizer.param_groups:
                group['lr'] = config['learning_rate'] * 0.5 ** (epoch - 1)

        self.core.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        return dict(best_epoch=best_epoch, validation_loss=best_loss)

    def test(self, output, spot_class, training_result):
        config = self.config
        train_scores = score_windows(self.model, self.loaders['train_score'], self.device)
        test_scores = score_windows(self.model, self.loaders['test'], self.device)
        test_indices = np.arange(config['seq_len'] - 1, len(self.labels), dtype=np.int64)
        aligned_labels = self.labels[test_indices]
        np.savez_compressed(output / 'scores.npz', train_scores=train_scores, test_scores=test_scores,
                            test_indices=test_indices, labels=aligned_labels)
        threshold, level = spot_threshold(spot_class, train_scores, test_scores,
                                          q=config['q'], lm_0=config['lm_0'], lm_1=config['lm_1'])
        result = dict(dataset=config['dataset'], **training_result,
                      threshold=threshold, spot_initialization_level=level,
                      **affiliation(aligned_labels, test_scores > threshold))
        (output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                            encoding='utf-8')
        return result
