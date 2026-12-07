import importlib.util
import math
from pathlib import Path

import numpy as np

from utils.affiliation.generics import convert_vector_to_events
from utils.affiliation.metrics import pr_from_events


def affiliation(labels, predictions):
    true_events = convert_vector_to_events(labels)
    if not true_events:
        return dict(affiliation_precision=None, affiliation_recall=None, affiliation_f1=None)
    result = pr_from_events(convert_vector_to_events(predictions), true_events, (0, len(labels)))
    precision, recall = float(result['precision']), float(result['recall'])
    if not math.isfinite(precision):
        return dict(affiliation_precision=None, affiliation_recall=recall, affiliation_f1=None)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(affiliation_precision=precision, affiliation_recall=recall, affiliation_f1=f1)


def load_spot(path):
    path = Path(path).resolve(strict=True)
    spec = importlib.util.spec_from_file_location('fmcad_external_spot', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Expected a Python SPOT module at {path}.')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'SPOT', None)):
        raise ValueError(f'The SPOT class is missing from {path}.')
    return module.SPOT


def spot_threshold(spot_class, train_scores, test_scores, *, q, lm_0, lm_1):
    if not np.isfinite(train_scores).all() or not np.isfinite(test_scores).all():
        raise ValueError('SPOT requires finite reconstruction scores.')
    # Keep the submission evaluator's initialization backoff, with a finite limit.
    level = lm_0
    for _ in range(1000):
        spot = spot_class(q=q)
        spot.fit(train_scores, test_scores)
        try:
            spot.initialize(level=level, verbose=False)
        except (ValueError, IndexError, ZeroDivisionError, FloatingPointError, OverflowError):
            level *= 0.999
            continue
        if np.isfinite(spot.extreme_quantile):
            break
        level *= 0.999
    else:
        raise ValueError('SPOT could not fit a finite threshold to the training scores.')
    threshold = float(np.mean(spot.run()['thresholds']) * lm_1)
    if not math.isfinite(threshold):
        raise ValueError('SPOT produced a non-finite test threshold.')
    return threshold, level
