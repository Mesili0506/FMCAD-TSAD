"""Train FMCAD or inspect the dataset presets."""

import argparse
import json
from pathlib import Path


CONFIG_PATH = Path(__file__).resolve().parent / 'configs' / 'paper.json'


def main():
    presets = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    show = actions.add_parser('show', help='Print the release preset.')
    show.add_argument('--track', choices=('paper',), help=argparse.SUPPRESS)
    train = actions.add_parser('train', help='Train and evaluate using the release presets.')
    train.add_argument('--data-root', type=Path, required=True, help='Parent of the dataset directories.')
    train.add_argument('--output', type=Path, required=True, help='New directory for this run.')
    train.add_argument('--gpus', type=int, default=1, help='Number of visible CUDA devices to use.')
    train.add_argument('--spot-script', type=Path, required=True, help='Path to the trusted upstream SPOT module.')
    for action in (show, train):
        action.add_argument('--dataset', choices=presets['datasets'], required=True)
    args = parser.parse_args()
    config = {**presets['common'], **presets['datasets'][args.dataset],
              'dataset': args.dataset, 'task_name': 'anomaly_detection'}
    try:
        if args.action == 'show':
            result = config
        else:
            from exp.exp_anomaly_detection import Exp_Anomaly_Detection
            from utils.evaluate import load_spot

            spot_class = load_spot(args.spot_script)
            experiment = Exp_Anomaly_Detection(config, args.data_root, args.gpus)
            training_result = experiment.train(args.output)
            result = experiment.test(args.output, spot_class, training_result)
    except (OSError, KeyError, ImportError, ValueError, RuntimeError) as error:
        parser.exit(1, f'FMCAD: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
