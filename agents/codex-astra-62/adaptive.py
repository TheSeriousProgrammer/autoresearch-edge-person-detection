"""Evaluate a lightweight image-dependent threshold on a trained checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np

from research import SPLIT, build, dataset, evaluate, export, metrics


def select(logits, targets):
    axes = (1, 2, 3)
    peak = logits.max(axis=axes, keepdims=True)
    mean = logits.mean(axis=axes, keepdims=True)
    best_score = -1.
    best = None
    for peak_weight in (-.5, -.25, 0., .25, .5):
        for mean_weight in (-.5, -.25, 0., .25, .5):
            scores = logits - peak_weight * peak - mean_weight * mean
            for threshold in np.linspace(-3, 3, 25):
                result = metrics(scores > threshold, targets)
                if result['iou'] > best_score:
                    best_score = result['iou']
                    best = (float(threshold), peak_weight, mean_weight, result)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('output')
    args = parser.parse_args()
    split = json.loads(SPLIT.read_text())
    source = json.loads(Path(f'artifacts/{args.source}.local.json').read_text())['configuration']
    architecture = {key: source[key] for key in
                    ('scale', 'fine_stem', 'grid_stem', 'context_blocks', 'fused_downsample')
                    if key in source}
    model = build(**architecture)
    model.load_weights(f'checkpoints/{args.source}.weights.h5')
    development = dataset(split['dev'], 32, False)
    logits = model.predict(development, verbose=0)
    targets = np.concatenate([y.numpy() for _, y in development])
    threshold, peak_weight, mean_weight, float_dev = select(logits, targets)
    output = f'artifacts/{args.output}.tflite'
    export(model, split['train'][:source['limit']], threshold, output,
           direct_input=True, compact=True, peak_weight=peak_weight, mean_weight=mean_weight)
    result = {
        'source': args.source, 'threshold': threshold, 'peak_weight': peak_weight,
        'mean_weight': mean_weight, 'float_dev': float_dev,
        **evaluate(output, split['dev']),
    }
    Path(f'artifacts/{args.output}.local.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
