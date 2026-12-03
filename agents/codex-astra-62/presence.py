"""Fit an image-level gate from a frozen segmenter's bottleneck."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from research import SPLIT, build, dataset, evaluate, export, metrics

L = tf.keras.layers


def select(logits, presence, targets):
    best = None
    best_iou = -1.
    peak = logits.max(axis=(1, 2, 3), keepdims=True)
    mean = logits.mean(axis=(1, 2, 3), keepdims=True)
    presence = presence.reshape((-1, 1, 1, 1))
    for peak_weight in (-.5, -.25, 0.):
        for mean_weight in (-.25, 0., .25):
            for presence_weight in (-1., -.5, -.25, 0.):
                scores = logits - peak_weight * peak - mean_weight * mean
                scores = scores - presence_weight * presence
                for threshold in np.linspace(-1., 4., 21):
                    result = metrics(scores > threshold, targets)
                    if result['iou'] > best_iou:
                        best_iou = result['iou']
                        best = (float(threshold), peak_weight, mean_weight, presence_weight, result)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('output')
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    split = json.loads(SPLIT.read_text())
    source = json.loads(Path(f'artifacts/{args.source}.local.json').read_text())['configuration']
    architecture = {key: source[key] for key in
                    ('scale', 'fine_stem', 'grid_stem', 'context_blocks', 'fused_downsample')
                    if key in source}
    network = build(**architecture, expose_context=True)
    network.load_weights(f'checkpoints/{args.source}.weights.h5')
    logits, context = network.outputs
    pooled = L.Concatenate()([
        L.GlobalAveragePooling2D()(context),
        L.GlobalMaxPooling2D()(context),
    ])
    encoder = tf.keras.Model(network.input, pooled)
    head = tf.keras.Sequential([
        L.Input((pooled.shape[-1],)),
        L.Dense(16, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        L.Dense(1),
    ])
    head.compile(tf.keras.optimizers.Adam(.003),
                 tf.keras.losses.BinaryCrossentropy(from_logits=True))
    training = dataset(split['train'][:8192], 32, False)
    features = encoder.predict(training, verbose=0)
    presence = np.concatenate([
        np.any(y.numpy(), axis=(1, 2, 3)).astype(np.float32) for _, y in training
    ])
    head.fit(features, presence, epochs=12, batch_size=128, verbose=0)

    model = tf.keras.Model(network.input, (logits, head(pooled)))
    dev = dataset(split['dev'], 32, False)
    dev_logits, dev_presence = model.predict(dev, verbose=0)
    targets = np.concatenate([y.numpy() for _, y in dev])
    threshold, pk, mn, ps, float_dev = select(dev_logits, dev_presence, targets)
    if not ps:
        model = tf.keras.Model(network.input, logits)
    output = f'artifacts/{args.output}.tflite'
    export(model, split['train'][:8192], threshold, output, direct_input=True,
           compact=True, peak_weight=pk, mean_weight=mn, presence_weight=ps)
    result = {
        'source': args.source, 'threshold': threshold, 'peak_weight': pk,
        'mean_weight': mn, 'presence_weight': ps, 'float_dev': float_dev,
        **evaluate(output, split['dev']),
    }
    Path(f'artifacts/{args.output}.local.json').write_text(json.dumps(result, indent=2) + '\n')
    head.save_weights(f'checkpoints/{args.output}.weights.h5')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
