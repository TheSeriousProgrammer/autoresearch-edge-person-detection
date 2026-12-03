"""Learn an image-dependent logit cutoff by optimizing a soft IoU objective."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from research import SPLIT, build, dataset, evaluate, export, loss, metrics

L = tf.keras.layers


def threshold_loss(target, adjusted_logits):
    probabilities = tf.sigmoid(adjusted_logits / .5)
    axes = (1, 2, 3)
    intersection = tf.reduce_sum(target * probabilities, axis=axes)
    union = tf.reduce_sum(target + probabilities - target * probabilities, axis=axes)
    empty = tf.reduce_sum(target, axis=axes) == 0
    empty_loss = tf.sigmoid(tf.reduce_max(adjusted_logits, axis=axes) / .5)
    overlap_loss = 1 - (intersection + 1) / (union + 1)
    return tf.reduce_mean(tf.where(empty, empty_loss, overlap_loss))


def logit_features(logits, context):
    avg = L.GlobalAveragePooling2D()
    peak = L.GlobalMaxPooling2D()
    features = L.Concatenate()([peak(logits), avg(logits), peak(context), avg(context)])
    return features


def build_cutoff_head(feature_count, width):
    feature_input = L.Input((feature_count,))
    logit_input = L.Input((32, 32, 1))
    normalization = L.Normalization()
    hidden = L.Dense(width, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(
        normalization(feature_input)
    )
    residual = L.Dense(1, kernel_initializer='zeros')(hidden)
    # The first two features are the peak and mean used by the starting rule.
    bias = L.Lambda(lambda f: 1.75 - .5 * f[:, :1] - .25 * f[:, 1:2])(feature_input)
    cutoff = L.Reshape((1, 1, 1))(L.Add()([bias, residual]))
    head = tf.keras.Model((logit_input, feature_input), L.Subtract()([logit_input, cutoff]))
    return head, normalization


def connect_head(model, head):
    logits, context = model.outputs
    return tf.keras.Model(model.input, head((logits, logit_features(logits, context))))


def joint_loss(target, logits):
    return .75 * loss(target, logits) + .25 * threshold_loss(target, logits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('output')
    parser.add_argument('--limit', type=int, default=8192)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--resume-head')
    parser.add_argument('--joint-epochs', type=int, default=0)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    split = json.loads(SPLIT.read_text())
    source = json.loads(Path(f'artifacts/{args.source}.local.json').read_text())['configuration']
    architecture = {key: source[key] for key in
                    ('scale', 'fine_stem', 'grid_stem', 'context_blocks', 'fused_downsample')
                    if key in source}
    model = build(**architecture, expose_context=True, native_resize=not args.joint_epochs)
    model.load_weights(f'checkpoints/{args.source}.weights.h5')
    logits, context = model.outputs
    features = logit_features(logits, context)
    train_ids = split['train'][:args.limit]
    head, normalization = build_cutoff_head(features.shape[-1], args.width)
    if args.resume_head:
        head.load_weights(f'checkpoints/{args.resume_head}.weights.h5')
        normalization.finalize_state()
    else:
        probe = tf.keras.Model(model.input, (logits, features))
        train = dataset(train_ids, 32, False)
        train_logits, train_features = probe.predict(train, verbose=0)
        train_masks = np.concatenate([y.numpy() for _, y in train])
        normalization.adapt(train_features)
        head.compile(tf.keras.optimizers.Adam(.001), threshold_loss)
        head.fit((train_logits, train_features), train_masks, epochs=12, batch_size=128, verbose=2)

    deployed = connect_head(model, head)
    if args.joint_epochs:
        training = dataset(train_ids, 64, True)
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            .00015, args.joint_epochs * len(training), alpha=.1
        )
        deployed.compile(tf.keras.optimizers.AdamW(schedule, weight_decay=1e-4), joint_loss)
        deployed.fit(training, epochs=args.joint_epochs, verbose=2)
        model.save_weights(f'checkpoints/{args.output}.segmenter.weights.h5')
        inference = build(**architecture, expose_context=True)
        inference.set_weights(model.get_weights())
        deployed = connect_head(inference, head)

    dev = dataset(split['dev'], 32, False)
    adjusted_logits = deployed.predict(dev, verbose=0)
    targets = np.concatenate([y.numpy() for _, y in dev])
    threshold = max(np.arange(-1., 1.01, .1),
                    key=lambda t: metrics(adjusted_logits > t, targets)['iou'])
    output = f'artifacts/{args.output}.tflite'
    export(deployed, train_ids, float(threshold), output, direct_input=True, compact=True)
    result = {
        'configuration': vars(args), 'threshold': float(threshold),
        'float_dev': metrics(adjusted_logits > threshold, targets),
        **evaluate(output, split['dev'], area_bins=True),
    }
    Path(f'artifacts/{args.output}.local.json').write_text(json.dumps(result, indent=2) + '\n')
    head.save_weights(f'checkpoints/{args.output}.weights.h5')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
