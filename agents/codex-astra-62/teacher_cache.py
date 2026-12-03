"""Cache a trained teacher's logits for train-split images."""
import argparse
import json
from pathlib import Path

import numpy as np

from research import SPLIT, build, dataset, metrics


def load_teacher(name):
    config = json.loads(Path(f'artifacts/{name}.local.json').read_text())['configuration']
    architecture = {key: config[key] for key in
                    ('scale', 'fine_stem', 'grid_stem', 'context_blocks', 'fused_downsample')
                    if key in config}
    model = build(**architecture)
    model.load_weights(f'checkpoints/{name}.weights.h5')
    return model


def diagnose(model, peer, dev, batch):
    development = dataset(dev, batch, False)
    first = model.predict(development, verbose=0)
    second = peer.predict(development, verbose=0)
    targets = np.concatenate([y.numpy() for _, y in development])
    results = []
    for weight in (0., .25, .5, .75, 1.):
        logits = (1 - weight) * first + weight * second
        threshold = max(np.arange(-2., 2.01, .1), key=lambda t: metrics(logits > t, targets)['iou'])
        results.append({
            'peer_weight': weight, 'threshold': float(threshold), **metrics(logits > threshold, targets),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teacher')
    parser.add_argument('directory', type=Path)
    parser.add_argument('--limit', type=int, default=65536)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--peer')
    parser.add_argument('--peer-weight', type=float, default=.5)
    parser.add_argument('--diagnose', action='store_true')
    args = parser.parse_args()

    split = json.loads(SPLIT.read_text())
    model = load_teacher(args.teacher)
    peer = load_teacher(args.peer) if args.peer else None
    if args.diagnose:
        if peer is None:
            parser.error('--diagnose requires --peer')
        print(json.dumps(diagnose(model, peer, split['dev'], args.batch), indent=2))
        return
    if not 0. <= args.peer_weight <= 1.:
        parser.error('--peer-weight must be between zero and one')
    ids = split['train'][:args.limit]
    args.directory.mkdir(parents=True, exist_ok=True)
    offset = 0
    for images, _ in dataset(ids, args.batch, False):
        logits = model(images, training=False).numpy()
        if peer is not None:
            logits = (1 - args.peer_weight) * logits + args.peer_weight * peer(images, training=False).numpy()
        logits = logits.astype('<f2')
        if not np.isfinite(logits).all():
            raise ValueError('Teacher logits must be finite')
        for image_id, image_logits in zip(ids[offset:offset + len(logits)], logits, strict=True):
            path = args.directory / f'{image_id}.logits'
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(image_logits.tobytes())
            temporary.replace(path)
        offset += len(logits)
    if offset != len(ids):
        raise RuntimeError(f'Expected {len(ids)} predictions, wrote {offset}')
    print(f'Cached {offset} training masks', flush=True)


if __name__ == '__main__':
    main()
