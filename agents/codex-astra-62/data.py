import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask

ROOT = Path('/datasets/train')
CACHE = Path('runs/data')
SPLIT = Path('splits/dev_v1.json')


def crop_geometry(image):
    w, h = image['width'], image['height']
    side = min(w, h)
    return side, (w - side) // 2, (h - side) // 2


def foreground_coverage(image, segments):
    w, h = image['width'], image['height']
    side, left, top = crop_geometry(image)
    rles = []
    for seg in segments:
        if isinstance(seg, list):
            rles.extend(mask.frPyObjects(seg, h, w))
        elif isinstance(seg['counts'], list):
            rles.append(mask.frPyObjects(seg, h, w))
        else:
            rles.append(seg)
    if not rles:
        return np.zeros((32, 32), np.uint8)
    union = mask.decode(mask.merge(rles))
    idx = np.minimum(side - 1, ((np.arange(320) + .5) * side / 320).astype(int))
    sampled = union[np.ix_(top + idx, left + idx)]
    return sampled.reshape(32, 10, 32, 10).sum(axis=(1, 3)).astype(np.uint8)


def write_coverage(item):
    image, segments = item
    coverage = foreground_coverage(image, segments)
    name = str(image['id'])
    target = (coverage >= 30).astype(np.uint8).tobytes()
    if target != (CACHE / (name + '.mask')).read_bytes():
        raise ValueError(f'Coverage threshold disagrees with the hard mask for {name}')
    path = CACHE / (name + '.coverage')
    temporary = path.with_suffix('.coverage.tmp')
    temporary.write_bytes(coverage.tobytes())
    temporary.replace(path)


def prepare(item):
    image, segments = item
    side, left, top = crop_geometry(image)
    box = (left, top, left + side, top + side)
    with Image.open(ROOT / 'train2017' / image['file_name']) as source:
        rgb = source.convert('RGB').crop(box).resize((320, 320), Image.Resampling.BILINEAR)
    target = (foreground_coverage(image, segments) >= 30).astype(np.uint8)
    name = str(image['id'])
    rgb.info.clear()
    rgb.save(CACHE / (name + '.png'), compress_level=0)
    (CACHE / (name + '.mask')).write_bytes(target.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('count', type=int)
    parser.add_argument('--coverage-only', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / 'annotations/instances_train2017.json').read_bytes())
    segments = {}
    for ann in data['annotations']:
        if ann['category_id'] == 1:
            segments.setdefault(ann['image_id'], []).append(ann['segmentation'])
    images = {im['id']: im for im in data['images']}
    rng = np.random.default_rng(42)
    ids = rng.permutation(sorted(images)).tolist()
    dev = [i for i in ids if i in segments][:1024] + [i for i in ids if i not in segments][:1024]
    dev_set = set(dev)
    train = [i for i in ids if i not in dev_set]
    SPLIT.write_text(json.dumps({'seed': 42, 'train': train, 'dev': dev}) + '\n')
    del data
    # Cache a representative subset first, with space for later extensions.
    prepare_image = write_coverage if args.coverage_only else prepare
    selected = train[:args.count] if args.coverage_only else dev + train[:args.count]
    suffix = '.coverage' if args.coverage_only else '.mask'
    with ThreadPoolExecutor(args.workers) as pool:
        items = ((images[i], segments.get(i, [])) for i in selected
                 if not (CACHE / (str(i) + suffix)).exists())
        for j, _ in enumerate(pool.map(prepare_image, items), 1):
            if j % 2000 == 0:
                print(j, flush=True)


if __name__ == '__main__':
    main()
