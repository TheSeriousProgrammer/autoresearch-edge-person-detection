#!/usr/bin/env python3
"""Local, read-only COCO person segmentation viewer."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path,
                        default=Path.home() / 'Downloads/fast-ai-coco')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    annotation_path = args.dataset / 'annotations/instances_val2017.json'
    if not annotation_path.is_file() or not (args.dataset / 'val2017').is_dir():
        parser.error(f'Expected val2017/ and annotations/instances_val2017.json in {args.dataset}')
    data = json.loads(annotation_path.read_text())
    person_id = next(c['id'] for c in data['categories'] if c['name'] == 'person')
    by_image = {}
    for ann in data['annotations']:
        if ann['category_id'] == person_id:
            by_image.setdefault(ann['image_id'], []).append(ann)
    images = {im['id']: im for im in data['images']}
    image_list = [dict(im, people=sum(not a.get('iscrowd', 0)
                                    for a in by_image.get(im['id'], [])),
                       has_person=bool(by_image.get(im['id'])))
                  for im in sorted(images.values(), key=lambda im: im['id'])]

    @lru_cache(maxsize=32)
    def segmentation(image_id):
        im = images[image_id]
        h, w = im['height'], im['width']
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        union = np.zeros((side, side), dtype=bool)
        centroids = []
        crowd_regions = 0
        for ann in by_image.get(image_id, []):
            seg = ann['segmentation']
            if isinstance(seg, list):
                rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
            elif isinstance(seg['counts'], list):
                rle = mask_utils.frPyObjects(seg, h, w)
            else:
                rle = seg
            mask = mask_utils.decode(rle).astype(bool)
            mask = mask[top:top + side, left:left + side]
            union |= mask
            if ann.get('iscrowd', 0):
                crowd_regions += int(mask.any())
                continue
            ys, xs = np.nonzero(mask)
            if xs.size:
                centroids.append({'id': ann['id'], 'x': float(xs.mean() + 0.5),
                                  'y': float(ys.mean() + 0.5), 'pixels': int(xs.size)})
        rgba = np.zeros((side, side, 4), dtype=np.uint8)
        rgba[union] = [43, 226, 174, 255]
        output = BytesIO()
        Image.fromarray(rgba).save(output, format='PNG')
        return output.getvalue(), dict(im, centroids=centroids, crowd_regions=crowd_regions,
                                      mask_pixels=int(union.sum()),
                                      crop={'x': left, 'y': top, 'size': side})

    class Handler(BaseHTTPRequestHandler):
        def send(self, content, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlparse(self.path).path
            try:
                if path == '/':
                    self.send(Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
                elif path == '/api/images':
                    self.send(json.dumps(image_list).encode(), 'application/json')
                elif path.startswith('/api/image/'):
                    image_id = int(path.rsplit('/', 1)[1])
                    self.send(json.dumps(segmentation(image_id)[1]).encode(), 'application/json')
                elif path.startswith('/masks/') and path.endswith('.png'):
                    image_id = int(Path(path).stem)
                    self.send(segmentation(image_id)[0], 'image/png')
                elif path.startswith('/images/') and path.endswith('.jpg'):
                    image_id = int(Path(path).stem)
                    # Only filenames from the annotation index are ever opened.
                    self.send((args.dataset / 'val2017' / images[image_id]['file_name']).read_bytes(), 'image/jpeg')
                else:
                    self.send(b'Not found', 'text/plain', 404)
            except (KeyError, ValueError, FileNotFoundError):
                self.send(b'Image not found', 'text/plain', 404)
            except Exception:
                import traceback
                traceback.print_exc()
                self.send(b'Could not render segmentation; see server console.', 'text/plain', 500)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'COCO viewer: http://127.0.0.1:{args.port} ({len(image_list)} images)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
