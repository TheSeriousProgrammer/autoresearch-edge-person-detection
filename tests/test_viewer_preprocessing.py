"""Compare browser RGB bytes to the official Pillow preprocessing."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
from PIL import Image

from benchmark.scoring import prepare_image


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "Node is needed for browser preprocessing tests")
class BrowserPreprocessingTests(unittest.TestCase):
    def test_browser_bilinear_matches_pillow(self):
        rng = np.random.default_rng(2026)
        cases = []
        expected = []
        for width, height, size in (
            (3, 5, 3), (11, 7, 3), (7, 11, 16), (320, 321, 320),
            (640, 480, 320), (511, 391, 32), (31, 31, 31),
        ):
            image = rng.integers(0, 256, (height, width, 3), np.uint8)
            rgba = np.concatenate(
                [image, np.full((height, width, 1), 255, np.uint8)], axis=2
            )
            cases.append(dict(width=width, height=height, size=size, rgba=rgba.ravel().tolist()))
            expected.append(prepare_image(Image.fromarray(image), size).ravel())
        script = """
          import {prepareRGB} from './benchmark/viewer/preprocess.mjs';
          let input = '';
          for await (const chunk of process.stdin) input += chunk;
          const cases = JSON.parse(input);
          console.log(JSON.stringify(cases.map(c =>
            Array.from(prepareRGB(c.rgba, c.width, c.height, c.size)))));
        """
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script], cwd=ROOT,
            input=json.dumps(cases), capture_output=True, text=True, check=True,
        )
        for actual, target in zip(json.loads(result.stdout), expected):
            np.testing.assert_array_equal(actual, target)

    def test_browser_rejects_nonbinary_outputs(self):
        script = """
          import {validateMask} from './benchmark/viewer/preprocess.mjs';
          validateMask(new Uint8Array([0,1,1,0]), 'uint8', [1,2,2,1], 2);
          for (const [data,dtype,shape] of [
            [new Uint8Array([0,255,1,0]),'uint8',[1,2,2,1]],
            [new Float32Array([0,1,1,0]),'float32',[1,2,2,1]],
            [new Uint8Array([0,1,1,0]),'uint8',[1,1,4,1]],
          ]) {
            let failed = false;
            try { validateMask(data, dtype, shape, 2); } catch { failed = true; }
            if (!failed) throw new Error('Invalid mask accepted');
          }
        """
        subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, check=True)
