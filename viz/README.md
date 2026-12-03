# COCO person segmentation viewer

From the project root, run:

```sh
uv run python viz/server.py
```

Then open **http://127.0.0.1:8000**. `uv` automatically creates the environment and installs the locked dependencies from the root `pyproject.toml` and `uv.lock`. Run `uv sync --locked` to install them separately.

The default dataset is `~/Downloads/fast-ai-coco`. Override with `--dataset /path/to/coco` or choose another port with `--port 8080`. Requires `val2017/` and `annotations/instances_val2017.json`.

- Browse, shuffle, or use left/right arrow keys outside controls.
- Images use the largest centered square crop (no padding or stretching), smoothly resized to **640, 320, 160, 80, or 64 square pixels**. The preview is always 640×640, enlarged without smoothing to reveal input pixels.
- Independently select the mask output grid, including **32×32**. For example, a 320×320 input can have a simulated 32×32 mask, expanded discretely with nearest-neighbor sampling. Full native-crop ground truth and same-as-input options are available.
- For simulated masks, the native binary mask is sampled to the input grid using nearest neighbor, then resampled to the output grid using exact area coverage + adjustable threshold (default 50%) or nearest neighbor. Low coverage thresholds preserve more small regions; high thresholds remove more. Output grids larger than the input merely enlarge existing information.
- All person masks share one color; individual instance boundaries are not shown.
- Each non-crowd instance has a centroid recomputed from its rasterized mask **after cropping**, not its bounding box. Fully cropped-out instances disappear. The table uses selected-input coordinates; area remains in native crop pixels. Crowd annotations contribute to the merged mask but do not get an instance centroid.
- Centroids remain cropped **ground truth** references and do not change with mask-output resolution or threshold. Coarse masks simulate output resolution, not model inference.

The server binds to localhost, reads the dataset in place, and serves only the viewer and indexed COCO assets. Nothing is uploaded and no dataset files are modified.
