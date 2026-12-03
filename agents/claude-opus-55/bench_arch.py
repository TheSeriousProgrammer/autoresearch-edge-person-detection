import sys, json, numpy as np, os
from models import SegNet
from export import convert, bench, gate
rng = np.random.default_rng(0)
reps = [rng.integers(0, 256, (320, 320, 3)).astype(np.uint8) for _ in range(4)]
for i, cfg in enumerate(json.loads(sys.argv[1])):
    net = SegNet(**cfg)
    p = f"/tmp/claude-1000/b{i}.tflite"
    n = convert(net, 0.0, 0.0, reps, p)
    print(json.dumps(cfg), "params", sum(q.numel() for q in net.parameters()), "bytes", n, "fps2", round(bench(p, 300), 1), "fps1", round(bench(p, 200, 1), 1), flush=True)
