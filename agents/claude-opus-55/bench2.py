import sys, json, numpy as np
from models import SegNet
from export import convert, bench
rng = np.random.default_rng(0)
reps = [rng.integers(0, 256, (320, 320, 3)).astype(np.uint8) for _ in range(4)]
ref = "artifacts/exp001.tflite"
for i, cfg in enumerate(json.loads(sys.argv[1])):
    net = SegNet(**cfg); p = f"/tmp/claude-1000/c{i}.tflite"
    n = convert(net, 0.0, 0.0, reps, p)
    r0 = bench(ref, 300); r1 = bench(p, 300); r2 = bench(ref, 300)
    print(json.dumps(cfg), "params", sum(q.numel() for q in net.parameters()), "bytes", n, "rel_speed", round(r1 / ((r0 + r2) / 2), 3), "est_pi", round(119 * r1 / ((r0 + r2) / 2), 1), flush=True)
