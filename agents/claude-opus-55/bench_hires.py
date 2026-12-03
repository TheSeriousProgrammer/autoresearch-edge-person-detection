import numpy as np, tensorflow as tf, sys
sys.path.insert(0, "/sandbox/work")
from export import bench
L = tf.keras.layers
def ir(x, cout, st, e):
    cin = x.shape[-1]; h = cin * e
    y = L.Conv2D(h, 1, activation="relu")(x) if e != 1 else x
    y = L.DepthwiseConv2D(3, st, padding="same", activation="relu")(y)
    y = L.Conv2D(cout, 1)(y)
    return L.Add()([x, y]) if st == 1 and cin == cout else y
def build(stem, cfg, dec, taps):
    inp = L.Input((320, 320, 3), batch_size=1)
    x = L.Conv2D(stem, 3, 2, padding="same", activation="relu")(inp)
    feats = []
    for i, (c, n, s, e) in enumerate(cfg):
        for j in range(n): x = ir(x, c, s if j == 0 else 1, e)
        if i in taps: feats.append(x)
    p = L.Conv2D(dec, 1)(feats[-1])
    for f in feats[-2::-1]:
        p = L.Add()([L.Resizing(f.shape[1], f.shape[2], interpolation="nearest")(p), L.Conv2D(dec, 1)(f)])
        p = L.DepthwiseConv2D(3, padding="same", activation="relu")(p)
    y = L.Conv2D(1, 1)(L.Conv2D(dec, 1, activation="relu")(p))
    y = L.Resizing(32, 32, interpolation="bilinear")(y)
    return tf.keras.Model(inp, y)
rng = np.random.default_rng(0)
def rep():
    for _ in range(4): yield [rng.integers(0, 256, (1, 320, 320, 3)).astype(np.float32)]
variants = {
 "hr_a": (8, [(8,1,1,1),(16,2,2,3),(24,2,2,3),(48,3,2,4),(64,2,1,4),(96,2,2,4),(128,1,2,4)], 24, (2,4,5,6)),
 "hr_b": (16, [(8,1,1,1),(16,2,2,3),(24,3,2,4),(48,3,2,4),(72,2,1,4),(112,3,2,4),(160,2,2,4)], 32, (2,4,5,6)),
}
for k, (stem, cfg, dec, taps) in variants.items():
    m = build(stem, cfg, dec, taps)
    c = tf.lite.TFLiteConverter.from_keras_model(m); c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; c.inference_input_type = tf.uint8
    b = c.convert(); p = f"/tmp/claude-1000/{k}.tflite"; open(p, "wb").write(b)
    rel = []
    for _ in range(5):
        r0 = bench("/sandbox/work/artifacts/exp003.tflite", 150); r1 = bench(p, 150); rel.append(r1 / r0)
    print(k, "params", m.count_params(), "bytes", len(b), "rel", round(float(np.median(rel)), 3), "est_pi", round(117.4 * np.median(rel), 1), flush=True)
