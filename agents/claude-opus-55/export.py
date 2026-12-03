"""Export SegNet checkpoint -> full-INT8 TFLite (uint8 in, uint8 {0,1} out, threshold in-graph)."""
import argparse, json, numpy as np, os, torch
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def convert(net, thr, pres_thr, rep_images, out_path, size=320, raw=False):
    import tensorflow as tf
    from models import to_keras
    km = to_keras(net, size=size)

    class Thresh(tf.keras.layers.Layer):
        def call(self, logits, pres):
            m = tf.greater(logits, thr)
            if pres_thr is not None:
                m = tf.logical_and(m, tf.greater(pres, pres_thr))
            return tf.cast(m, tf.uint8)

    logits, pres = km.outputs
    fm = km if raw else tf.keras.Model(km.inputs, Thresh()(logits, pres))

    def rep():
        for im in rep_images:
            yield [im[None].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(fm)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    if raw: conv.inference_output_type = tf.float32
    b = conv.convert()
    open(out_path, "wb").write(b)
    return len(b)


def gate(path, size=320, osz=32):
    from ai_edge_litert.interpreter import Interpreter
    m = Interpreter(model_path=path, num_threads=2); m.allocate_tensors()
    assert len(m.get_signature_list()) == 1
    inp, out = m.get_input_details()[0], m.get_output_details()[0]
    assert len(m.get_input_details()) == 1 and len(m.get_output_details()) == 1
    assert inp["dtype"] == np.uint8 and list(inp["shape"]) == [1, size, size, 3], inp
    assert out["dtype"] == np.uint8 and list(out["shape"]) == [1, osz, osz, 1], out
    rng = np.random.default_rng(2026)
    for x in (np.zeros((1, size, size, 3), np.uint8), np.full((1, size, size, 3), 255, np.uint8), rng.integers(0, 256, (1, size, size, 3), np.uint8)):
        m.set_tensor(inp["index"], x); m.invoke(); y = m.get_tensor(out["index"])
        assert y.dtype == np.uint8 and y.max() <= 1
    return True


def ops(path):
    from ai_edge_litert.interpreter import Interpreter
    m = Interpreter(model_path=path); m.allocate_tensors()
    from collections import Counter
    c = Counter(d["op_name"] for d in m._get_ops_details())
    dt = Counter(str(t["dtype"].__name__) for t in m.get_tensor_details())
    return dict(c), dict(dt)


def bench(path, n=200, threads=2):
    import time
    from ai_edge_litert.interpreter import Interpreter
    m = Interpreter(model_path=path, num_threads=threads); m.allocate_tensors()
    i = m.get_input_details()[0]["index"]
    m.set_tensor(i, np.random.default_rng(0).integers(0, 256, (1, 320, 320, 3), np.uint8))
    for _ in range(20): m.invoke()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); m.invoke(); ts.append(time.perf_counter() - t)
    return n / sum(ts)


def raw_outputs(path, idx):
    from ai_edge_litert.interpreter import Interpreter
    from common import PRead, DATA
    X = PRead(f"{DATA}/images320.npy")
    m = Interpreter(model_path=path, num_threads=4); m.allocate_tensors()
    ii = m.get_input_details()[0]["index"]
    od = sorted(m.get_output_details(), key=lambda d: np.prod(d["shape"]))  # pres first
    L, P = [], []
    for i in idx:
        m.set_tensor(ii, X[i]); m.invoke()
        P.append(m.get_tensor(od[0]["index"]).reshape(-1)[0]); L.append(m.get_tensor(od[1]["index"]).reshape(32, 32))
    return np.stack(L), np.array(P)


def dev_gt(idx):
    from common import PRead, DATA
    M = PRead(f"{DATA}/masks320_bits.npy")
    G = []
    for i in idx:
        cov = np.unpackbits(M[i][0]).reshape(32, 10, 32, 10).astype(np.float64).mean((1, 3))
        G.append((cov > 0) & (cov + 1e-10 >= 0.3))
    return np.stack(G)


def np_metrics(pred, G):
    p = pred.reshape(len(G), -1); g = G.reshape(len(G), -1)
    tp = (p & g).sum(1); fp = (p & ~g).sum(1); fn = (~p & g).sum(1)
    pe = p.sum(1) == 0; ge = g.sum(1) == 0
    iou = np.where(pe, ge.astype(float), tp / np.maximum(tp + fp + fn, 1))
    pr = np.where(pe, 1.0, tp / np.maximum(tp + fp, 1))
    return iou.mean(), pr.mean()


def sweep(L, P, G):
    best = None
    for th in np.unique(np.round(np.linspace(-2, 2, 41), 3)):
        for pt in [None] + list(np.round(np.linspace(-3, 2, 21), 3)):
            pred = L > th
            if pt is not None: pred = pred & (P > pt)[:, None, None]
            iou, pr = np_metrics(pred, G)
            if pr > 0.76 and (best is None or iou > best[2]): best = (float(th), None if pt is None else float(pt), iou, pr)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--nrep", type=int, default=300)
    a = ap.parse_args()
    if a.ckpt:
        from models import SegNet
        from common import load_split, PRead, DATA
        ck = torch.load(a.ckpt, map_location="cpu")
        net = SegNet(**ck["arch"])
        if ck.get("qat"):
            from models import fuse_model, attach_qat, strip_qat
            fuse_model(net); attach_qat(net); net.load_state_dict(ck["model"]); strip_qat(net)
        else:
            net.load_state_dict(ck["model"])
        net.eval()
        sp = load_split()
        X = PRead(f"{DATA}/images320.npy")
        rng = np.random.default_rng(0)
        reps = list(X[np.sort(rng.choice(sp["train_idx"], a.nrep, replace=False))])
        rawp = a.out.replace(".tflite", ".raw.tflite")
        convert(net, 0, 0, reps, rawp, raw=True)
        L, P = raw_outputs(rawp, sp["dev_idx"]); G = dev_gt(sp["dev_idx"])
        th, pt, iou, pr = sweep(L, P, G)
        print("sweep best", th, pt, iou, pr, flush=True)
        # place thresholds midway between quantization levels is handled by GREATER on dequantized-equivalent values
        n = convert(net, th, pt, reps, a.out)
        assert gate(a.out)
        from eval_tflite import run
        r = run(a.out)
        r.update(bytes=n, thr=th, pres_thr=pt, host_fps2=bench(a.out), ops=ops(a.out)[0])
        print(json.dumps(r))
        json.dump(r, open(a.out.replace(".tflite", ".local.json"), "w"), indent=1)
    if a.smoke:
        from models import SegNet
        net = SegNet()
        print("params", sum(p.numel() for p in net.parameters()))
        rng = np.random.default_rng(0)
        reps = [rng.integers(0, 256, (320, 320, 3)).astype(np.uint8) for _ in range(8)]
        n = convert(net, 0.0, 0.0, reps, "/tmp/claude-1000/smoke.tflite")
        print("bytes", n, gate("/tmp/claude-1000/smoke.tflite"))
        print(ops("/tmp/claude-1000/smoke.tflite"))
        print("host fps(2thr)", bench("/tmp/claude-1000/smoke.tflite"))
