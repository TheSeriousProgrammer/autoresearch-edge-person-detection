"""Evaluate an exported .tflite on the dev split exactly like the evaluator (per-image IoU/precision)."""
import sys, json, numpy as np, torch
from ai_edge_litert.interpreter import Interpreter
from common import load_split, DATA


def run(path, limit=0, return_preds=False):
    sp = load_split(); idx = sp["dev_idx"][:limit] if limit else sp["dev_idx"]
    from common import PRead
    X = PRead(f"{DATA}/images320.npy"); M = PRead(f"{DATA}/masks320_bits.npy")
    m = Interpreter(model_path=path, num_threads=4); m.allocate_tensors()
    ii, oi = m.get_input_details()[0]["index"], m.get_output_details()[0]["index"]
    ious, precs, preds = [], [], []
    for i in idx:
        m.set_tensor(ii, X[i]); m.invoke(); y = m.get_tensor(oi)[0, :, :, 0].astype(bool)
        mk = np.unpackbits(M[i][0]).reshape(320, 320).astype(np.float64)
        cov = mk.reshape(32, 10, 32, 10).mean((1, 3))
        g = (cov > 0) & (cov + 1e-10 >= 0.3)
        tp = (y & g).sum(); fp = (y & ~g).sum(); fn = (~y & g).sum()
        if y.sum() == 0:
            iou = 1.0 if g.sum() == 0 else 0.0; pr = 1.0
        else:
            iou = tp / (tp + fp + fn); pr = tp / (tp + fp)
        ious.append(iou); precs.append(pr); preds.append(y)
    r = {"iou": float(np.mean(ious)), "precision": float(np.mean(precs)), "fdr": float(1 - np.mean(precs)), "n": len(idx)}
    return (r, preds) if return_preds else r


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)))
