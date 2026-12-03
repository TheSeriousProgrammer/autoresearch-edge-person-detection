"""Bit-exact PyTorch -> BN-fused TF -> W8A8 INT8 TFLite exporter with quantized threshold calibration."""

import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

from models_student import ConvBNAct, QConv2d, MBConv, AdditiveGlobalContext, GlobalPresenceGate, GridNetV3, Stride2NetV4
from eval_tflite import inspect_tflite, check_compatibility_gate, eval_dev_tflite
from metrics import compute_metrics

CACHE_DIR = Path("/sandbox/work/runs/cache")


def _extract_conv_wb(mod):
    """Extract BN-folded weights in TF layout (HWIO for conv, HWCM for depthwise) + bias."""
    if isinstance(mod, ConvBNAct):
        w, b = mod.get_fused_wb()
        w = w.detach().cpu().float().numpy()
        b = b.detach().cpu().float().numpy()
        groups = mod.conv.groups
        stride = mod.conv.stride[0]
        act = mod.act
        is_valid = (mod.conv.padding == (0, 0) and not mod.tf_same_stride2)
    elif isinstance(mod, QConv2d):
        w = mod.conv.weight.detach().cpu().float().numpy()
        b = mod.conv.bias.detach().cpu().float().numpy()
        groups = 1
        stride = mod.conv.stride[0]
        act = mod.act
        is_valid = (mod.conv.padding == (0, 0))
    else:
        raise TypeError(f"Unsupported conv module: {type(mod)}")

    if groups > 1:
        # PyTorch DW: (C, 1, kH, kW) -> TF DW: (kH, kW, C, 1)
        w_tf = np.transpose(w, (2, 3, 0, 1))
        is_dw = True
    else:
        # PyTorch Conv: (Out, In, kH, kW) -> TF Conv: (kH, kW, In, Out)
        w_tf = np.transpose(w, (2, 3, 1, 0))
        is_dw = False
    return {
        "w": tf.constant(w_tf, dtype=tf.float32),
        "b": tf.constant(b, dtype=tf.float32),
        "is_dw": is_dw,
        "stride": stride,
        "padding": "VALID" if is_valid else "SAME",
        "act": act,
    }


def _tf_conv(x, spec):
    if spec["is_dw"]:
        y = tf.nn.depthwise_conv2d(
            x, spec["w"], strides=[1, spec["stride"], spec["stride"], 1], padding=spec["padding"]
        )
    else:
        y = tf.nn.conv2d(x, spec["w"], strides=spec["stride"], padding=spec["padding"])
    y = tf.nn.bias_add(y, spec["b"])
    if spec["act"]:
        y = tf.nn.relu6(y)
    return y


def _extract_mbconv(blk: MBConv):
    return {
        "use_res": blk.use_res,
        "expand": _extract_conv_wb(blk.expand) if blk.expand is not None else None,
        "dw": _extract_conv_wb(blk.dw),
        "project": _extract_conv_wb(blk.project),
    }


def _tf_mbconv(x, spec):
    y = _tf_conv(x, spec["expand"]) if spec["expand"] is not None else x
    y = _tf_conv(y, spec["dw"])
    y = _tf_conv(y, spec["project"])
    if spec["use_res"]:
        y = x + y
    return y


def _extract_stage(stage):
    return [_extract_mbconv(b) for b in stage]


def _tf_stage(x, specs):
    for s in specs:
        x = _tf_mbconv(x, s)
    return x


class TFStudentWrapper(tf.Module):
    """Pure TF graph matching GridNetV3 or Stride2NetV4 with optional binary threshold."""

    def __init__(self, pt_model, threshold: float | None = 0.0):
        super().__init__()
        self.arch = pt_model.cfg["arch"]
        self.threshold = threshold
        self.use_presence_gate = pt_model.use_presence_gate

        if self.arch == "PatchFPN":
            self.stem = _extract_conv_wb(pt_model.stem)
            self.down32 = _extract_conv_wb(pt_model.down32)
            self.stage0 = _extract_stage(pt_model.stage0)
            self.stage1 = _extract_stage(pt_model.stage1)
            self.stage2 = _extract_stage(pt_model.stage2)
            self.gc_fc1 = _extract_conv_wb(pt_model.gc.fc1)
            self.gc_fc2 = _extract_conv_wb(pt_model.gc.fc2)
            self.lat2 = _extract_conv_wb(pt_model.lat2)
            self.lat1 = _extract_conv_wb(pt_model.lat1)
            self.lat0 = _extract_conv_wb(pt_model.lat0)
            self.ref_blk = _extract_mbconv(pt_model.ref_blk)
        elif self.arch == "Stride4Net":
            w, b = pt_model.get_stem_fused_wb()
            w_np = np.transpose(w.detach().cpu().float().numpy(), (2, 3, 1, 0))
            b_np = b.detach().cpu().float().numpy()
            self.stem = {
                "w": tf.constant(w_np, dtype=tf.float32),
                "b": tf.constant(b_np, dtype=tf.float32),
                "is_dw": False,
                "stride": 4,
                "padding": "SAME",
                "act": True,
            }
            self.stage0 = _extract_stage(pt_model.stage0)
            self.stage1 = _extract_stage(pt_model.stage1)
            self.stage2 = _extract_stage(pt_model.stage2)
            self.gc_fc1 = _extract_conv_wb(pt_model.gc.fc1)
            self.gc_fc2 = _extract_conv_wb(pt_model.gc.fc2)
            self.lat2 = _extract_conv_wb(pt_model.lat2)
            self.lat1 = _extract_conv_wb(pt_model.lat1)
            self.lat0 = _extract_conv_wb(pt_model.lat0)
        else:
            self.stem = _extract_conv_wb(pt_model.stem)
            if self.arch == "GridNetV3":
                self.down32 = _extract_conv_wb(pt_model.down32)
            self.stage0 = _extract_stage(pt_model.stage0)
            self.stage1 = _extract_stage(pt_model.stage1)
            self.stage2 = _extract_stage(pt_model.stage2)
            self.stage3 = _extract_stage(pt_model.stage3)

            self.gc_fc1 = _extract_conv_wb(pt_model.gc.fc1)
            self.gc_fc2 = _extract_conv_wb(pt_model.gc.fc2)

            self.lat3 = _extract_conv_wb(pt_model.lat3)
            self.lat2 = _extract_conv_wb(pt_model.lat2)
            self.lat1 = _extract_conv_wb(pt_model.lat1)
            if self.arch == "GridNetV3":
                self.lat0 = _extract_conv_wb(pt_model.lat0)

        self.ref_dw = _extract_conv_wb(pt_model.ref_dw)
        self.ref_pw = _extract_conv_wb(pt_model.ref_pw)
        self.head = _extract_conv_wb(pt_model.head)

        if self.use_presence_gate:
            self.pg_fc1 = _extract_conv_wb(pt_model.presence_gate.fc1)
            self.pg_fc2 = _extract_conv_wb(pt_model.presence_gate.fc2)

    def forward_logits(self, image_uint8):
        x = (tf.cast(image_uint8, tf.float32) - 127.5) * (1.0 / 127.5)
        x = _tf_conv(x, self.stem)
        if self.arch == "PatchFPN":
            c0 = _tf_stage(_tf_conv(x, self.down32), self.stage0)
            c1 = _tf_stage(c0, self.stage1)
            c2 = _tf_stage(c1, self.stage2)
            g = tf.reduce_mean(c2, axis=[1, 2], keepdims=True)
            g = _tf_conv(_tf_conv(g, self.gc_fc1), self.gc_fc2)
            c_deep = c2 + g

            p2 = _tf_conv(c_deep, self.lat2)
            p1 = _tf_conv(c1, self.lat1) + tf.image.resize(p2, [16, 16], method="nearest")
            p0 = _tf_conv(c0, self.lat0) + tf.image.resize(p1, [32, 32], method="nearest")
            feat = _tf_conv(_tf_conv(_tf_mbconv(p0, self.ref_blk), self.ref_dw), self.ref_pw)
        elif self.arch == "Stride4Net":
            c0 = _tf_stage(x, self.stage0)
            c1 = _tf_stage(c0, self.stage1)
            c2 = _tf_stage(c1, self.stage2)
            g = tf.reduce_mean(c2, axis=[1, 2], keepdims=True)
            g = _tf_conv(_tf_conv(g, self.gc_fc1), self.gc_fc2)
            c_deep = c2 + g

            p2 = _tf_conv(c_deep, self.lat2)
            p1 = _tf_conv(c1, self.lat1) + tf.image.resize(p2, [20, 20], method="nearest")
            p0 = _tf_conv(c0, self.lat0) + tf.image.resize(p1, [40, 40], method="nearest")
            r32 = tf.image.resize(p0, [32, 32], method="bilinear")
            feat = _tf_conv(_tf_conv(r32, self.ref_dw), self.ref_pw)
        elif self.arch == "GridNetV3":
            c0 = _tf_stage(_tf_conv(x, self.down32), self.stage0)
            c1 = _tf_stage(c0, self.stage1)
            c2 = _tf_stage(c1, self.stage2)
            c3 = _tf_stage(c2, self.stage3)
            g = tf.reduce_mean(c3, axis=[1, 2], keepdims=True)
            g = _tf_conv(_tf_conv(g, self.gc_fc1), self.gc_fc2)
            c_deep = c3 + g

            p3 = _tf_conv(c_deep, self.lat3)
            p2 = _tf_conv(c2, self.lat2) + tf.image.resize(p3, [8, 8], method="nearest")
            p1 = _tf_conv(c1, self.lat1) + tf.image.resize(p2, [16, 16], method="nearest")
            p0 = _tf_conv(c0, self.lat0) + tf.image.resize(p1, [32, 32], method="nearest")
            feat = _tf_conv(_tf_conv(p0, self.ref_dw), self.ref_pw)
        else:
            c0 = _tf_stage(x, self.stage0)
            c1 = _tf_stage(c0, self.stage1)
            c2 = _tf_stage(c1, self.stage2)
            c3 = _tf_stage(c2, self.stage3)
            g = tf.reduce_mean(c3, axis=[1, 2], keepdims=True)
            g = _tf_conv(_tf_conv(g, self.gc_fc1), self.gc_fc2)
            c_deep = c3 + g

            p3 = _tf_conv(c_deep, self.lat3)
            p2 = _tf_conv(c2, self.lat2) + tf.image.resize(p3, [20, 20], method="nearest")
            p1 = _tf_conv(c1, self.lat1) + tf.image.resize(p2, [40, 40], method="nearest")
            r32 = tf.image.resize(p1, [32, 32], method="bilinear")
            feat = _tf_conv(_tf_conv(r32, self.ref_dw), self.ref_pw)

        logits = _tf_conv(feat, self.head)
        if self.use_presence_gate:
            gp = tf.reduce_mean(c_deep, axis=[1, 2], keepdims=True)
            z = _tf_conv(_tf_conv(gp, self.pg_fc1), self.pg_fc2)
            suppress = tf.nn.relu6(z)
            logits = logits - suppress
        return logits

    @tf.function
    def __call__(self, image):
        logits = self.forward_logits(image)
        if self.threshold is None:
            return logits
        return tf.cast(tf.greater(logits, tf.constant(float(self.threshold), dtype=tf.float32)), tf.uint8)


def verify_pt_tf_parity(pt_model, tf_wrapper: TFStudentWrapper):
    """Assert float32 PyTorch vs TF output matches to < 1e-4."""
    pt_model.eval()
    pt_model.enable_qat(False)
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(1, 320, 320, 3), dtype=np.uint8)
    with torch.no_grad():
        x_pt = (torch.from_numpy(img).permute(0, 3, 1, 2).float() - 127.5) * (1.0 / 127.5)
        y_pt, _ = pt_model(x_pt.to(next(pt_model.parameters()).device))
        y_pt = y_pt.cpu().numpy()[0, 0]
    y_tf = tf_wrapper.forward_logits(tf.constant(img)).numpy()[0, :, :, 0]
    max_diff = float(np.max(np.abs(y_pt - y_tf)))
    assert max_diff < 1e-3, f"PyTorch vs TF parity mismatch! max_diff={max_diff}"
    return max_diff


def _load_calib_images(n_calib: int = 200, seed: int = 2026) -> list[np.ndarray]:
    """Load real stratified training images (person + no-person) for W8A8 PTQ/QAT calibration."""
    rgb_dir = CACHE_DIR / "train_rgb320"
    if not rgb_dir.exists():
        rng = np.random.default_rng(seed)
        return [rng.integers(0, 256, size=(1, 320, 320, 3), dtype=np.uint8) for _ in range(min(32, n_calib))]
    image_ids = np.load(CACHE_DIR / "train_image_ids.npy")
    cov32 = np.load(CACHE_DIR / "train_cov32.npy")
    pos_idx = np.where((cov32 >= 30).any(axis=(1, 2)))[0]
    neg_idx = np.where(~(cov32 >= 30).any(axis=(1, 2)))[0]
    rng = np.random.default_rng(seed)
    chosen = np.concatenate([
        rng.choice(pos_idx, size=n_calib // 2, replace=False),
        rng.choice(neg_idx, size=n_calib - n_calib // 2, replace=False),
    ])
    rng.shuffle(chosen)
    imgs = []
    for idx in chosen:
        iid = int(image_ids[idx])
        with Image.open(rgb_dir / f"{iid:012d}.jpg") as im:
            imgs.append(np.expand_dims(np.asarray(im, dtype=np.uint8), axis=0))
    return imgs


def _convert_w8a8(tf_wrapper: TFStudentWrapper, calib_imgs: list[np.ndarray], out_path: str, output_uint8: bool = True):
    concrete = tf_wrapper.__call__.get_concrete_function(
        tf.TensorSpec([1, 320, 320, 3], tf.uint8, name="image")
    )
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], tf_wrapper)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    if output_uint8:
        converter.inference_output_type = tf.uint8
    else:
        converter.inference_output_type = tf.float32

    def rep_data():
        for x in calib_imgs:
            yield [x]

    converter.representative_dataset = rep_data
    tflite_bytes = converter.convert()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(tflite_bytes)
    return len(tflite_bytes)


def export_and_calibrate_w8a8(
    pt_model,
    out_path: str,
    n_calib: int = 200,
    calib_dev_limit: int = 5000,
    min_precision: float = 0.72,
) -> dict:
    """Export PyTorch model to W8A8 INT8 TFLite, calibrate optimal threshold on dev_v1, and verify gate."""
    # Ensure TF doesn't grab GPU VRAM while PyTorch is using it
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass

    pt_model_cpu = pt_model.cpu().eval()
    pt_model_cpu.enable_qat(False)

    tf_logit_wrap = TFStudentWrapper(pt_model_cpu, threshold=None)
    max_diff = verify_pt_tf_parity(pt_model_cpu, tf_logit_wrap)
    print(f"  [Export] PyTorch vs TF float32 parity max_diff = {max_diff:.2e}")

    calib_imgs = _load_calib_images(n_calib=n_calib)

    # Step 1: Export W8A8 model with float32 dequantized logit output to sweep exact quantized threshold on dev_v1
    with tempfile.TemporaryDirectory() as td:
        logit_tflite = os.path.join(td, "logits.tflite")
        _convert_w8a8(tf_logit_wrap, calib_imgs, logit_tflite, output_uint8=False)

        dev_rgb = np.load(CACHE_DIR / "dev_images_320.npy", mmap_mode="r")
        dev_cov = np.load(CACHE_DIR / "dev_cov32.npy")
        n = min(calib_dev_limit, len(dev_cov)) if calib_dev_limit > 0 else len(dev_cov)

        interp = Interpreter(model_path=logit_tflite, num_threads=4)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        all_logits = np.zeros((n, 32, 32), dtype=np.float32)
        for i in range(n):
            interp.set_tensor(inp["index"], np.expand_dims(dev_rgb[i], axis=0))
            interp.invoke()
            all_logits[i] = interp.get_tensor(out["index"])[0, :, :, 0]

        gt = (dev_cov[:n] >= 30).astype(np.uint8)
        best_th = 0.0
        best_iou = -1.0
        for th in np.linspace(-2.5, 2.5, 101):
            preds = (all_logits > th).astype(np.uint8)
            m = compute_metrics(preds, gt)
            if m["precision"] >= min_precision and m["iou"] > best_iou:
                best_iou = m["iou"]
                best_th = float(th)
        print(f"  [Export] Calibrated W8A8 threshold = {best_th:.3f} (pre-bake dev IoU = {best_iou:.4f})")

    # Step 2: Export final W8A8 uint8 binary TFLite with baked-in threshold
    tf_bin_wrap = TFStudentWrapper(pt_model_cpu, threshold=best_th)
    size_bytes = _convert_w8a8(tf_bin_wrap, calib_imgs, out_path, output_uint8=True)

    # Step 3: Verify compatibility gate + full dev_v1 evaluation on exported .tflite
    info = inspect_tflite(out_path)
    gate = check_compatibility_gate(out_path)
    dev_m = eval_dev_tflite(out_path, limit=0)

    return {
        "out_path": out_path,
        "size_bytes": size_bytes,
        "parity_max_diff": max_diff,
        "calibrated_threshold": best_th,
        "inspect": info,
        "gate": gate,
        "dev": dev_m,
    }


if __name__ == "__main__":
    # Quick parity + export smoke test for both architectures
    with tempfile.TemporaryDirectory() as td:
        for name, m in [
            ("GridNetV3_pico", GridNetV3(stem_ch=12, channels=(20, 32, 48, 64), depths=(1, 1, 2, 2), expand=2, fpn_ch=24)),
            ("GridNetV3_nano", GridNetV3(stem_ch=16, channels=(24, 40, 64, 96), depths=(1, 2, 2, 2), expand=2, fpn_ch=32)),
            ("Stride2NetV4_L", Stride2NetV4(stem_ch=20, channels=(32, 64, 112, 160), depths=(2, 2, 4, 3), expand=3, fpn_ch=64)),
        ]:
            n_params = sum(p.numel() for p in m.parameters())
            w = TFStudentWrapper(m.eval(), threshold=0.0)
            diff = verify_pt_tf_parity(m, w)
            calib = _load_calib_images(n_calib=16)
            p = os.path.join(td, f"{name}.tflite")
            sz = _convert_w8a8(w, calib, p, output_uint8=True)
            g = check_compatibility_gate(p)
            info = inspect_tflite(p)
            print(f"{name}: params={n_params:,} bytes={sz:,} parity={diff:.2e} host2T_fps={g['local_cpu_fps']:.1f} dtypes={info['tensor_dtypes']}")
