"""Smoke-test W8A8 TFLite export + benchmark XNNPACK INT8 stem/architecture speed."""

import os
import tempfile
import numpy as np
import tensorflow as tf
from eval_tflite import inspect_tflite, check_compatibility_gate

# Disable TF GPU for quick CPU conversion/bench so we don't allocate VRAM unnecessarily
tf.config.set_visible_devices([], "GPU")


def export_w8a8(module: tf.Module, out_path: str, n_calib: int = 16):
    """Export a tf.Module with uint8 [1,320,320,3] -> uint8 [1,32,32,1] as full W8A8 INT8 TFLite."""
    concrete = module.__call__.get_concrete_function(
        tf.TensorSpec([1, 320, 320, 3], tf.uint8, name="image")
    )
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], module)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    rng = np.random.default_rng(42)
    def rep_data():
        for _ in range(n_calib):
            yield [rng.integers(0, 256, size=(1, 320, 320, 3), dtype=np.uint8)]

    converter.representative_dataset = rep_data
    tflite_bytes = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_bytes)
    return len(tflite_bytes)


class SmokeStride5Net(tf.Module):
    """Tiny stride-5 -> stride-2 -> 32x32/16x16/8x8 UNet-FPN smoke test."""
    def __init__(self, c1=16, c2=32, c3=48, c4=64, use_s2d=False):
        super().__init__()
        self.use_s2d = use_s2d
        if use_s2d:
            self.w1 = tf.Variable(tf.random.normal([1, 1, 75, c1], stddev=0.05))
        else:
            self.w1 = tf.Variable(tf.random.normal([5, 5, 3, c1], stddev=0.05))
        self.b1 = tf.Variable(tf.zeros([c1]))

        # 64 -> 32
        self.w2 = tf.Variable(tf.random.normal([3, 3, c1, c2], stddev=0.05))
        self.b2 = tf.Variable(tf.zeros([c2]))

        # 32 -> 16
        self.w3_dw = tf.Variable(tf.random.normal([3, 3, c2, 1], stddev=0.05))
        self.w3_pw = tf.Variable(tf.random.normal([1, 1, c2, c3], stddev=0.05))
        self.b3 = tf.Variable(tf.zeros([c3]))

        # 16 -> 8
        self.w4_dw = tf.Variable(tf.random.normal([3, 3, c3, 1], stddev=0.05))
        self.w4_pw = tf.Variable(tf.random.normal([1, 1, c3, c4], stddev=0.05))
        self.b4 = tf.Variable(tf.zeros([c4]))

        # Decoder projections to c2 at 32x32
        self.up4 = tf.Variable(tf.random.normal([1, 1, c4, c2], stddev=0.05))
        self.up4_b = tf.Variable(tf.zeros([c2]))
        self.up3 = tf.Variable(tf.random.normal([1, 1, c3, c2], stddev=0.05))
        self.up3_b = tf.Variable(tf.zeros([c2]))

        # Head
        self.head_w = tf.Variable(tf.random.normal([1, 1, c2, 1], stddev=0.05))
        self.head_b = tf.Variable(tf.zeros([1]))

    @tf.function
    def __call__(self, image):
        x = (tf.cast(image, tf.float32) - 127.5) * (1.0 / 127.5)
        if self.use_s2d:
            x = tf.nn.space_to_depth(x, block_size=5)
            x = tf.nn.relu6(tf.nn.conv2d(x, self.w1, strides=1, padding="VALID") + self.b1)
        else:
            x = tf.nn.relu6(tf.nn.conv2d(x, self.w1, strides=5, padding="VALID") + self.b1)
        # 64 -> 32
        p32 = tf.nn.relu6(tf.nn.conv2d(x, self.w2, strides=2, padding="SAME") + self.b2)
        # 32 -> 16
        p16 = tf.nn.depthwise_conv2d(p32, self.w3_dw, strides=[1, 2, 2, 1], padding="SAME")
        p16 = tf.nn.relu6(tf.nn.conv2d(p16, self.w3_pw, strides=1, padding="VALID") + self.b3)
        # 16 -> 8
        p8 = tf.nn.depthwise_conv2d(p16, self.w4_dw, strides=[1, 2, 2, 1], padding="SAME")
        p8 = tf.nn.relu6(tf.nn.conv2d(p8, self.w4_pw, strides=1, padding="VALID") + self.b4)

        # Fuse back to 32x32
        u16 = tf.image.resize(tf.nn.conv2d(p16, self.up3, strides=1, padding="VALID") + self.up3_b, [32, 32], method="nearest")
        u8 = tf.image.resize(tf.nn.conv2d(p8, self.up4, strides=1, padding="VALID") + self.up4_b, [32, 32], method="nearest")
        feat = tf.nn.relu6(p32 + u16 + u8)
        logits = tf.nn.conv2d(feat, self.head_w, strides=1, padding="VALID") + self.head_b
        mask = tf.cast(tf.greater(logits, 0.0), tf.uint8)
        return mask


class SmokeStride2Net(tf.Module):
    """Stride-2 stem (320->160->80->40->20->10) then resize to 32x32."""
    def __init__(self, c1=16, c2=32, c3=48, c4=64):
        super().__init__()
        self.w1 = tf.Variable(tf.random.normal([3, 3, 3, c1], stddev=0.05))
        self.b1 = tf.Variable(tf.zeros([c1]))
        self.w2_dw = tf.Variable(tf.random.normal([3, 3, c1, 1], stddev=0.05))
        self.w2_pw = tf.Variable(tf.random.normal([1, 1, c1, c2], stddev=0.05))
        self.b2 = tf.Variable(tf.zeros([c2]))
        self.w3_dw = tf.Variable(tf.random.normal([3, 3, c2, 1], stddev=0.05))
        self.w3_pw = tf.Variable(tf.random.normal([1, 1, c2, c3], stddev=0.05))
        self.b3 = tf.Variable(tf.zeros([c3]))
        self.w4_dw = tf.Variable(tf.random.normal([3, 3, c3, 1], stddev=0.05))
        self.w4_pw = tf.Variable(tf.random.normal([1, 1, c3, c4], stddev=0.05))
        self.b4 = tf.Variable(tf.zeros([c4]))
        self.head_w = tf.Variable(tf.random.normal([1, 1, c4, 1], stddev=0.05))
        self.head_b = tf.Variable(tf.zeros([1]))

    @tf.function
    def __call__(self, image):
        x = (tf.cast(image, tf.float32) - 127.5) * (1.0 / 127.5)
        x = tf.nn.relu6(tf.nn.conv2d(x, self.w1, strides=2, padding="SAME") + self.b1)
        x = tf.nn.depthwise_conv2d(x, self.w2_dw, strides=[1, 2, 2, 1], padding="SAME")
        x = tf.nn.relu6(tf.nn.conv2d(x, self.w2_pw, strides=1, padding="VALID") + self.b2)
        x = tf.nn.depthwise_conv2d(x, self.w3_dw, strides=[1, 2, 2, 1], padding="SAME")
        x = tf.nn.relu6(tf.nn.conv2d(x, self.w3_pw, strides=1, padding="VALID") + self.b3)
        x = tf.nn.depthwise_conv2d(x, self.w4_dw, strides=[1, 2, 2, 1], padding="SAME")
        x = tf.nn.relu6(tf.nn.conv2d(x, self.w4_pw, strides=1, padding="VALID") + self.b4)
        x = tf.image.resize(x, [32, 32], method="bilinear")
        logits = tf.nn.conv2d(x, self.head_w, strides=1, padding="VALID") + self.head_b
        mask = tf.cast(tf.greater(logits, 0.0), tf.uint8)
        return mask


def main():
    with tempfile.TemporaryDirectory() as td:
        for name, mod in [
            ("stride5_conv_nano", SmokeStride5Net(16, 32, 48, 64, use_s2d=False)),
            ("stride5_s2d_nano", SmokeStride5Net(16, 32, 48, 64, use_s2d=True)),
            ("stride2_nano", SmokeStride2Net(16, 32, 48, 64)),
        ]:
            path = os.path.join(td, f"{name}.tflite")
            sz = export_w8a8(mod, path)
            info = inspect_tflite(path)
            gate = check_compatibility_gate(path)
            print(f"\n=== {name} ===")
            print(f"  bytes: {sz:,}  local_cpu_fps: {gate['local_cpu_fps']:.1f} ({gate['local_cpu_ms']:.2f} ms)")
            print(f"  gate_passed: {gate['gate_passed']}  probes: {gate['probe_means']}")
            print(f"  dtypes: {info['tensor_dtypes']}")
            print(f"  ops: {info['op_counts']}")


if __name__ == "__main__":
    main()
