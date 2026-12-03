"""Generate a tiny quantized brightness segmenter, solely for pipeline testing."""

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s


def create(path: Path, input_size: int = 320, output_size: int = 32) -> None:
    if input_size % output_size:
        raise ValueError("Input must be divisible by output")
    block = input_size // output_size
    m = s.ModelT()
    m.version = 3
    m.description = b"Synthetic brightness mask; NOT a trained person segmenter"
    m.buffers = [s.BufferT(), s.BufferT(), s.BufferT()]
    m.buffers[1].data = np.array([129, 129, 129], dtype=np.uint8)
    m.buffers[2].data = np.zeros(1, dtype=np.int32).view(np.uint8)
    m.operatorCodes = []
    for code in (s.BuiltinOperator.AVERAGE_POOL_2D, s.BuiltinOperator.CONV_2D):
        op = s.OperatorCodeT()
        op.builtinCode = op.deprecatedBuiltinCode = code
        op.version = 1
        m.operatorCodes.append(op)
    g = s.SubGraphT()
    g.name, g.inputs, g.outputs, g.tensors = b"main", [0], [4], []
    for name, shape, dtype, buffer, scale, zero in (
        (b"rgb", [1, input_size, input_size, 3], s.TensorType.UINT8, 0, 1, 0),
        (b"pooled", [1, output_size, output_size, 3], s.TensorType.UINT8, 0, 1, 0),
        (b"weights", [1, 1, 1, 3], s.TensorType.UINT8, 1, 1 / 3, 128),
        (b"bias", [1], s.TensorType.INT32, 2, 1 / 3, 0),
        # Quantized output rounds mean brightness / 255 to literal 0 or 1.
        (b"mask", [1, output_size, output_size, 1], s.TensorType.UINT8, 0, 255, 0),
    ):
        t = s.TensorT()
        t.name, t.shape, t.type, t.buffer = name, shape, dtype, buffer
        t.quantization = s.QuantizationParametersT()
        t.quantization.scale, t.quantization.zeroPoint = [scale], [zero]
        g.tensors.append(t)
    pool = s.OperatorT()
    pool.opcodeIndex, pool.inputs, pool.outputs = 0, [0], [1]
    pool.builtinOptionsType = s.BuiltinOptions.Pool2DOptions
    pool.builtinOptions = s.Pool2DOptionsT()
    pool.builtinOptions.padding = s.Padding.VALID
    pool.builtinOptions.strideW = pool.builtinOptions.strideH = block
    pool.builtinOptions.filterWidth = pool.builtinOptions.filterHeight = block
    conv = s.OperatorT()
    conv.opcodeIndex, conv.inputs, conv.outputs = 1, [1, 2, 3], [4]
    conv.builtinOptionsType = s.BuiltinOptions.Conv2DOptions
    conv.builtinOptions = s.Conv2DOptionsT()
    conv.builtinOptions.padding = s.Padding.VALID
    conv.builtinOptions.strideW = conv.builtinOptions.strideH = 1
    conv.builtinOptions.dilationWFactor = conv.builtinOptions.dilationHFactor = 1
    g.operators = [pool, conv]
    m.subgraphs = [g]
    builder = flatbuffers.Builder(2048)
    builder.Finish(m.Pack(builder), file_identifier=b"TFL3")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(builder.Output())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--input-size", type=int, default=320)
    p.add_argument("--output-size", type=int, default=32)
    a = p.parse_args()
    create(a.path, a.input_size, a.output_size)
    print(a.path)
