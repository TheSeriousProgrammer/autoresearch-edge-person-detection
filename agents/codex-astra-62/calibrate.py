"""Select a binary threshold on an already-quantized LiteRT segmenter."""
import argparse
import json
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter
import flatbuffers
import numpy as np
from PIL import Image
from tensorflow.lite.python import schema_py_generated as schema

from research import SPLIT, evaluate, metrics, paths


def pack(model):
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b'TFL3')
    return bytes(builder.Output())


def oracle_diagnostics(predictions, targets):
    """Estimate limits of threshold changes using held-out labels."""
    target = targets.reshape(len(targets), -1).astype(bool)
    scores = predictions.reshape(target.shape).astype(np.int16)
    positive = target.any(axis=1)
    best_per_image = np.zeros(len(target))
    best_empty_oracle = 0.
    for threshold in np.append(np.unique(scores), scores.min() - 1):
        pred = scores > threshold
        counts = (pred | target).sum(axis=1)
        intersection = (pred & target).sum(axis=1)
        iou = np.divide(intersection, counts, out=np.ones(len(target)), where=counts > 0)
        best_per_image = np.maximum(best_per_image, iou)
        best_empty_oracle = max(best_empty_oracle, np.where(positive, iou, 1.).mean())
    return {
        'oracle_empty_iou': float(best_empty_oracle),
        'oracle_per_image_threshold_iou': float(best_per_image.mean()),
    }


def calibrate(source, destination, dev, diagnostics=False):
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAs(source, 0))
    (graph,) = model.subgraphs
    (greater,) = [
        op for op in graph.operators
        if model.operatorCodes[op.opcodeIndex].builtinCode == schema.BuiltinOperator.GREATER
    ]
    logit_index, threshold_index = greater.inputs
    logits = graph.tensors[logit_index]
    threshold = graph.tensors[threshold_index]
    assert logits.type == threshold.type == schema.TensorType.INT8
    assert len(logits.quantization.scale) == 1
    outputs = graph.outputs
    graph.outputs = np.append(outputs, np.int32(logit_index))
    probe = Interpreter(model_content=pack(model), num_threads=2)
    graph.outputs = outputs
    probe.allocate_tensors()
    (inp,) = probe.get_input_details()
    predictions, targets = [], []
    for path in paths(dev):
        with Image.open(path + '.png') as image:
            probe.set_tensor(inp['index'], np.asarray(image)[None])
        probe.invoke()
        predictions.append(probe.get_tensor(logit_index)[0])
        targets.append(np.fromfile(path + '.mask', dtype=np.uint8))
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    scores = {int(value): metrics(predictions > value, targets)
              for value in np.unique(predictions)}
    winner = max(scores, key=lambda value: (scores[value]['iou'], scores[value]['precision']))
    # Match quantization parameters so GREATER compares logits and threshold
    # on one scale, equivalent to the integer comparison above.
    threshold.quantization = logits.quantization
    buffer = schema.BufferT()
    buffer.data = np.array([winner], dtype=np.int8).view(np.uint8)
    threshold.buffer = len(model.buffers)
    model.buffers.append(buffer)
    destination.write_bytes(pack(model))
    result = evaluate(str(destination), dev)
    for key in ('iou', 'precision', 'positive_iou', 'empty_prediction_rate'):
        np.testing.assert_allclose(result[key], scores[winner][key], atol=1e-12)
    if diagnostics:
        result.update(oracle_diagnostics(predictions, targets))
    return {'integer_threshold': winner, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--diagnostics', action='store_true')
    args = parser.parse_args()
    dev = json.loads(SPLIT.read_text())['dev']
    result = calibrate(args.model.read_bytes(), args.destination, dev, args.diagnostics)
    args.destination.with_suffix('.local.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
