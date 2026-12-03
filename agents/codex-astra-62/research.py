import argparse
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from data import CACHE, SPLIT

L = tf.keras.layers
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)


def conv(x, width, kernel=1, stride=1, depthwise=False):
    layer = (L.DepthwiseConv2D(kernel, strides=stride, padding='same', use_bias=False)
             if depthwise else
             L.Conv2D(width, kernel, strides=stride, padding='same', use_bias=False))
    return L.ReLU()(L.BatchNormalization()(layer(x)))


def block(x, width, expansion=2, stride=1, identity_init=False):
    y = conv(x, width * expansion)
    y = conv(y, width * expansion, 3, stride, depthwise=True)
    gamma = 'zeros' if identity_init else 'ones'
    y = L.BatchNormalization(gamma_initializer=gamma)(L.Conv2D(width, 1, use_bias=False)(y))
    if stride == 1 and x.shape[-1] == width:
        y = L.Add()([x, y])
    return L.ReLU()(y)


def build(scale, grid_stem=False, fine_stem=False, native_resize=True,
          context_blocks=0, fused_downsample=False, expose_context=False):
    widths = [int(round(w * scale / 8)) * 8 for w in (24, 40, 64, 96, 128)]
    a, b, c, d, e = widths
    x = L.Input((320, 320, 3))
    if fine_stem:
        y = conv(x, max(8, a // 2), 5, 2)
        y = conv(y, a, 5, 5)
    elif grid_stem:
        y = conv(x, a, 12, 10)
    else:
        y = conv(x, a, 7, 5)
        y = conv(y, a, 3, 2, depthwise=True)
    s32 = block(conv(y, b), b)
    downsample = fused_transition if fused_downsample else depthwise_transition
    s16 = block(downsample(s32, c), c)
    s8 = block(downsample(s16, d), d)
    s4 = block(downsample(s8, e), e)
    if context_blocks:
        context_input = L.Input((4, 4, e))
        context = context_input
        for _ in range(context_blocks):
            context = block(context, e, identity_init=True)
        s4 = tf.keras.Model(context_input, context, name='context_blocks')(s4)
    y = decode(s4, s8, d, (grid_stem or fine_stem) and native_resize)
    y = decode(y, s16, c, (grid_stem or fine_stem) and native_resize)
    y = decode(y, s32, b, (grid_stem or fine_stem) and native_resize)
    logits = L.Conv2D(1, 1, dtype='float32')(y)
    return tf.keras.Model(x, (logits, s4) if expose_context else logits)


def fused_transition(x, width):
    return conv(x, width, kernel=3, stride=2)


def depthwise_transition(x, width):
    return block(x, width, stride=2)


def decode(x, skip, width, native_resize):
    x = conv(x, width)
    if native_resize:
        size = tuple(skip.shape[1:3])
        x = L.Lambda(lambda tensor: tf.image.resize(tensor, size, method='nearest'))(x)
    else:
        x = L.UpSampling2D()(x)
    return block(L.Add()([x, skip]), width)


def warm_start_context(target, source, checkpoint):
    source.load_weights(checkpoint)
    unchanged = [layer for layer in target.layers if layer.name != 'context_blocks']
    for old, new in zip(source.layers, unchanged, strict=True):
        assert type(old) is type(new)
        new.set_weights(old.get_weights())


def available(ids):
    return [i for i in ids if (CACHE / f'{i}.mask').exists()]


def sample_small_masks(ids, limit):
    """Favor small foreground masks while keeping the original empty-mask count."""
    areas = np.array([np.fromfile(CACHE / f'{i}.mask', dtype=np.uint8).sum() for i in ids])
    candidates = np.asarray(ids)
    positives = areas > 0
    positive_count = int(positives[:limit].sum())
    weights = np.where(areas[positives] <= 63, 3., 1.)
    rng = np.random.default_rng(42)
    chosen = rng.choice(candidates[positives], positive_count, replace=False,
                        p=weights / weights.sum())
    empty = candidates[:limit][~positives[:limit]]
    return rng.permutation(np.concatenate((chosen, empty))).tolist()


def paths(ids):
    return [str(CACHE / str(i)) for i in ids]


def raw(path):
    x = tf.io.decode_png(tf.io.read_file(path + '.png'), channels=3)
    x = tf.ensure_shape(x, (320, 320, 3))
    y = tf.io.decode_raw(tf.io.read_file(path + '.mask'), tf.uint8)
    return x, tf.reshape(y, (32, 32, 1))


def mosaic_batch(images, masks):
    """Build four-image composites with aligned image and target quadrants."""
    images = tf.image.resize(images, (160, 160), antialias=True)
    masks = tf.cast(tf.image.resize(masks, (16, 16), method='area') >= .3, tf.float32)

    def tile(values):
        top = tf.concat((values, tf.roll(values, 1, axis=0)), axis=2)
        bottom = tf.concat((tf.roll(values, 2, axis=0), tf.roll(values, 3, axis=0)), axis=2)
        return tf.concat((top, bottom), axis=1)

    return tile(images), tile(masks)


def dataset(ids, batch, training, mosaic=False, teacher_cache=None, coverage=False):
    teachers = [str(teacher_cache / f'{i}.logits') for i in ids] if teacher_cache else [''] * len(ids)
    ds = tf.data.Dataset.from_tensor_slices((paths(ids), teachers))
    if training:
        ds = ds.shuffle(len(ids), seed=42)

    def augment(path, soft_path):
        x, y = raw(path)
        y = tf.cast(y, tf.float32)
        if coverage:
            counts = tf.io.decode_raw(tf.io.read_file(path + '.coverage'), tf.uint8)
            occupancy = tf.cast(tf.reshape(counts, (32, 32, 1)), tf.float32) / 100
            y = tf.concat((y, occupancy), axis=-1)
        if teacher_cache:
            logits = tf.io.decode_raw(tf.io.read_file(soft_path), tf.float16)
            y = tf.concat((y, tf.cast(tf.reshape(logits, (32, 32, 1)), tf.float32)), axis=-1)
        x = tf.cast(x, tf.float32) / 255
        if training:
            x, y = tf.cond(tf.random.uniform(()) < .5,
                           lambda: (tf.reverse(x, [1]), tf.reverse(y, [1])),
                           lambda: (x, y))
            x = tf.clip_by_value(tf.image.random_brightness(
                tf.image.random_contrast(x, .8, 1.2), .10), 0, 1)
        return x, y

    options = tf.data.Options()
    options.threading.private_threadpool_size = 3
    ds = ds.map(augment, num_parallel_calls=3).batch(batch)
    if training and mosaic:
        ds = ds.map(
            lambda x, y: tf.cond(tf.random.uniform(()) < .25,
                                 lambda: mosaic_batch(x, y), lambda: (x, y)),
            num_parallel_calls=1,
        )
    return ds.prefetch(2).with_options(options)


def loss(y, logits):
    p = tf.sigmoid(logits)
    intersection = tf.reduce_sum(y * p, axis=(1, 2, 3))
    union = tf.reduce_sum(y + p - y * p, axis=(1, 2, 3))
    bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
    return bce + .35 * tf.reduce_mean(1 - (intersection + 1) / (union + 1))


def coverage_loss(target, logits):
    hard, occupancy = tf.split(target, 2, axis=-1)
    soft = tf.clip_by_value(.5 + (occupancy - .3) / .4, 0., 1.)
    coverage_bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=soft, logits=logits)
    return .75 * loss(hard, logits) + .25 * tf.reduce_mean(coverage_bce)


def focal_iou_loss(y, logits):
    probabilities = tf.sigmoid(logits)
    correct_probability = y * probabilities + (1 - y) * (1 - probabilities)
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits)
    focal = tf.reduce_mean(tf.square(1 - correct_probability) * bce)
    axes = (1, 2, 3)
    intersection = tf.reduce_sum(y * probabilities, axis=axes)
    union = tf.reduce_sum(y + probabilities - y * probabilities, axis=axes)
    iou_loss = tf.reduce_mean(1 - (intersection + 1) / (union + 1))
    return .5 * tf.reduce_mean(bce) + .5 * focal + .35 * iou_loss


def distillation_loss(target, logits):
    hard, teacher = tf.split(target, 2, axis=-1)
    temperature = 2.
    soft = tf.sigmoid(teacher / temperature)
    imitation = tf.nn.sigmoid_cross_entropy_with_logits(labels=soft, logits=logits / temperature)
    return .75 * loss(hard, logits) + .25 * temperature ** 2 * tf.reduce_mean(imitation)


def foreground_balanced_loss(y, logits):
    axes = (1, 2, 3)
    positive = tf.reduce_sum(y, axis=axes)
    negative = tf.reduce_sum(1 - y, axis=axes)
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits)
    person_bce = tf.math.divide_no_nan(tf.reduce_sum(y * bce, axis=axes), positive)
    background_bce = tf.math.divide_no_nan(tf.reduce_sum((1 - y) * bce, axis=axes), negative)
    p = tf.sigmoid(logits)
    intersection = tf.reduce_sum(y * p, axis=axes)
    union = tf.reduce_sum(y + p - y * p, axis=axes)
    soft_iou_loss = tf.where(positive > 0, 1 - (intersection + 1) / (union + 1), 0.)
    return tf.reduce_mean(background_bce + .6 * person_bce + .4 * soft_iou_loss)


def metrics(pred, target):
    pred = pred.reshape(len(pred), -1).astype(bool)
    target = target.reshape(len(target), -1).astype(bool)
    tp = (pred & target).sum(1)
    union = (pred | target).sum(1)
    count = pred.sum(1)
    iou = np.divide(tp, union, out=np.ones(len(tp)), where=union > 0)
    has_person = target.any(axis=1)
    positive_iou = float(iou[has_person].mean()) if has_person.any() else None
    precision = np.divide(tp, count, out=np.ones(len(tp)), where=count > 0).mean()
    return dict(iou=float(iou.mean()), precision=float(precision), fdr=float(1 - precision),
                positive_iou=positive_iou, empty_prediction_rate=float((count == 0).mean()))


def export(model, ids, threshold, output, direct_input=False, compact=False,
           peak_weight=0., mean_weight=0., presence_weight=0.):
    input_dtype = tf.float32 if direct_input else tf.uint8
    spec = tf.TensorSpec((1, 320, 320, 3), input_dtype, name='rgb')
    class Segmenter(tf.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        @tf.function(input_signature=[spec])
        def serve(self, rgb):
            normalized = rgb if direct_input else tf.cast(rgb, tf.float32) / 255
            prediction = self.model(normalized, training=False)
            if presence_weight:
                logits, presence = prediction
                cutoff = threshold + presence_weight * tf.reshape(presence, (1, 1, 1, 1))
            else:
                logits = prediction
                cutoff = threshold
            if peak_weight:
                cutoff = cutoff + peak_weight * tf.reduce_max(logits, (1, 2, 3), keepdims=True)
            if mean_weight:
                cutoff = cutoff + mean_weight * tf.reduce_mean(logits, (1, 2, 3), keepdims=True)
            return {'mask': tf.cast(logits > cutoff, tf.uint8)}

    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    segmenter = Segmenter()
    frozen = convert_variables_to_constants_v2(segmenter.serve.get_concrete_function())

    class FrozenSegmenter(tf.Module):
        @tf.function(input_signature=[spec])
        def serve(self, rgb):
            return {'mask': frozen(rgb)[0]}

    module = FrozenSegmenter()
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        tf.saved_model.save(module, directory, signatures={'serving_default': module.serve})
        converter = tf.lite.TFLiteConverter.from_saved_model(directory)
        if ids is not None:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            if direct_input:
                converter.inference_input_type = tf.uint8

            def samples():
                def input_array(x):
                    return x.astype(np.float32) / 255 if direct_input else x

                if direct_input:
                    # Anchor the byte-to-normalized-RGB mapping at both endpoints.
                    yield [np.zeros((1, 320, 320, 3), np.float32)]
                    yield [np.ones((1, 320, 320, 3), np.float32)]
                if not ids:
                    rng = np.random.default_rng(42)
                    for _ in range(16):
                        yield [input_array(rng.integers(0, 256, (1, 320, 320, 3), np.uint8))]
                for i in paths(ids[:256]):
                    x, _ = raw(tf.constant(i))
                    yield [input_array(x.numpy()[None])]

            converter.representative_dataset = samples
        artifact = converter.convert()
    if compact:
        artifact = compact_tensor_names(artifact)
    Path(output).write_bytes(artifact)


def compact_tensor_names(artifact):
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAs(artifact, 0))
    for graph in model.subgraphs:
        external = set(graph.inputs) | set(graph.outputs)
        for index, tensor in enumerate(graph.tensors):
            if index not in external:
                tensor.name = f't{index}'.encode()
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b'TFL3')
    return bytes(builder.Output())


def metrics_by_area(predictions, targets):
    area = targets.reshape(len(targets), -1).sum(axis=1)
    bins = ((0, 0), (1, 15), (16, 63), (64, 255), (256, 1024))
    summary = {}
    for lower, upper in bins:
        matches = (area >= lower) & (area <= upper)
        if matches.any():
            summary[f'{lower}-{upper}'] = {
                'images': int(matches.sum()),
                **metrics(predictions[matches], targets[matches]),
            }
    return summary


def evaluate(output, ids, area_bins=False):
    from PIL import Image
    from ai_edge_litert.interpreter import Interpreter

    model = Interpreter(model_path=output, num_threads=2)
    model.allocate_tensors()
    signatures = model.get_signature_list()
    assert len(signatures) == 1
    signature = next(iter(signatures.values()))
    assert len(signature['inputs']) == len(signature['outputs']) == 1
    (inp,), (out,) = model.get_input_details(), model.get_output_details()
    assert inp['dtype'] == out['dtype'] == np.uint8
    assert list(inp['shape']) == [1, 320, 320, 3]
    assert list(out['shape']) == [1, 32, 32, 1]
    def invoke(rgb):
        model.set_tensor(inp['index'], rgb)
        model.invoke()
        result = model.get_tensor(out['index'])
        assert result.max() <= 1
        return result
    black = np.zeros(inp['shape'], np.uint8)
    rng = np.random.default_rng(2026)
    for x in (black, np.full_like(black, 255), rng.integers(0, 256, inp['shape'], np.uint8)):
        invoke(x)
    model.set_tensor(inp['index'], black)
    for _ in range(10):
        model.invoke()
    start = time.perf_counter()
    for _ in range(100):
        model.invoke()
    result = {'host_fps': 100 / (time.perf_counter() - start),
              'bytes': Path(output).stat().st_size,
              'int8_tensors': sum(t['dtype'] == np.int8 for t in model.get_tensor_details())}
    if ids:
        preds, targets = [], []
        for path in paths(ids):
            with Image.open(path + '.png') as im:
                preds.append(invoke(np.asarray(im)[None]))
            targets.append(np.fromfile(path + '.mask', dtype=np.uint8))
        predictions, targets = np.asarray(preds), np.asarray(targets)
        result.update(metrics(predictions, targets), dev_images=len(ids))
        if area_bins:
            result['area_bins'] = metrics_by_area(predictions, targets)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--scale', type=float, default=1)
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--limit', type=int, default=16000)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--resume')
    parser.add_argument('--fused-downsample', action='store_true')
    parser.add_argument('--context-blocks', type=int, choices=range(5), default=0)
    parser.add_argument('--expand-context', action='store_true')
    parser.add_argument('--teacher-cache', type=Path)
    parser.add_argument('--small-mask-sampling', action='store_true')
    parser.add_argument('--mosaic', action='store_true')
    objectives = parser.add_mutually_exclusive_group()
    objectives.add_argument('--foreground-balanced', action='store_true')
    objectives.add_argument('--focal-iou', action='store_true')
    objectives.add_argument('--soft-coverage', action='store_true')
    parser.add_argument('--compact', action='store_true')
    stems = parser.add_mutually_exclusive_group()
    stems.add_argument('--grid-stem', action='store_true')
    stems.add_argument('--fine-stem', action='store_true')
    parser.add_argument('--direct-input', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.expand_context and not (args.resume and args.context_blocks):
        parser.error('--expand-context requires a checkpoint and positive --context-blocks')
    if args.teacher_cache and (args.mosaic or args.foreground_balanced or args.focal_iou or args.soft_coverage):
        parser.error('--teacher-cache uses the unmodified segmentation objective and pixel grid')
    if args.soft_coverage and args.mosaic:
        parser.error('--soft-coverage requires the original grid')
    tf.keras.utils.set_random_seed(42)
    output = f'artifacts/{args.name}.tflite'
    if not args.smoke and tf.config.list_physical_devices('GPU'):
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    architecture = dict(
        scale=args.scale, grid_stem=args.grid_stem, fine_stem=args.fine_stem,
        fused_downsample=args.fused_downsample,
    )
    model = build(**architecture, native_resize=args.smoke, context_blocks=args.context_blocks)
    if args.smoke:
        export(model, [], 0., output, args.direct_input, args.compact)
        print(evaluate(output, []), flush=True)
        return

    split = json.loads(SPLIT.read_text())
    dev = split['dev']
    train = (sample_small_masks(split['train'], args.limit) if args.small_mask_sampling
             else split['train'][:args.limit])
    if len(available(train + dev)) != len(train) + len(dev):
        raise RuntimeError('Training and development cache must be complete')
    if args.soft_coverage:
        missing = next((i for i in train if not (CACHE / f'{i}.coverage').is_file()), None)
        if missing is not None:
            raise RuntimeError(f'Coverage cache is missing training image {missing}')
    if args.teacher_cache:
        missing = next((i for i in train if not (args.teacher_cache / f'{i}.logits').is_file()), None)
        if missing is not None:
            raise RuntimeError(f'Teacher cache is missing training image {missing}')
    checkpoint = f'checkpoints/{args.name}.weights.h5'
    if args.resume:
        resume_path = f'checkpoints/{args.resume}.weights.h5'
        if args.expand_context:
            source = build(**architecture, native_resize=False)
            warm_start_context(model, source, resume_path)
        else:
            model.load_weights(resume_path)
    training = dataset(train, args.batch, True, mosaic=args.mosaic,
                       teacher_cache=args.teacher_cache, coverage=args.soft_coverage)
    eval_ds = dataset(dev, args.batch, False)
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        args.lr, max(1, args.epochs * len(training)), alpha=.1)
    objective = foreground_balanced_loss if args.foreground_balanced else loss
    if args.focal_iou:
        objective = focal_iou_loss
    if args.soft_coverage:
        objective = coverage_loss
    if args.teacher_cache:
        objective = distillation_loss
    model.compile(tf.keras.optimizers.AdamW(schedule, weight_decay=1e-4), loss=objective)
    if args.epochs:
        model.fit(training, epochs=args.epochs, verbose=2, callbacks=[
            tf.keras.callbacks.ModelCheckpoint(checkpoint, save_weights_only=True)
        ])
    logits = model.predict(eval_ds, verbose=0)
    targets = np.concatenate([y.numpy() for _, y in eval_ds])
    thresholds = np.arange(-3, 3.01, .25)
    best = max(thresholds, key=lambda t: metrics(logits > t, targets)['iou'])
    float_dev = metrics(logits > best, targets)
    float_threshold_curve = {str(t): metrics(logits > t, targets) for t in thresholds}
    tf.keras.mixed_precision.set_global_policy('float32')
    inference = build(**architecture, context_blocks=args.context_blocks)
    inference.set_weights(model.get_weights())
    export(inference, train, float(best), output, args.direct_input, args.compact)
    result = {'configuration': vars(args), 'logit_threshold': float(best), 'float_dev': float_dev, 'float_threshold_curve': float_threshold_curve,
              **evaluate(output, dev)}
    Path(f'artifacts/{args.name}.local.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
