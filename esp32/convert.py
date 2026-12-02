"""PyTorch -> Keras -> TensorFlow Lite (TFLite) conversion of the bilateral CNN + CfC model.

The Keras model rebuilds the network of NN.models (SearchableCnn + SearchableCfc in CnnRnn) layer by layer and
takes the trained PyTorch weights unchanged: no retraining and no quantization, float32 throughout. The K
recurrent steps are unrolled, so the TFLite graph is static (fixed batch of one, no loops) and uses only builtin
operators that TensorFlow Lite Micro (TFLM) can run on the ESP32-S3.
"""
import logging

import tensorflow as tf
import torch
from tensorflow import keras
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from NN.models import SearchableCnn


def input_shapes(steps, window, channels):
    """Model inputs, batch of one: K segments, the gap before each segment (s), and each segment's side."""
    return {'x': (1, steps, window, channels), 'step_time': (1, steps), 'side': (1, steps)}


@keras.utils.register_keras_serializable(package='bilateral_gcb')
class UnrolledCfc(keras.layers.Layer):
    """The ncps CfCCell in its default (gated) mode without backbone, unrolled over the K steps:
    h = tanh(ff1(z)) * (1 - g) + g * tanh(ff2(z)), g = sigmoid(time_a(z) * dt + time_b(z)), z = [input, h],
    with dt the raw gap in seconds (at least 1 ms, as in CnnRnn). Returns the hidden state of every step."""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        features = input_shape[0][-1] + self.units
        self.heads = {name: (self.add_weight(name=f'{name}_kernel', shape=(features, self.units), trainable=False),
                             self.add_weight(name=f'{name}_bias', shape=(self.units,), trainable=False))
                      for name in ('ff1', 'ff2', 'time_a', 'time_b')}
        super().build(input_shape)

    def call(self, inputs):
        features, gaps = inputs
        gaps = tf.maximum(gaps, 1e-3)
        state = tf.zeros_like(features[:, 0, :self.units])
        outputs = []
        for t in range(features.shape[1]):
            z = tf.concat([features[:, t], state], axis=-1)
            head = {name: tf.matmul(z, w) + b for name, (w, b) in self.heads.items()}
            gate = tf.sigmoid(head['time_a'] * gaps[:, t, None] + head['time_b'])
            state = tf.tanh(head['ff1']) * (1.0 - gate) + gate * tf.tanh(head['ff2'])
            outputs.append(state)
        return tf.stack(outputs, axis=1)

    def get_config(self):
        return {**super().get_config(), 'units': self.units}


def build_keras_model(encoder, hidden_size, steps, window, channels, time_mean=0.0, time_std=1.0):
    """Keras twin of CnnRnn(SearchableCnn(channels, window, encoder), SearchableCfc(.., [hidden_size], 2)) in
    evaluation mode: dropout is left out, and BatchNorm uses its running statistics.

    The layer names are those of the deployed model (some of them were given automatically by Keras in that
    conversion). The TFLite file stores them, so the same names give the same file (43,028 bytes)."""
    layers = keras.layers
    segment = keras.Input(shape=(window, channels), name='segment')
    h = segment
    for i, stage in enumerate(SearchableCnn._build_trace(channels, window, encoder)):
        if stage['pooled']:
            raise NotImplementedError('max pooling after a convolution is not needed by the final model')
        h = layers.ZeroPadding1D(stage['padding'], name=f'pad_{i}')(h)
        h = layers.Conv1D(stage['channels_out'], stage['kernel'], strides=stage['stride'], name=f'conv_{i}')(h)
        h = layers.BatchNormalization(epsilon=1e-5, name=f'bn_{i}')(h)
        h = layers.ReLU(name=f're_lu_{14 + i}')(h)
    h = layers.GlobalAveragePooling1D(name='global_average_pooling1d_7')(h)
    h = layers.BatchNormalization(epsilon=1e-5, name='latent_bn')(h)
    encoder_model = keras.Model(segment, h, name='encoder')

    inputs = {name: keras.Input(shape=shape[1:], name=name)
              for name, shape in input_shapes(steps, window, channels).items()}
    latent = layers.TimeDistributed(encoder_model, name='encode_segments')(inputs['x'])
    dt = layers.Rescaling(1.0 / time_std, -time_mean / time_std, name='normalize_dt')(inputs['step_time'])
    rnn_in = layers.Concatenate(name='concatenate_7')([latent, layers.Reshape((steps, 1), name='reshape_14')(dt),
                                                       layers.Reshape((steps, 1), name='reshape_15')(inputs['side'])])
    hidden = UnrolledCfc(hidden_size, name='cfc')([rnn_in, inputs['step_time']])
    model = keras.Model(inputs, layers.Dense(2, name='logits')(hidden), name='functional_15')
    model.trainable = False
    return model


def transfer_weights(torch_model, keras_model):
    """Copy every weight and BatchNorm statistic of the PyTorch CnnRnn into its Keras twin."""
    def numpy(t):
        return t.detach().cpu().numpy()

    def bn_weights(bn):
        return [numpy(bn.weight), numpy(bn.bias), numpy(bn.running_mean), numpy(bn.running_var)]

    def assign(layer, values):
        expected = [tuple(w.shape) for w in layer.weights]
        if expected != [v.shape for v in values]:
            raise ValueError(f'{layer.name}: Keras shapes {expected} != PyTorch {[v.shape for v in values]}')
        layer.set_weights(values)

    convs = [m for m in torch_model.cnn.conv if isinstance(m, torch.nn.Conv1d)]
    bns = [m for m in torch_model.cnn.conv if isinstance(m, torch.nn.BatchNorm1d)]
    encoder = keras_model.get_layer('encode_segments').layer
    for i, (conv, bn) in enumerate(zip(convs, bns, strict=True)):
        assign(encoder.get_layer(f'conv_{i}'), [numpy(conv.weight).transpose(2, 1, 0), numpy(conv.bias)])
        assign(encoder.get_layer(f'bn_{i}'), bn_weights(bn))
    assign(encoder.get_layer('latent_bn'), bn_weights(torch_model.latent_bn))

    cells = torch_model.rnn.cells
    cell = cells[0]
    if len(cells) != 1 or cell.mode != 'default' or cell.backbone_layers != 0 or cell.sparsity_mask is not None:
        raise ValueError('expected one CfC cell in default mode, without backbone or sparsity mask')
    for name, (kernel, bias) in keras_model.get_layer('cfc').heads.items():
        linear = getattr(cell, name)
        kernel.assign(numpy(linear.weight).T)
        bias.assign(numpy(linear.bias))
    assign(keras_model.get_layer('logits'), [numpy(torch_model.rnn.fc.weight).T, numpy(torch_model.rnn.fc.bias)])


def to_keras(torch_model, encoder, hidden_size, steps, window, channels):
    """The trained PyTorch model as a Keras model with the same weights."""
    model = build_keras_model(encoder, hidden_size, steps, window, channels,
                              float(torch_model.dt_mean), float(torch_model.dt_std))
    transfer_weights(torch_model, model)
    return model


def to_tflite(keras_model):
    """Static float32 TFLite FlatBuffer with named inputs x, step_time, side and builtin operators only."""
    shapes = {name: tuple(t.shape) for name, t in keras_model.input.items()}

    @tf.function(input_signature=[tf.TensorSpec((1, *shapes[n][1:]), tf.float32, name=n)
                                  for n in ('x', 'step_time', 'side')])
    def serve(x, step_time, side):
        return keras_model({'x': x, 'step_time': step_time, 'side': side}, training=False)

    frozen = convert_variables_to_constants_v2(serve.get_concrete_function())
    # TensorFlow warns that converting a frozen concrete function without trackable_obj is deprecated. This is the
    # path the deployed models were converted with (passing trackable_obj gives a different file), so keep it quiet.
    absl_logger = logging.getLogger('absl')
    level = absl_logger.level
    absl_logger.setLevel(logging.ERROR)
    try:
        converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    finally:
        absl_logger.setLevel(level)
    converter.optimizations = []                                         # no quantization
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops = False
    return converter.convert()
