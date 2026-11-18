"""Keras models assembled from the VGG16_Vit notebook and manuscript."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 224
EMBED_DIM = 256
NUM_CLASSES = 3


def build_vgg_encoder():
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 1), name="VGG_Input")
    x = inputs
    skips = []
    for block, (channels, depth) in enumerate(
        [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)], start=1
    ):
        for index in range(1, depth + 1):
            x = layers.Conv2D(
                channels, 3, padding="same", activation="relu",
                kernel_initializer="he_uniform", name=f"block{block}_conv{index}",
            )(x)
            x = layers.BatchNormalization(name=f"block{block}_bn{index}")(x)
        if 2 <= block <= 4:
            skips.append(x)
        if block < 5:
            x = layers.MaxPooling2D(2, name=f"block{block}_pool")(x)
    return keras.Model(inputs, [*skips, x], name="VGG16_MultiScale_Encoder")


class AddPositionEmbedding(layers.Layer):
    def build(self, input_shape):
        self.position_embedding = self.add_weight(
            name="position_embedding", shape=(1, input_shape[1], input_shape[2]),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
        )

    def call(self, inputs):
        return inputs + self.position_embedding


def transformer_encoder(x, name):
    normalized = layers.LayerNormalization(epsilon=1e-6, name=name + "_LN1")(x)
    attention = layers.MultiHeadAttention(
        num_heads=4, key_dim=64, dropout=0.10, name=name + "_MHA",
    )(normalized, normalized)
    x = layers.Add()([x, layers.Dropout(0.10)(attention)])
    normalized = layers.LayerNormalization(epsilon=1e-6, name=name + "_LN2")(x)
    mlp = layers.Dense(1024, activation=tf.nn.gelu)(normalized)
    mlp = layers.Dropout(0.10)(mlp)
    mlp = layers.Dense(EMBED_DIM)(mlp)
    return layers.Add()([x, layers.Dropout(0.10)(mlp)])


def tumor_decoder(x, skips):
    for stage, (channels, skip) in enumerate(
        zip((256, 128, 64, 32), (*reversed(skips), None)), start=1
    ):
        x = layers.UpSampling2D(
            (2, 2), interpolation="bilinear", name=f"Decoder_Upsample_{stage}",
        )(x)
        if skip is not None:
            x = layers.Concatenate(name=f"Decoder_Skip_Block{5-stage}")([x, skip])
        for index in (1, 2):
            prefix = f"Decoder_Block{stage}"
            x = layers.Conv2D(
                channels, 3, padding="same", use_bias=False,
                kernel_initializer="he_uniform", name=f"{prefix}_conv{index}",
            )(x)
            x = layers.BatchNormalization(name=f"{prefix}_bn{index}")(x)
            x = layers.Activation("relu", name=f"{prefix}_relu{index}")(x)
    return layers.Conv2D(1, 1, activation="sigmoid", name="tumor_attention")(x)


def build_model(variant):
    """Build the direct fusion, guided fusion or decoder-only ablation."""
    if variant not in ("concat", "guided", "auxiliary"):
        raise ValueError(f"Unknown variant: {variant}")
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 1), name="MRI")
    *skips, bottleneck = build_vgg_encoder()(inputs)
    cnn = layers.Conv2D(
        EMBED_DIM, 1, padding="same", use_bias=False, name="CNN_Feature_Projection",
    )(bottleneck)
    cnn = layers.BatchNormalization(name="CNN_Projection_BN")(cnn)
    cnn = layers.Activation(tf.nn.gelu, name="CNN_Projection_GELU")(cnn)

    tumor_attention = None
    if variant != "concat":
        tumor_attention = tumor_decoder(cnn, skips)
    if variant == "guided":
        attention_low = layers.Resizing(14, 14, name="Tumor_Attention_14x14")(tumor_attention)
        weighted = layers.Multiply(name="Tumor_Feature_Weighting")([cnn, attention_low])
        cnn = layers.Add(name="Tumor_Guided_CNN_Features")([cnn, weighted])

    tokens = layers.Conv2D(
        EMBED_DIM, 16, strides=16, padding="valid", name="Patch_Embedding",
    )(inputs)
    tokens = layers.Reshape((196, EMBED_DIM), name="ViT_Tokens")(tokens)
    tokens = AddPositionEmbedding(name="Positional_Embedding")(tokens)
    transformer_prefix = "TumorGuided_" if variant != "concat" else ""
    for index in range(1, 5):
        tokens = transformer_encoder(tokens, f"{transformer_prefix}Transformer_Block_{index}")
    tokens = layers.LayerNormalization(epsilon=1e-6, name="ViT_Final_Normalization")(tokens)

    cnn_vector = layers.GlobalAveragePooling2D(name="CNN_Global_Pooling")(cnn)
    vit_vector = layers.GlobalAveragePooling1D(name="ViT_Global_Pooling")(tokens)
    fusion_name = "TumorGuided_CNN_ViT_Concatenation" if variant != "concat" else "CNN_ViT_Concatenation"
    fusion = layers.Concatenate(name=fusion_name)([cnn_vector, vit_vector])
    fusion = layers.Dense(256, activation=tf.nn.gelu, name="Fusion_Dense")(fusion)
    fusion = layers.BatchNormalization(name="Fusion_BN")(fusion)
    fusion = layers.Dropout(0.30, name="Fusion_Dropout")(fusion)
    classification = layers.Dense(NUM_CLASSES, activation="softmax", name="classification")(fusion)
    outputs = {"classification": classification}
    if tumor_attention is not None:
        outputs["tumor_attention"] = tumor_attention
    return keras.Model(inputs, outputs, name=f"CViT_{variant}")


def tumor_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    bce = tf.reduce_mean(keras.losses.binary_crossentropy(y_true, y_pred))
    axes = (1, 2, 3)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    total = tf.reduce_sum(y_true + y_pred, axis=axes)
    dice = tf.reduce_mean((2.0 * intersection + 1e-6) / (total + 1e-6))
    return 0.5 * bce + 0.5 * (1.0 - dice)


def compile_model(model, tumor_weight=0.30):
    losses = {"classification": keras.losses.CategoricalCrossentropy()}
    weights = {"classification": 1.0}
    if "tumor_attention" in model.output_names:
        losses["tumor_attention"] = tumor_loss
        weights["tumor_attention"] = tumor_weight
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss=losses,
        loss_weights=weights, metrics={"classification": [keras.metrics.CategoricalAccuracy()]},
    )
