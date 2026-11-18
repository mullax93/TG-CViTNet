"""Original standalone ViT baseline, transcribed from Cell47."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from original_models import AddPositionEmbedding,transformer_encoder
IMG_SIZE=224
EMBED_DIM=256
PATCH_SIZE=16
NUM_TRANSFORMER_BLOCKS=4
NUM_CLASSES=3

# ============================================================
# CELL 47
# ViT-ONLY BASELINE
# ============================================================

def build_vit_baseline():

    inputs = keras.Input(
        shape=(
            IMG_SIZE,
            IMG_SIZE,
            1
        ),
        name="MRI"
    )


    # ========================================================
    # PATCH EMBEDDING
    # 224x224 -> 14x14x256
    # ========================================================

    x = layers.Conv2D(
        filters=EMBED_DIM,
        kernel_size=PATCH_SIZE,
        strides=PATCH_SIZE,
        padding="valid",
        name="ViT_Patch_Embedding"
    )(inputs)


    # 14 x 14 x 256
    # ->
    # 196 x 256

    x = layers.Reshape(
        (
            (IMG_SIZE // PATCH_SIZE) ** 2,
            EMBED_DIM
        ),
        name="ViT_Tokens"
    )(x)


    # ========================================================
    # POSITIONAL EMBEDDING
    # ========================================================

    x = AddPositionEmbedding(
        name="ViT_Positional_Embedding"
    )(x)


    # ========================================================
    # TRANSFORMER BLOCKS
    # ========================================================

    for i in range(
        NUM_TRANSFORMER_BLOCKS
    ):

        x = transformer_encoder(
            x,
            name=f"ViT_Baseline_Block_{i+1}"
        )


    x = layers.LayerNormalization(
        epsilon=1e-6,
        name="ViT_Final_Normalization"
    )(x)


    # ========================================================
    # GLOBAL POOLING
    # ========================================================

    x = layers.GlobalAveragePooling1D(
        name="ViT_Global_Pooling"
    )(x)


    # ========================================================
    # CLASSIFICATION HEAD
    # ========================================================

    x = layers.Dense(
        256,
        activation=tf.nn.gelu,
        name="ViT_Classification_Dense"
    )(x)


    x = layers.BatchNormalization(
        name="ViT_Classification_BN"
    )(x)


    x = layers.Dropout(
        0.30,
        name="ViT_Classification_Dropout"
    )(x)


    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classification"
    )(x)


    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="ViT_Baseline"
    )


    return model