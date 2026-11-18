"""Original VGG16 baseline, recovered verbatim from archived Cell 40."""
from tensorflow import keras
from tensorflow.keras import layers
IMG_SIZE=224
NUM_CLASSES=3

def build_original_vgg16_baseline():

    inputs = keras.Input(
        shape=(
            IMG_SIZE,
            IMG_SIZE,
            1
        ),
        name="MRI"
    )


    # ========================================================
    # BLOCK 1
    # ========================================================

    x = layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="he_uniform",
        name="block1_conv1"
    )(inputs)

    x = layers.BatchNormalization()(
        x
    )


    x = layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="he_uniform",
        name="block1_conv2"
    )(x)

    x = layers.BatchNormalization()(
        x
    )


    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2)
    )(x)


    # ========================================================
    # BLOCK 2
    # ========================================================

    x = layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="he_uniform",
        name="block2_conv1"
    )(x)

    x = layers.BatchNormalization()(
        x
    )


    x = layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="he_uniform",
        name="block2_conv2"
    )(x)

    x = layers.BatchNormalization()(
        x
    )


    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2)
    )(x)


    # ========================================================
    # BLOCK 3
    # ========================================================

    for i in range(3):

        x = layers.Conv2D(
            256,
            (3, 3),
            padding="same",
            activation="relu",
            kernel_initializer="he_uniform",
            name=f"block3_conv{i+1}"
        )(x)

        x = layers.BatchNormalization()(
            x
        )


    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2)
    )(x)


    # ========================================================
    # BLOCK 4
    # ========================================================

    for i in range(3):

        x = layers.Conv2D(
            512,
            (3, 3),
            padding="same",
            activation="relu",
            kernel_initializer="he_uniform",
            name=f"block4_conv{i+1}"
        )(x)

        x = layers.BatchNormalization()(
            x
        )


    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2)
    )(x)


    # ========================================================
    # BLOCK 5
    # ========================================================

    for i in range(3):

        x = layers.Conv2D(
            512,
            (3, 3),
            padding="same",
            activation="relu",
            kernel_initializer="he_uniform",
            name=f"block5_conv{i+1}"
        )(x)

        x = layers.BatchNormalization()(
            x
        )


    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2)
    )(x)


    # ========================================================
    # ORIGINAL VGG CLASSIFICATION HEAD
    # ========================================================

    x = layers.Flatten(
        name="flatten"
    )(x)


    x = layers.Dense(
        4096,
        activation="relu",
        kernel_initializer="he_uniform",
        name="fc1"
    )(x)


    x = layers.Dense(
        4096,
        activation="relu",
        kernel_initializer="he_uniform",
        name="fc2"
    )(x)


    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classification"
    )(x)


    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="Original_VGG16_Baseline"
    )


    return model
