"""Historical cross-attention screening architectures from original code archive.

Author: Mustafa Mulla
Prepared: 4 December 2026
No reported metric values are embedded. Shared VGG/ViT/decoder definitions
are unchanged; functions below retain the original graph construction.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from original_models import build_vgg_encoder, transformer_encoder, AddPositionEmbedding, tumor_decoder
IMG_SIZE=224
PATCH_SIZE=16
EMBED_DIM=256
NUM_HEADS=4
NUM_CLASSES=3
NUM_TRANSFORMER_BLOCKS=4
DROPOUT=.10

def build_tumor_attention_decoder(bottleneck,skip2,skip3,skip4):
    return tumor_decoder(bottleneck,[skip2,skip3,skip4])


def bidirectional_cross_attention(cnn_tokens, vit_tokens):
    cnn_norm = layers.LayerNormalization(epsilon=1e-06)(cnn_tokens)
    vit_norm = layers.LayerNormalization(epsilon=1e-06)(vit_tokens)
    cnn_from_vit = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=EMBED_DIM // NUM_HEADS, dropout=DROPOUT, name='CNN_to_ViT_Attention')(query=cnn_norm, key=vit_norm, value=vit_norm)
    cnn_cross = layers.Add(name='CNN_Cross_Residual')([cnn_tokens, cnn_from_vit])
    vit_from_cnn = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=EMBED_DIM // NUM_HEADS, dropout=DROPOUT, name='ViT_to_CNN_Attention')(query=vit_norm, key=cnn_norm, value=cnn_norm)
    vit_cross = layers.Add(name='ViT_Cross_Residual')([vit_tokens, vit_from_cnn])
    return (cnn_cross, vit_cross)

def build_cnn_vit_cross_attention():
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name='MRI')
    cnn_encoder = build_vgg_encoder()
    _, _, _, cnn_bottleneck = cnn_encoder(inputs)
    cnn_features = layers.Conv2D(EMBED_DIM, kernel_size=1, padding='same', use_bias=False, name='CNN_Feature_Projection')(cnn_bottleneck)
    cnn_features = layers.BatchNormalization(name='CNN_Projection_BN')(cnn_features)
    cnn_features = layers.Activation(tf.nn.gelu, name='CNN_Projection_GELU')(cnn_features)
    cnn_tokens = layers.Reshape(((IMG_SIZE // PATCH_SIZE) ** 2, EMBED_DIM), name='CNN_Tokens')(cnn_features)
    cnn_tokens = layers.LayerNormalization(epsilon=1e-06, name='CNN_Token_Normalization')(cnn_tokens)
    vit_features = layers.Conv2D(EMBED_DIM, kernel_size=PATCH_SIZE, strides=PATCH_SIZE, padding='valid', name='Patch_Embedding')(inputs)
    vit_tokens = layers.Reshape(((IMG_SIZE // PATCH_SIZE) ** 2, EMBED_DIM), name='ViT_Tokens')(vit_features)
    vit_tokens = AddPositionEmbedding(name='Positional_Embedding')(vit_tokens)
    for i in range(NUM_TRANSFORMER_BLOCKS):
        vit_tokens = transformer_encoder(vit_tokens, name=f'CrossAtt_Transformer_Block_{i + 1}')
    cnn_cross, vit_cross = bidirectional_cross_attention(cnn_tokens, vit_tokens)
    cnn_vector = layers.GlobalAveragePooling1D(name='CNN_Global_Pooling')(cnn_cross)
    vit_vector = layers.GlobalAveragePooling1D(name='ViT_Global_Pooling')(vit_cross)
    fusion = layers.Concatenate(name='CrossAttention_Feature_Fusion')([cnn_vector, vit_vector])
    fusion = layers.Dense(256, activation=tf.nn.gelu, name='Fusion_Dense')(fusion)
    fusion = layers.BatchNormalization(name='Fusion_BN')(fusion)
    fusion = layers.Dropout(0.3, name='Fusion_Dropout')(fusion)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='classification')(fusion)
    model = keras.Model(inputs=inputs, outputs=outputs, name='CNN_ViT_CrossAttention')
    return model

def build_tgca_vitnet():
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name='MRI')
    cnn_encoder = build_vgg_encoder()
    skip2, skip3, skip4, cnn_bottleneck = cnn_encoder(inputs)
    cnn_features = layers.Conv2D(EMBED_DIM, kernel_size=1, padding='same', use_bias=False, name='CNN_Feature_Projection')(cnn_bottleneck)
    cnn_features = layers.BatchNormalization(name='CNN_Projection_BN')(cnn_features)
    cnn_features = layers.Activation(tf.nn.gelu, name='CNN_Projection_GELU')(cnn_features)
    tumor_attention = build_tumor_attention_decoder(bottleneck=cnn_features, skip2=skip2, skip3=skip3, skip4=skip4)
    attention_low = layers.Resizing(height=14, width=14, interpolation='bilinear', name='Tumor_Attention_14x14')(tumor_attention)
    weighted_features = layers.Multiply(name='Tumor_Feature_Weighting')([cnn_features, attention_low])
    guided_features = layers.Add(name='Tumor_Guided_CNN_Features')([cnn_features, weighted_features])
    cnn_tokens = layers.Reshape((196, EMBED_DIM), name='CNN_Tokens')(guided_features)
    cnn_tokens = layers.LayerNormalization(epsilon=1e-06, name='CNN_Token_Normalization')(cnn_tokens)
    vit_features = layers.Conv2D(EMBED_DIM, kernel_size=PATCH_SIZE, strides=PATCH_SIZE, padding='valid', name='Patch_Embedding')(inputs)
    vit_tokens = layers.Reshape((196, EMBED_DIM), name='ViT_Tokens')(vit_features)
    vit_tokens = AddPositionEmbedding(name='Positional_Embedding')(vit_tokens)
    for i in range(NUM_TRANSFORMER_BLOCKS):
        vit_tokens = transformer_encoder(vit_tokens, name=f'Transformer_Block_{i + 1}')
    cnn_cross, vit_cross = bidirectional_cross_attention(cnn_tokens, vit_tokens)
    cnn_vector = layers.GlobalAveragePooling1D(name='CNN_Global_Pooling')(cnn_cross)
    vit_vector = layers.GlobalAveragePooling1D(name='ViT_Global_Pooling')(vit_cross)
    fusion = layers.Concatenate(name='CNN_ViT_Feature_Fusion')([cnn_vector, vit_vector])
    fusion = layers.Dense(256, activation=tf.nn.gelu, name='Fusion_Dense')(fusion)
    fusion = layers.BatchNormalization(name='Fusion_BN')(fusion)
    fusion = layers.Dropout(0.3, name='Fusion_Dropout')(fusion)
    classification = layers.Dense(NUM_CLASSES, activation='softmax', name='classification')(fusion)
    model = keras.Model(inputs=inputs, outputs={'classification': classification, 'tumor_attention': tumor_attention}, name='TGCA_ViTNet_v2')
    return model
