"""ResNet50 adaptation of the original residual tumor-guided CNN–ViT."""
import hashlib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
from original_models import AddPositionEmbedding, transformer_encoder, tumor_loss

VARIANTS=('concat','auxiliary','guided')

def build_model(variant,seed=42):
    if variant not in VARIANTS:raise ValueError(variant)
    keras.utils.set_random_seed(seed)
    image=keras.Input((224,224,1),name='MRI')
    dense=keras.applications.ResNet50(include_top=False,weights=None,input_shape=(224,224,1),pooling=None)
    # Native ResNet output stride 32. Keep every residual stage.
    skip_names=('conv1_relu','conv2_block3_out','conv3_block4_out','conv4_block6_out')
    encoder=keras.Model(dense.input,[*[dense.get_layer(n).output for n in skip_names],dense.output],name='ResNet50_Encoder')
    *skips,bottleneck=encoder(image)
    assert [tuple(v.shape[1:3]) for v in skips]==[(112,112),(56,56),(28,28),(14,14)]
    assert tuple(bottleneck.shape[1:])==(7,7,2048)
    cnn=L.Conv2D(256,1,padding='same',use_bias=False,name='CNN_Feature_Projection')(bottleneck)
    cnn=L.BatchNormalization(name='CNN_Projection_BN')(cnn)
    cnn=L.Activation(tf.nn.gelu,name='CNN_Projection_GELU')(cnn)
    keras.utils.set_random_seed(seed+10000)
    tokens=L.Conv2D(256,16,strides=16,padding='valid',name='Patch_Embedding')(image)
    tokens=L.Reshape((196,256),name='ViT_Tokens')(tokens)
    tokens=AddPositionEmbedding(name='Positional_Embedding')(tokens)
    for k in range(1,5):tokens=transformer_encoder(tokens,f'Transformer_Block_{k}')
    tokens=L.LayerNormalization(epsilon=1e-6,name='ViT_Final_Normalization')(tokens)
    attention=None
    if variant!='concat':
        keras.utils.set_random_seed(seed+20000)
        x=cnn
        # Five upsampling stages, because ResNet ends at 7x7 rather than 14x14.
        for stage,(channels,skip) in enumerate(zip((256,128,64,32,16),(*reversed(skips),None)),1):
            x=L.UpSampling2D(2,interpolation='bilinear',name=f'Decoder_Upsample_{stage}')(x)
            if skip is not None:x=L.Concatenate(name=f'Decoder_Skip_{stage}')([x,skip])
            for k in (1,2):
                x=L.Conv2D(channels,3,padding='same',use_bias=False,kernel_initializer='he_uniform',name=f'Decoder_Block{stage}_conv{k}')(x)
                x=L.BatchNormalization(name=f'Decoder_Block{stage}_bn{k}')(x)
                x=L.Activation('relu',name=f'Decoder_Block{stage}_relu{k}')(x)
        attention=L.Conv2D(1,1,activation='sigmoid',name='tumor_attention')(x)
    if variant=='guided':
        low=L.Resizing(7,7,name='Tumor_Attention_7x7')(attention)
        weighted=L.Multiply(name='Tumor_Feature_Weighting')([cnn,low])
        cnn=L.Add(name='Tumor_Guided_CNN_Features')([cnn,weighted])
    cv=L.GlobalAveragePooling2D(name='CNN_Global_Pooling')(cnn)
    tv=L.GlobalAveragePooling1D(name='ViT_Global_Pooling')(tokens)
    keras.utils.set_random_seed(seed+30000)
    fusion=L.Concatenate(name='CNN_ViT_Concatenation')([cv,tv])
    fusion=L.Dense(256,activation=tf.nn.gelu,name='Fusion_Dense')(fusion)
    fusion=L.BatchNormalization(name='Fusion_BN')(fusion)
    fusion=L.Dropout(.30,name='Fusion_Dropout')(fusion)
    out={'classification':L.Dense(3,activation='softmax',name='classification')(fusion)}
    if attention is not None:out['tumor_attention']=attention
    return keras.Model(image,out,name='ResCViT_'+variant)

def shared_initialization_hash(model):
    h=hashlib.sha256()
    for layer in sorted(model.layers,key=lambda v:v.name):
        if layer.name.startswith('Decoder_') or layer.name=='tumor_attention':continue
        for i,value in enumerate(layer.get_weights()):
            h.update(f'{layer.name}:{i}:{value.shape}'.encode());h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()

def compile_model(model,variant):
    losses={'classification':keras.losses.CategoricalCrossentropy()};weights={'classification':1.}
    if variant!='concat':losses['tumor_attention']=tumor_loss;weights['tumor_attention']=.30
    model.compile(optimizer=keras.optimizers.Adam(1e-4),loss=losses,loss_weights=weights,
                  metrics={'classification':[keras.metrics.CategoricalAccuracy(name='accuracy')]},jit_compile=False)
