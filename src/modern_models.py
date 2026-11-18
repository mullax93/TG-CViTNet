"""Single-channel, randomly initialized comparison models for the original protocol."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

MODEL_NAMES = ('resnet50','convnext_tiny','vit_b16','swin_tiny','mobilevit_xxs')
OPTIONAL_ANCHORS = ('vgg16_original','tgcvit_original')
CONFIGS = {
    'resnet50': {'family':'CNN','implementation':'Keras Applications ResNet50','weights':None},
    'convnext_tiny': {'family':'CNN','implementation':'Keras Applications ConvNeXtTiny','weights':None,'include_preprocessing':False},
    'vit_b16': {'family':'ViT','patch':16,'width':768,'depth':12,'heads':12,'mlp':3072,'dropout':0.1,'class_token':True},
    'swin_tiny': {'family':'hierarchical ViT','patch':4,'width':96,'depths':[2,2,6,2],'heads':[3,6,12,24],'window':7,'drop_path':0.1,
                  'implementation':'KerasHub 0.33.0 Swin layers, locally vendored with thin Keras Model adapter'},
    'mobilevit_xxs': {'family':'CNN-ViT hybrid','implementation':'MobileViT v1 XXS architecture with true 2x2 unfolding',
                      'channels':[16,16,24,48,64,80,320],'transformer_dims':[64,80,96], 'depths':[2,4,3],
                      'expansion':2,'heads':4,'mlp_ratio':2,'patch':2,
                      'adaptations':'224x224 single channel, 3-class head; interpolate non-divisible feature grid before/after attention'},
    'vgg16_original': {'family':'reference CNN','implementation':'original archived Cell 40, including BN and 4096/4096 head'},
    'tgcvit_original': {'family':'reference guided CNN-ViT','implementation':'original matched checkpoint graph','tumor_weight':0.3},
}


@keras.utils.register_keras_serializable(package='TGRevision')
class ClassAndPosition(layers.Layer):
    def build(self, shape):
        self.cls=self.add_weight(name='cls',shape=(1,1,shape[-1]),initializer=keras.initializers.RandomNormal(stddev=.02))
        self.position=self.add_weight(name='position',shape=(1,shape[1]+1,shape[-1]),initializer=keras.initializers.RandomNormal(stddev=.02))
    def call(self,x):
        cls=tf.broadcast_to(self.cls,[tf.shape(x)[0],1,tf.shape(x)[-1]])
        return tf.concat([cls,x],axis=1)+self.position


@keras.utils.register_keras_serializable(package='TGRevision')
class FirstToken(layers.Layer):
    def call(self,x): return x[:,0]


def transformer(x, width, heads, mlp, dropout, prefix):
    y=layers.LayerNormalization(epsilon=1e-6,name=prefix+'_ln1')(x)
    y=layers.MultiHeadAttention(num_heads=heads,key_dim=width//heads,dropout=dropout,name=prefix+'_attention')(y,y)
    x=layers.Add()([x,layers.Dropout(dropout)(y)])
    y=layers.LayerNormalization(epsilon=1e-6,name=prefix+'_ln2')(x)
    y=layers.Dense(mlp,activation=tf.nn.gelu)(y)
    y=layers.Dropout(dropout)(y)
    y=layers.Dense(width)(y)
    return layers.Add()([x,layers.Dropout(dropout)(y)])


def vit_b16(inputs):
    x=layers.Conv2D(768,16,strides=16,name='patch_embedding')(inputs)
    x=layers.Reshape((196,768))(x)
    x=ClassAndPosition()(x)
    x=layers.Dropout(.1)(x)
    for i in range(12):x=transformer(x,768,12,3072,.1,f'vit_block{i}')
    x=layers.LayerNormalization(epsilon=1e-6)(x)
    return FirstToken()(x)


def conv_bn(x,c,k=3,s=1):
    x=layers.Conv2D(c,k,strides=s,padding='same',use_bias=False)(x)
    return layers.Activation(tf.nn.swish)(layers.BatchNormalization(epsilon=1e-5,momentum=.9)(x))


def inverted_residual(x,c,s):
    residual=x
    x=conv_bn(x,int(x.shape[-1])*2,k=1)
    x=layers.DepthwiseConv2D(3,strides=s,padding='same',use_bias=False)(x)
    x=layers.Activation(tf.nn.swish)(layers.BatchNormalization(epsilon=1e-5,momentum=.9)(x))
    x=layers.Conv2D(c,1,use_bias=False)(x)
    x=layers.BatchNormalization(epsilon=1e-5,momentum=.9)(x)
    return layers.Add()([residual,x]) if s==1 and residual.shape[-1]==c else x


@keras.utils.register_keras_serializable(package='TGRevision')
class Unfold2(layers.Layer):
    def call(self,x):
        b,h,w,c=tf.unstack(tf.shape(x))
        x=tf.reshape(x,[b,h//2,2,w//2,2,c])
        x=tf.transpose(x,[0,2,4,1,3,5])
        return tf.reshape(x,[b*4,(h//2)*(w//2),c])
    def compute_output_shape(self,s):return (None,(s[1]//2)*(s[2]//2),s[3])


@keras.utils.register_keras_serializable(package='TGRevision')
class Fold2(layers.Layer):
    def __init__(self,height,width,**kwargs):super().__init__(**kwargs);self.height=height;self.width=width
    def call(self,x):
        c=tf.shape(x)[-1]
        x=tf.reshape(x,[-1,2,2,self.height//2,self.width//2,c])
        x=tf.transpose(x,[0,3,1,4,2,5])
        return tf.reshape(x,[-1,self.height,self.width,c])
    def compute_output_shape(self,s):return (None,self.height,self.width,s[-1])
    def get_config(self):return {**super().get_config(),'height':self.height,'width':self.width}


def mobilevit_block(x,dim,depth,prefix):
    shortcut=x
    h,w,c=map(int,x.shape[1:])
    y=conv_bn(x,c)
    y=layers.Conv2D(dim,1,use_bias=False)(y)
    nh,nw=h+h%2,w+w%2
    if (nh,nw)!=(h,w):y=layers.Resizing(nh,nw,interpolation='bilinear')(y)
    y=Unfold2()(y)
    for i in range(depth):y=transformer(y,dim,4,dim*2,.1,f'{prefix}_{i}')
    y=layers.LayerNormalization(epsilon=1e-6)(y)
    y=Fold2(nh,nw)(y)
    if (nh,nw)!=(h,w):y=layers.Resizing(h,w,interpolation='bilinear')(y)
    y=conv_bn(y,c,k=1)
    return conv_bn(layers.Concatenate()([shortcut,y]),c)


def mobilevit_xxs(inputs):
    x=conv_bn(inputs,16,s=2)
    x=inverted_residual(x,16,1)
    x=inverted_residual(x,24,2)
    x=inverted_residual(x,24,1)
    x=inverted_residual(x,24,1)
    for c,d,n in [(48,64,2),(64,80,4),(80,96,3)]:
        x=inverted_residual(x,c,2)
        x=mobilevit_block(x,d,n,f'mobilevit_{c}')
    return layers.GlobalAveragePooling2D()(conv_bn(x,320,k=1))


def build(name):
    if name=='tgcvit_original':
        from original_models import build_model
        return build_model('guided')
    if name=='vgg16_original':
        from original_vgg import build_original_vgg16_baseline
        return build_original_vgg16_baseline()
    if name not in MODEL_NAMES:raise ValueError(name)
    inputs=keras.Input((224,224,1),name='MRI')
    apps={'resnet50':keras.applications.ResNet50,
          'convnext_tiny':keras.applications.ConvNeXtTiny}
    if name in apps:
        extra={'include_preprocessing':False} if name=='convnext_tiny' else {}
        base=apps[name](include_top=False,weights=None,input_shape=(224,224,1),pooling='avg',**extra)
        features=base(inputs)
        if name=='convnext_tiny':features=layers.LayerNormalization(epsilon=1e-6)(features)
    elif name=='vit_b16':features=vit_b16(inputs)
    elif name=='swin_tiny':
        from vendor.swin_backbone import SwinTransformerBackbone
        backbone=SwinTransformerBackbone(image_shape=(224,224,1),embed_dim=96,depths=(2,2,6,2),
                                        num_heads=(3,6,12,24),window_size=7,drop_path=.1)
        features=layers.GlobalAveragePooling1D()(backbone(inputs))
    else:features=mobilevit_xxs(inputs)
    output=layers.Dense(3,activation='softmax',name='classification')(features)
    return keras.Model(inputs,output,name=name)


def compile_model(model,name):
    metric=[keras.metrics.CategoricalAccuracy(name='accuracy'),keras.metrics.AUC(name='auc',multi_label=True,num_labels=3)]
    if name=='tgcvit_original':
        from original_models import tumor_loss
        model.compile(optimizer=keras.optimizers.Adam(1e-4),
                      loss={'classification':keras.losses.CategoricalCrossentropy(),'tumor_attention':tumor_loss},
                      loss_weights={'classification':1.,'tumor_attention':.3},metrics={'classification':metric},jit_compile=False)
    else:
        model.compile(optimizer=keras.optimizers.Adam(1e-4),loss=keras.losses.CategoricalCrossentropy(),metrics=metric,jit_compile=False)
