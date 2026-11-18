"""EfficientNet-B0 extension; frozen original patient-disjoint training policy."""
from tensorflow import keras
from modern_models import compile_model

MODEL_NAMES = ('efficientnet_b0',)
OPTIONAL_ANCHORS = ()
CONFIGS = {'efficientnet_b0': {
    'architecture': 'Keras EfficientNetB0, global average pooling, 3-class softmax',
    'weights': None, 'input_shape': [224, 224, 1],
    'preprocessing': 'External input [0,1] multiplied by 255; internal EfficientNet rescaling divides by 255. Unadapted normalization is identity.',
    'scope': 'Additional exploratory baseline requested after the original modern-model comparison.'}}

def build(name):
    if name != MODEL_NAMES[0]:
        raise ValueError(name)
    inputs = keras.Input((224, 224, 1), name='MRI')
    raw = keras.layers.Rescaling(255., name='restore_application_input_range')(inputs)
    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights=None, input_shape=(224, 224, 1), pooling='avg')
    output = keras.layers.Dense(3, activation='softmax', name='classification')(backbone(raw))
    return keras.Model(inputs, output, name=name)
