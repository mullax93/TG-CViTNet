"""Named model factories shared by the documented notebooks."""
from tensorflow import keras
import modern_models as modern
from efficientnet_models import build as efficientnet_build,CONFIGS as EFFICIENT_CONFIG
MODEL_NAMES=(*modern.MODEL_NAMES,'efficientnet_b0','direct_fusion','vit_original')
OPTIONAL_ANCHORS=modern.OPTIONAL_ANCHORS
CONFIGS={**modern.CONFIGS,**EFFICIENT_CONFIG,
 'direct_fusion':{'architecture':'Original VGG-style CNN + original ViT; direct pooled concatenation'},
 'vit_original':{'architecture':'Original standalone Cell47 ViT, not the contemporary ViT-B/16'}}
def build(name):
    if name=='efficientnet_b0':return efficientnet_build(name)
    if name=='vit_original':
        from vit_baseline import build_vit_baseline
        return build_vit_baseline()
    if name=='direct_fusion':
        from original_models import build_model
        m=build_model('concat')
        return keras.Model(m.input,m.output['classification'],name='Original_Direct_Fusion')
    return modern.build(name)
compile_model=modern.compile_model
