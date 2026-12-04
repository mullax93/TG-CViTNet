"""Named model factories shared by the documented notebooks."""
from tensorflow import keras
import modern_models as modern
from efficientnet_models import build as efficientnet_build,CONFIGS as EFFICIENT_CONFIG
MODEL_NAMES=(*modern.MODEL_NAMES,'efficientnet_b0','direct_fusion','vit_original','cross_attention','guided_cross_attention')
OPTIONAL_ANCHORS=modern.OPTIONAL_ANCHORS
CONFIGS={**modern.CONFIGS,**EFFICIENT_CONFIG,
 'direct_fusion':{'architecture':'Original VGG-style CNN + original ViT; direct pooled concatenation'},
 'vit_original':{'architecture':'Original standalone Cell47 ViT, not the contemporary ViT-B/16'},
 'cross_attention':{'architecture':'Original bidirectional CNN-ViT cross-attention screening model'},
 'guided_cross_attention':{'architecture':'Original mask-supervised TGCA-ViTNet v2 cross-attention screening model'}}
def build(name):
    if name in ['cross_attention','guided_cross_attention']:
        from historical_ablation_models import build_cnn_vit_cross_attention,build_tgca_vitnet
        return build_tgca_vitnet() if name=='guided_cross_attention' else build_cnn_vit_cross_attention()
    if name=='efficientnet_b0':return efficientnet_build(name)
    if name=='vit_original':
        from vit_baseline import build_vit_baseline
        return build_vit_baseline()
    if name=='direct_fusion':
        from original_models import build_model
        m=build_model('concat')
        return keras.Model(m.input,m.output['classification'],name='Original_Direct_Fusion')
    return modern.build(name)
def compile_model(model,name):
    if name=='guided_cross_attention':
        from original_models import tumor_loss
        model.compile(optimizer=keras.optimizers.Adam(1e-4),
            loss={'classification':keras.losses.CategoricalCrossentropy(),'tumor_attention':tumor_loss},
            loss_weights={'classification':1.,'tumor_attention':.3},
            metrics={'classification':[keras.metrics.CategoricalAccuracy(name='accuracy'),
                     keras.metrics.AUC(name='auc',multi_label=True,num_labels=3)]},jit_compile=False)
    else:modern.compile_model(model,name)
