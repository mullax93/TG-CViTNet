"""Audit frozen graph coverage against shape-derived convolution/dense operations."""
from pathlib import Path
import argparse,json,math,collections
import tensorflow as tf
import numpy as np
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
from efficientnet_models import build as efficientnet
from modern_models import build as modern

def core_operations(model):
    rows=[]
    for layer in model._flatten_layers(include_self=False,recursive=True):
        if not isinstance(layer,(tf.keras.layers.Conv2D,tf.keras.layers.DepthwiseConv2D,tf.keras.layers.Dense)):
            continue
        shape=list(layer.output.shape)
        count=math.prod(int(d) for d in shape[1:])
        if isinstance(layer,tf.keras.layers.DepthwiseConv2D):
            macs=count*math.prod(layer.kernel_size)
        elif isinstance(layer,tf.keras.layers.Conv2D):
            macs=count*math.prod(layer.kernel_size)*int(layer.input.shape[-1])//layer.groups
        else:
            macs=count*int(layer.input.shape[-1])
        rows.append({'layer':layer.name,'output_shape':shape,'core_macs':macs})
    return rows

def audit(name):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model=efficientnet(name) if name=='efficientnet_b0' else modern(name)
    rows=core_operations(model)
    @tf.function(input_signature=[tf.TensorSpec([1,224,224,1],tf.float32)],jit_compile=False)
    def forward(image):
        return model(image,training=False)
    report={'model':name,'parameters':model.count_params(),'convolution_dense_core_macs':sum(r['core_macs'] for r in rows),
            'core_layers':rows,'scope':'Static inference graph; multiplication plus addition = two operations. Core MACs exclude nonlinearities, normalization and elementwise operations.',
            'tensorflow':tf.__version__,'keras':tf.keras.__version__,'variants':{}}
    for aggressive in (False,True):
        frozen=convert_variables_to_constants_v2(forward.get_concrete_function(),lower_control_flow=False,aggressive_inlining=aggressive)
        options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        options['output']='none'
        profile=tf.compat.v1.profiler.profile(frozen.graph,options=options)
        count=profile.total_float_ops
        report['variants'][str(aggressive)]={'registered_float_operations':count,'gflops':count/1e9,
            'covers_core_operation_floor':count>=2*report['convolution_dense_core_macs'],
            'node_types':dict(collections.Counter(n.op for n in frozen.graph.as_graph_def().node))}
    if name=='convnext_tiny':
        # Preserve computation and weights while exposing grouped convolutions
        # and rank-4 Dense products to TensorFlow's static profiler.
        def replacement(layer):
            if isinstance(layer,tf.keras.layers.Conv2D) and layer.groups>1:
                assert layer.groups==layer.filters and int(layer.input.shape[-1])==layer.groups
                return tf.keras.layers.DepthwiseConv2D(layer.kernel_size,strides=layer.strides,
                    padding=layer.padding,dilation_rate=layer.dilation_rate,
                    use_bias=layer.use_bias,activation=layer.activation,name=layer.name)
            if isinstance(layer,tf.keras.layers.Dense) and len(layer.input.shape)==4:
                return tf.keras.layers.Conv2D(layer.units,1,use_bias=layer.use_bias,
                    activation=layer.activation,name=layer.name)
            return layer.__class__.from_config(layer.get_config())
        equivalent=tf.keras.models.clone_model(model,clone_function=replacement,recursive=True)
        originals={l.name:l for l in model._flatten_layers(include_self=False,recursive=True)
                   if not isinstance(l,tf.keras.Model)}
        for layer in equivalent._flatten_layers(include_self=False,recursive=True):
            if isinstance(layer,tf.keras.Model) or not layer.weights:continue
            original=originals[layer.name]
            weights=original.get_weights()
            if isinstance(layer,tf.keras.layers.DepthwiseConv2D):
                weights[0]=np.transpose(weights[0],(0,1,3,2))
            elif isinstance(original,tf.keras.layers.Dense) and isinstance(layer,tf.keras.layers.Conv2D):
                weights[0]=weights[0][None,None,:,:]
            layer.set_weights(weights)
        x=tf.random.stateless_uniform([2,224,224,1],[42,1])
        y=model(x,training=False).numpy()
        yp=equivalent(x,training=False).numpy()
        np.testing.assert_allclose(y,yp,rtol=2e-4,atol=2e-5)
        assert model.count_params()==equivalent.count_params()
        @tf.function(input_signature=[tf.TensorSpec([1,224,224,1],tf.float32)],jit_compile=False)
        def exposed(image):return equivalent(image,training=False)
        frozen=convert_variables_to_constants_v2(exposed.get_concrete_function(),lower_control_flow=False)
        profile=tf.compat.v1.profiler.profile(frozen.graph,options=options)
        count=profile.total_float_ops
        assert count>=2*report['convolution_dense_core_macs']
        report['equivalent_exposed_graph']={'registered_float_operations':count,'gflops':count/1e9,
            'parameters_identical':True,'max_output_absolute_difference':float(np.max(np.abs(y-yp))),
            'covers_core_operation_floor':True,
            'transformations':'Depthwise grouped Conv2D to DepthwiseConv2D; pointwise rank-4 Dense to 1x1 Conv2D; original weights transferred exactly.',
            'timing_scope':'No timings from the transformed graph are used.'}
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['efficientnet_b0','convnext_tiny'])
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    result=audit(args.model)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('core_layers',)},indent=2))
