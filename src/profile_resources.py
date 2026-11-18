"""Measure model size, registered TensorFlow float ops, and synchronized inference latency."""
import argparse
import gc
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from model_registry import build,MODEL_NAMES,OPTIONAL_ANCHORS
from run_comparison import environment,save,read,sha256,csv_save

HERE=Path(__file__).resolve().parent

def profile(name,checkpoint=None,warmup=20,repetitions=100,include_flops=True):
    tf.keras.backend.clear_session();gc.collect()
    tf.keras.utils.set_random_seed(42)
    model=build(name)
    if checkpoint is not None:model.load_weights(checkpoint)
    result={'model':name,'environment':environment(),'parameters_total':model.count_params(),
            'parameters_trainable':int(sum(np.prod(w.shape) for w in model.trainable_weights)),
            'parameters_nontrainable':int(sum(np.prod(w.shape) for w in model.non_trainable_weights)),
            'input_shape':[224,224,1],'input_dtype':'float32','warmup':warmup,'repetitions':repetitions,
            'checkpoint_sha256':sha256(checkpoint) if checkpoint else None,
            'weight_scope':'fitted checkpoint' if checkpoint else 'randomly initialized architecture',
            'timing_scope':'TF function inference plus host synchronization; excludes disk I/O and data augmentation; includes MRI-to-classification computation',
            'source_sha256':{p.name:sha256(p) for p in (HERE/'modern_models.py',HERE/'original_models.py',HERE/'vendor/swin_layers.py',HERE/'vendor/swin_backbone.py')}}
    for batch in (1,8):
        x=tf.random.stateless_uniform([batch,224,224,1],seed=[42,batch])
        @tf.function(input_signature=[tf.TensorSpec([batch,224,224,1],tf.float32)],jit_compile=False)
        def forward(image):
            values=model(image,training=False)
            return values['classification'] if isinstance(values,dict) else values
        for _ in range(warmup):forward(x).numpy()
        times=[]
        for _ in range(repetitions):
            start=time.perf_counter();forward(x).numpy();times.append(time.perf_counter()-start)
        result[f'batch_{batch}']={'latency_ms_mean':float(1000*np.mean(times)),
                                 'latency_ms_median':float(1000*np.median(times)),
                                 'latency_ms_p95':float(1000*np.percentile(times,95)),
                                 'images_per_second':float(batch/np.mean(times))}
        del forward,x
    if include_flops:
        try:
            from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
            @tf.function(input_signature=[tf.TensorSpec([1,224,224,1],tf.float32)],jit_compile=False)
            def inference(image):
                output=model(image,training=False)
                return output['classification'] if isinstance(output,dict) else output
            frozen=convert_variables_to_constants_v2(inference.get_concrete_function(),lower_control_flow=False)
            options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation();options['output']='none'
            measured=tf.compat.v1.profiler.profile(frozen.graph,options=options)
            if measured is None or measured.total_float_ops<=0:raise RuntimeError('No registered float-operation count')
            result['registered_float_ops_batch1']=int(measured.total_float_ops)
            result['gflops_estimate_batch1']=float(measured.total_float_ops/1e9)
            result['flops_status']='estimated from frozen batch-1 inference graph'
        except Exception as error:
            result['registered_float_ops_batch1']=None;result['gflops_estimate_batch1']=None
            result['flops_status']=f'not measured: {type(error).__name__}: {error}'
        result['flops_scope']='TensorFlow registered float operations, not hardware counters; unregistered/fused operations can be omitted; do not treat missing counts as zero.'
    del model;tf.keras.backend.clear_session();gc.collect()
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--model',choices=(*MODEL_NAMES,*OPTIONAL_ANCHORS),required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--repetitions',type=int,default=100)
    parser.add_argument('--skip-flops',action='store_true')
    parser.add_argument('--allow-cpu',action='store_true')
    a=parser.parse_args()
    if a.warmup<1 or a.repetitions<1:parser.error('Positive repeat counts required')
    if not a.allow_cpu and not tf.config.list_physical_devices('GPU'):raise RuntimeError('Use the same GPU for all reported resource measurements')
    tf.keras.mixed_precision.set_global_policy('float32');tf.config.experimental.enable_op_determinism()
    result=profile(a.model,a.checkpoint,a.warmup,a.repetitions,not a.skip_flops)
    save(a.output,result);print(a.model,result['parameters_total'],result.get('gflops_estimate_batch1'),result['batch_1'])

if __name__=='__main__':main()
