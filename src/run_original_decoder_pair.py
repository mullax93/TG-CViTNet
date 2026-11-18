"""Paired original-guidance vs decoder-only control; frozen lambda and training policy."""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import tensorflow as tf
import run_comparison as base
from original_models import build_model
from run_lambda_original import compile_model,evaluate
from metrics import paired,scores
VARIANTS=('guided','auxiliary')
HERE=Path(__file__).resolve().parent

def weight_hash(model):
    h=hashlib.sha256()
    names=[w.path for w in model.weights]
    assert len(set(names))==len(names)
    for w in sorted(model.weights,key=lambda w:w.path):
        x=w.numpy();h.update(w.path.encode());h.update(str(x.shape).encode());h.update(x.tobytes())
    return h.hexdigest()

def summarize(output,identity):
    models={};runs_by_model={}
    for variant in VARIANTS:
        runs=[base.read(p) for p in sorted((output/variant).glob('fold*/result.json'))]
        if not runs:continue
        assert all(r['identity']==identity and r['variant']==variant for r in runs)
        complete=[r['fold'] for r in runs]==[1,2,3,4,5]
        entry={'complete':complete,'completed_folds':[r['fold'] for r in runs]}
        for level in ('slice','patient'):
            entry[level+'_fold_metrics']={k:{'mean':float(np.mean([r[level+'_metrics'][k] for r in runs])),
                'sample_sd':float(np.std([r[level+'_metrics'][k] for r in runs],ddof=1)) if len(runs)>1 else None}
                for k in base.MEASURES}
            if complete:
                ids,y,p=base.pool(runs,level)
                assert len(ids)==(233 if level=='patient' else 3064)
                entry['pooled_'+level]=scores(y,p)
        entry['localization_fold_metrics']={k:{'mean':float(np.mean([r['localization'][k] for r in runs])),
            'sample_sd':float(np.std([r['localization'][k] for r in runs],ddof=1)) if len(runs)>1 else None}
            for k in ('slice_mean_dice','slice_mean_iou')}
        models[variant]=entry;runs_by_model[variant]=runs
    complete=all(v in models and models[v]['complete'] for v in VARIANTS)
    result={'complete':complete,'models':models,'scope':'Exploratory paired control on the previously studied cohort. No independent generalization claim.'}
    if complete:
        for i in range(5):
            assert runs_by_model['guided'][i]['initial_weight_sha256']==runs_by_model['auxiliary'][i]['initial_weight_sha256']
        ids,y,p=base.pool(runs_by_model['guided'],'patient')
        ids2,y2,p2=base.pool(runs_by_model['auxiliary'],'patient')
        np.testing.assert_array_equal(ids,ids2);np.testing.assert_array_equal(y,y2)
        result['paired_guided_minus_auxiliary']=paired(y,p,p2)
    base.save(output/'original_decoder_pair_summary.json',result)
    return result

def train(variant,fold,data,target,identity,initial_hash,smoke):
    images,masks,y,patients=data
    train_idx=np.asarray(fold['train']);val=np.asarray(fold['validation']);test=np.asarray(fold['test'])
    if smoke:
        train_idx=np.concatenate([train_idx[y[train_idx]==c][:2] for c in range(3)])
        val=np.concatenate([val[y[val]==c][:2] for c in range(3)])
        test=val.copy()
    tf.keras.backend.clear_session();gc.collect()
    tf.keras.utils.set_random_seed(42);aug=base.augmentation()
    training=base.dataset(data,train_idx,aug,guided=True,training=True)
    validation=base.dataset(data,val,aug,guided=True,training=False)
    tf.keras.utils.set_random_seed(fold['seed'])
    model=build_model(variant)
    assert weight_hash(model)==initial_hash,'Shared initial parameters differ'
    compile_model(model,.30)
    target.mkdir(parents=True,exist_ok=True);checkpoint=target/'best.weights.h5'
    monitor='val_classification_accuracy'
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(checkpoint,monitor=monitor,mode='max',save_best_only=True,save_weights_only=True),
        tf.keras.callbacks.EarlyStopping(monitor=monitor,mode='max',patience=10,restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',mode='min',factor=.5,patience=5,min_lr=1e-7),
        base.LearningRateHistory(),tf.keras.callbacks.CSVLogger(target/'history.csv'),tf.keras.callbacks.TerminateOnNaN()]
    start=time.perf_counter()
    h=model.fit(training,validation_data=validation,epochs=1 if smoke else 50,callbacks=callbacks,verbose=2).history
    assert all(np.isfinite(v).all() for v in h.values())
    model.load_weights(checkpoint)
    result={'variant':variant,'fold':fold['fold'],'identity':identity,'initial_weight_sha256':initial_hash,
            'parameters':model.count_params(),'checkpoint_sha256':base.sha256(checkpoint),
            'environment':base.environment(),'epochs_trained':len(h['loss']),
            'best_epoch':int(np.argmax(h[monitor]))+1,'seconds':time.perf_counter()-start,
            'scope':'development-only smoke' if smoke else 'original-protocol paired outer test',
            'history':{k:list(map(float,v)) for k,v in h.items()},**evaluate(model,data,test)}
    base.save(target/'result.json',result)
    del model,training,validation;tf.keras.backend.clear_session();gc.collect()
    return result

def run(a):
    if not tf.config.list_physical_devices('GPU') and not a.smoke:raise RuntimeError('GPU required')
    if tf.__version__!='2.20.0' or tf.keras.__version__!='3.13.2':raise RuntimeError('Use pinned software')
    tf.keras.mixed_precision.set_global_policy('float32')
    tf.config.experimental.enable_op_determinism()
    if a.smoke:a.output=a.output/'development_smoke'
    a.output.mkdir(parents=True,exist_ok=True)
    spec=base.read(a.source/'original_protocol_splits.json')
    config={'experiment':'original_decoder_pair_v1','variants':VARIANTS,'lambda':.30,'smoke':a.smoke,
       'max_epochs':1 if a.smoke else 50,'batch_size':8,'optimizer':'Adam','initial_lr':1e-4,
       'checkpoint':'best validation classification accuracy; earliest tie',
       'early_stopping':{'patience':10,'restore_best_weights':True},
       'scheduler':{'monitor':'val_loss','factor':.5,'patience':5,'min_lr':1e-7},
       'fold_seeds':[42,43,44,45,46],'initialization':'Identical full parameter tensors within each fold; verified by SHA256',
       'augmentation':'Fresh seed-42 original augmentation per fit, constructed before model seed reset',
       'comparison':'Both variants retrained; same decoder and auxiliary objective. Only residual spatial feature modulation differs.',
       'test_policy':'Fixed variants and lambda; no hyperparameter or model choice based on test outcomes',
       'scope':'exploratory same-cohort comparison','environment':base.environment(),'data_sha256':spec['data_sha256'],
       'split_sha256':base.sha256(a.source/'original_protocol_splits.json'),
       'code_sha256':{n:base.sha256(a.source/n) for n in ['original_models.py','run_comparison.py','run_lambda_original.py','metrics.py','run_original_decoder_pair.py']}}
    # Canonical JSON types are also used by the resume identity.
    config=json.loads(json.dumps(config))
    identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    with base.exclusive(a.output):
        path=a.output/'protocol.json'
        if path.exists():assert base.read(path)==config,'Protocol/runtime changed; use a separate output folder'
        base.save(path,config)
        data=base.load_data(a.data,spec)
        for fold in spec['folds'][:1] if a.smoke else spec['folds']:
            hashes=[]
            for variant in VARIANTS:
                tf.keras.backend.clear_session();gc.collect();tf.keras.utils.set_random_seed(fold['seed'])
                model=build_model(variant);hashes.append(weight_hash(model));del model
            assert hashes[0]==hashes[1],'Paired variant initialization differs'
            for variant in VARIANTS:
                target=a.output/variant/f"fold{fold['fold']}"
                dst=target/'result.json'
                if dst.exists():
                    r=base.read(dst)
                    assert (r['identity'],r['variant'],r['fold'],r['initial_weight_sha256'])==(identity,variant,fold['fold'],hashes[0])
                    assert base.sha256(target/'best.weights.h5')==r['checkpoint_sha256']
                    print('PAIR_REUSED',variant,fold['fold'],flush=True)
                else:
                    print('PAIR_START',variant,fold['fold'],flush=True)
                    r=train(variant,fold,data,target,identity,hashes[0],a.smoke)
                print('PAIR_FOLD_COMPLETE',variant,fold['fold'],r['patient_metrics']['accuracy'],flush=True)
                if not a.smoke:summarize(a.output,identity)
        if not a.smoke:assert summarize(a.output,identity)['complete']
        print('ORIGINAL_DECODER_PAIR_SMOKE_COMPLETE' if a.smoke else 'ALL_ORIGINAL_DECODER_PAIR_EXPERIMENTS_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=HERE)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())
