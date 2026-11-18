"""Train modern baselines using the original Table 3 VGG/TG-CViTNet protocol."""
import argparse
import contextlib
import csv
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from efficientnet_models import build,compile_model,MODEL_NAMES,OPTIONAL_ANCHORS,CONFIGS
from metrics import scores,aggregate,paired,NAMES

HERE=Path(__file__).resolve().parent
PROBABILITIES=('Probability_Meningioma','Probability_Glioma','Probability_Pituitary')
MEASURES=('accuracy','precision','sensitivity','specificity','macro_f1','macro_auc')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    pending.replace(path)

def sha256(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def csv_save(path,rows):
    if not rows:return
    pending=Path(path).with_suffix('.csv.pending')
    with pending.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    pending.replace(path)

def environment():
    gpus=tf.config.list_physical_devices('GPU')
    return {'python':platform.python_version(),'tensorflow':tf.__version__,'keras':tf.keras.__version__,
            'gpu':tf.config.experimental.get_device_details(gpus[0]).get('device_name') if gpus else None,
            'precision':tf.keras.mixed_precision.global_policy().name,
            'tf32_enabled':tf.config.experimental.tensor_float_32_execution_enabled()}

@contextlib.contextmanager
def exclusive(directory):
    """OS locks are released on disconnect or crash; completed folds are reusable."""
    path=directory/'run.lock'
    with path.open('a+b') as f:
        f.seek(0);f.write(b'1');f.flush();f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def load_data(directory,spec):
    for name,expected in spec['data_sha256'].items():
        if sha256(directory/name)!=expected:raise ValueError(f'Data identity differs: {name}')
    images=np.load(directory/'images.npy',mmap_mode='r')
    masks=np.load(directory/'masks.npy',mmap_mode='r')
    y=np.load(directory/'labels.npy').astype(np.int32)-1
    patients=np.load(directory/'patient_ids.npy').astype(str)
    assert images.shape==masks.shape==(3064,224,224) and images.dtype==masks.dtype==np.uint8
    assert set(y)=={0,1,2} and len(np.unique(patients))==233
    all_tests=[]
    for fold in spec['folds']:
        parts=[np.array(fold[k],dtype=int) for k in ('train','validation','test')]
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(len(y)))
        assert len({pid for part in parts for pid in patients[part]})==sum(len(set(patients[part])) for part in parts)
        for part in parts:
            assert len(np.unique(part))==len(part) and set(y[part])=={0,1,2}
        all_tests.extend(fold['test'])
    np.testing.assert_array_equal(np.sort(all_tests),np.arange(len(y)))
    return images,masks,y,patients

def augmentation():
    L=tf.keras.layers
    return tf.keras.Sequential([L.RandomFlip('horizontal',seed=42),
        L.RandomRotation(.03,fill_mode='reflect',seed=43),
        L.RandomTranslation(.03,.03,fill_mode='reflect',seed=44),
        L.RandomZoom((-.05,.05),(-.05,.05),fill_mode='reflect',seed=45)])

def dataset(data,indices,aug,*,guided,training):
    """Original Cells 8/39: batch before augmentation; stateful intensity draws."""
    images,masks,y,_=data
    if guided:
        ds=tf.data.Dataset.from_tensor_slices((images[indices],masks[indices],y[indices]))
        def normalize(image,mask,label):
            return tf.cast(image[...,None],tf.float32)/255.,tf.cast(mask[...,None],tf.float32),label
        def augment(image,mask,label):
            both=aug(tf.concat([image,mask],axis=-1),training=True)
            image,mask=both[...,:1],tf.cast(both[...,1:]>.5,tf.float32)
            image=tf.image.random_brightness(image,.04)
            image=tf.image.random_contrast(image,.90,1.10)
            return tf.clip_by_value(image,0.,1.),mask,label
        def target(image,mask,label):
            return image,{'classification':tf.one_hot(label,3),'tumor_attention':mask}
    else:
        ds=tf.data.Dataset.from_tensor_slices((images[indices],y[indices]))
        def normalize(image,label):return tf.cast(image[...,None],tf.float32)/255.,label
        def augment(image,label):
            image=aug(image,training=True)
            image=tf.image.random_brightness(image,.04)
            image=tf.image.random_contrast(image,.90,1.10)
            return tf.clip_by_value(image,0.,1.),label
        def target(image,label):return image,tf.one_hot(label,3)
    if training:ds=ds.shuffle(len(indices),seed=42,reshuffle_each_iteration=True)
    ds=ds.map(normalize,num_parallel_calls=tf.data.AUTOTUNE).batch(8,drop_remainder=False)
    if training:ds=ds.map(augment,num_parallel_calls=tf.data.AUTOTUNE)
    ds=ds.map(target,num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    options=tf.data.Options();options.experimental_deterministic=True
    return ds.with_options(options)

def predict(model,images,indices):
    values=[]
    for start in range(0,len(indices),8):
        batch=indices[start:start+8]
        output=model(images[batch,...,None].astype(np.float32)/255.,training=False)
        values.append((output['classification'] if isinstance(output,dict) else output).numpy())
    return np.concatenate(values)

class LearningRateHistory(tf.keras.callbacks.Callback):
    def on_epoch_begin(self,epoch,logs=None):
        self.used_lr=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
    def on_epoch_end(self,epoch,logs=None):
        logs['learning_rate']=self.used_lr

def train_fold(name,fold,data,target,identity,smoke=False):
    images,_,y,patients=data
    train,val,test=[np.array(fold[k],dtype=int) for k in ('train','validation','test')]
    if smoke:
        train=np.concatenate([train[y[train]==c][:2] for c in range(3)])
        val=np.concatenate([val[y[val]==c][:2] for c in range(3)])
        test=val.copy()  # smoke evaluates only development patients, never the outer test.
    tf.keras.backend.clear_session();gc.collect()
    tf.keras.utils.set_random_seed(42)
    aug=augmentation()
    guided=name=='tgcvit_original'
    # Match original order: construct datasets before resetting model seed.
    training=dataset(data,train,aug,guided=guided,training=True)
    valid=dataset(data,val,aug,guided=guided,training=False)
    tf.keras.utils.set_random_seed(fold['seed'])
    model=build(name);compile_model(model,name)
    monitor='val_classification_accuracy' if guided else 'val_accuracy'
    target.mkdir(parents=True,exist_ok=True)
    checkpoint=target/'best.weights.h5'
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(checkpoint,monitor=monitor,mode='max',save_best_only=True,save_weights_only=True),
        tf.keras.callbacks.EarlyStopping(monitor=monitor,mode='max',patience=10,restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',mode='min',factor=.5,patience=5,min_lr=1e-7),
        LearningRateHistory(),tf.keras.callbacks.CSVLogger(target/'history.csv'),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    start=time.perf_counter()
    history=model.fit(training,validation_data=valid,epochs=1 if smoke else 50,callbacks=callbacks,verbose=2).history
    elapsed=time.perf_counter()-start
    if not all(np.isfinite(values).all() for values in history.values()):raise RuntimeError('Non-finite training history')
    if not checkpoint.exists():raise RuntimeError('No best-validation checkpoint was written')
    model.load_weights(checkpoint)
    p=predict(model,images,test)
    ids,truth,means=aggregate(patients[test],y[test],p)
    result={'model':name,'fold':fold['fold'],'identity':identity,'scope':'development smoke' if smoke else 'original protocol outer test',
            'environment':environment(),'epochs_trained':len(history['loss']),'best_epoch':int(np.argmax(history[monitor]))+1,
            'best_validation_accuracy':float(max(history[monitor])),'selection_monitor':monitor,
            'seconds':elapsed,'parameters':model.count_params(),'checkpoint_sha256':sha256(checkpoint),
            'history':{k:list(map(float,v)) for k,v in history.items()},
            'split_counts':{'slices':fold['slices'],'patients':fold['patients']},
            'slice_predictions':{'dataset_index':test.tolist(),'patient_id':patients[test].tolist(),'truth':y[test].tolist(),'probabilities':p.tolist()},
            'patient_predictions':{'id':ids.tolist(),'truth':truth.tolist(),'probabilities':means.tolist()},
            'slice_metrics':scores(y[test],p),'patient_metrics':scores(truth,means)}
    save(target/'result.json',result)
    del model,training,valid;tf.keras.backend.clear_session();gc.collect()
    return result

def pool(records,level):
    key='id' if level=='patient' else 'dataset_index'
    rows=[r[f'{level}_predictions'] for r in records]
    ids=np.concatenate([r[key] for r in rows]);order=np.argsort(ids)
    assert len(np.unique(ids))==len(ids)
    return ids[order],np.concatenate([r['truth'] for r in rows])[order],np.concatenate([r['probabilities'] for r in rows])[order]

def reference_rows(archive,name,level):
    key='Patient_ID' if level=='patient' else 'Dataset_Index'
    with (archive/f'{name}_All_OOF_{level.title()}_Predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:r[key] if level=='patient' else int(r[key]))
    return np.array([r[key] if level=='patient' else int(r[key]) for r in rows]),np.array([int(r['True_Label']) for r in rows]),np.array([[float(r[c]) for c in PROBABILITIES] for r in rows])

def summarize(output,spec,archive):
    """Partial tables explicitly identify completed folds; full OOF needs all five."""
    models={};table=[];pairwise={};all_records={};csv_rows={'slice':[],'patient':[]}
    for name in (*MODEL_NAMES,*OPTIONAL_ANCHORS):
        records=[read(p) for p in sorted((output/name).glob('fold*/result.json'))]
        if not records:continue
        assert all(r['scope']=='original protocol outer test' for r in records)
        complete=[r['fold'] for r in records]==[1,2,3,4,5]
        record={'completed_folds':[r['fold'] for r in records],'complete':complete}
        for level in ('slice','patient'):
            values={k:np.array([r[f'{level}_metrics'][k] for r in records]) for k in MEASURES}
            record[f'fold_{level}_metrics']={k:{'mean':float(v.mean()),'sample_sd':float(v.std(ddof=1)) if len(v)>1 else None} for k,v in values.items()}
            if complete:
                ids,y,p=pool(records,level)
                assert len(ids)==(233 if level=='patient' else 3064)
                record[f'pooled_{level}_metrics']=scores(y,p)
                all_records[name,level]=(ids,y,p)
                for r in records:
                    batch=r[f'{level}_predictions'];idkey='id' if level=='patient' else 'dataset_index'
                    for j,item in enumerate(batch[idkey]):
                        csv_rows[level].append({'Model':name,'Fold':r['fold'],idkey:item,
                            'True_Label':batch['truth'][j],'Predicted_Label':int(np.argmax(batch['probabilities'][j])),
                            **dict(zip(PROBABILITIES,batch['probabilities'][j]))})
            table.append({'model':name,'level':level,'completed_folds':len(records),'complete':complete,
                          **{k+'_fold_mean':record[f'fold_{level}_metrics'][k]['mean'] for k in MEASURES},
                          **{k+'_fold_sd':record[f'fold_{level}_metrics'][k]['sample_sd'] for k in MEASURES}})
        models[name]=record
    if archive is not None:
        for stem in ('TG_CViTNet','VGG16_Baseline'):
            key=f'archived_{stem}'
            reference=reference_rows(archive,stem,'patient')
            pairwise[key]={}
            for name in MODEL_NAMES:
                if (name,'patient') not in all_records:continue
                ids,y,p=all_records[name,'patient']
                np.testing.assert_array_equal(ids,reference[0]);np.testing.assert_array_equal(y,reference[1])
                pairwise[key][name]=paired(y,reference[2],p)
            # Holm correction across the current runner comparison family (not the original six-model family).
            ordered=sorted(pairwise[key],key=lambda n:pairwise[key][n]['mcnemar_exact_p'])
            running=0.
            for i,name in enumerate(ordered):
                running=max(running,min(1.,(len(MODEL_NAMES)-i)*pairwise[key][name]['mcnemar_exact_p']))
                pairwise[key][name]['mcnemar_p_holm_current_family']=running
    result={'protocol':read(output/'protocol.json'),'models':models,'paired_archived_references':pairwise,
            'reference_scope':'Archived original OOF probabilities; settings and folds matched; historical runtime is not a new matched execution.',
            'full_comparison_complete':all(name in models and models[name]['complete'] for name in MODEL_NAMES),
            'interpretation':'Exploratory same-cohort comparison; does not establish external generalization or isolate encoder effects inside TG-CViTNet.'}
    save(output/'comparison_summary.json',result)
    csv_save(output/'classification_summary.csv',table)
    for level,rows in csv_rows.items():csv_save(output/f'all_oof_{level}_predictions.csv',rows)
    return result

def run(args):
    if args.models is None:args.models=list(MODEL_NAMES)
    if any(n not in (*MODEL_NAMES,*OPTIONAL_ANCHORS) for n in args.models) or len(set(args.models))!=len(args.models):raise ValueError('Unknown or repeated model')
    if args.after_experiment is not None and not args.smoke:
        prior=read(args.after_experiment)
        expected={'concat','auxiliary_0.30','guided_0.00','guided_0.10','guided_0.30','guided_0.50','adaptive_0.30'}
        if (prior.get('patients'),prior.get('slices'))!=(233,3064) or not expected.issubset(prior.get('models',{})):
            raise RuntimeError('The preceding experiment summary is not complete')
        if any(len(prior['models'][name].get('patient_fold_metrics',[]))!=5 for name in expected):
            raise RuntimeError('The preceding experiment has not completed all five folds')
    if args.smoke:args.output=args.output/'development_smoke'
    args.output.mkdir(parents=True,exist_ok=True)
    gpus=tf.config.list_physical_devices('GPU')
    if not args.smoke and not args.summarize_only and not gpus:raise RuntimeError('A GPU runtime is required for full training')
    tf.keras.mixed_precision.set_global_policy('float32')
    tf.keras.utils.set_random_seed(42);tf.config.experimental.enable_op_determinism()
    spec=read(args.splits)
    config={'experiment':'efficientnet_b0_original_protocol_v1','smoke':args.smoke,
        'max_epochs':1 if args.smoke else 50,'batch_size':8,'optimizer':'Adam','initial_lr':1e-4,
        'early_stopping':{'monitor':'validation classification accuracy','mode':'max','patience':10,'restore_best_weights':True},
        'scheduler':{'class':'ReduceLROnPlateau','monitor':'val_loss','mode':'min','factor':.5,'patience':5,'min_lr':1e-7},
        'model_seeds':[42,43,44,45,46],'initialization':'random, no pretraining','input':'224x224x1; [0,1]',
        'evaluation':'best validation-accuracy checkpoint, not final epoch','augmentation':'original Cells 8/39: shuffled every epoch, batch before geometry/intensity augmentation',
        'augmentation_reset':'fresh seed-42 augmentation instance per fold, shared settings; historical global RNG stream is not reproduced bit for bit',
        'tensorflow_target':'2.20.0','keras_target':'3.13.2','runtime':{'tensorflow':tf.__version__,'keras':tf.keras.__version__},
        'models':CONFIGS,'splits_sha256':sha256(args.splits),
        'data_sha256':spec['data_sha256'],
        'code_sha256':{str(p.relative_to(HERE)):sha256(p) for p in sorted(HERE.rglob('*.py'))}}
    identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    with exclusive(args.output):
        protocol=args.output/'protocol.json'
        if protocol.exists() and read(protocol)!=config:raise ValueError('Existing output uses different code, data, settings, or runtime; choose a new output folder')
        save(protocol,config)
        if args.summarize_only:
            summarize(args.output,spec,args.archive);return
        if tf.__version__!='2.20.0' or tf.keras.__version__!='3.13.2':
            raise RuntimeError('Use TensorFlow 2.20.0 and Keras 3.13.2 as pinned in the notebook.')
        data=load_data(args.data,spec)
        if args.archive:
            for name,expected in spec['archive_sha256'].items():
                if sha256(args.archive/name)!=expected:raise ValueError(f'Archived reference differs: {name}')
        for name in args.models:
            for fold in spec['folds'][:1] if args.smoke else spec['folds']:
                target=args.output/name/f"fold{fold['fold']}"
                result_path=target/'result.json'
                if result_path.exists():
                    result=read(result_path)
                    if result['identity']!=identity or (result['model'],result['fold'])!=(name,fold['fold']):raise ValueError('Completed record identity mismatch')
                    if not args.smoke:
                        np.testing.assert_array_equal(result['slice_predictions']['dataset_index'],fold['test'])
                        np.testing.assert_array_equal(result['slice_predictions']['truth'],data[2][fold['test']])
                    print('REUSED',name,fold['fold'],flush=True)
                else:
                    print('ORIGINAL_PROTOCOL_START',name,fold['fold'],flush=True)
                    result=train_fold(name,fold,data,target,identity,args.smoke)
                    print('ORIGINAL_PROTOCOL_COMPLETE',name,fold['fold'],result['patient_metrics']['accuracy'],flush=True)
                if not args.smoke:summarize(args.output,spec,args.archive)
        print('DEVELOPMENT_SMOKE_COMPLETE' if args.smoke else 'REQUESTED_MODELS_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--splits',type=Path,default=HERE/'original_protocol_splits.json')
    p.add_argument('--archive',type=Path,default=None)
    p.add_argument('--models',nargs='+',choices=(*MODEL_NAMES,*OPTIONAL_ANCHORS))
    p.add_argument('--after-experiment',type=Path)
    p.add_argument('--smoke',action='store_true');p.add_argument('--summarize-only',action='store_true')
    run(p.parse_args())
