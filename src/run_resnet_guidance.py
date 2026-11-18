"""ResNet50 encoder + original ViT and residual tumor guidance; five original folds."""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import matthews_corrcoef,cohen_kappa_score,log_loss,average_precision_score
import run_comparison as base
from metrics import scores,aggregate,paired,NAMES
from resnet_models import build_model,compile_model
from localization_followup import metrics as mask_metrics,METRICS as LOCAL_METRICS
HERE=Path(__file__).resolve().parent

def classification(y,p):
    r=scores(y,p);pred=p.argmax(1);cm=np.array(r['confusion_matrix']);tp=np.diag(cm);fn=cm.sum(1)-tp;fp=cm.sum(0)-tp;tn=len(y)-tp-fn-fp
    def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    precision=div(tp,tp+fp);recall=div(tp,tp+fn);f1=div(2*tp,2*tp+fp+fn);support=cm.sum(1)
    r.update(mcc=float(matthews_corrcoef(y,pred)),kappa=float(cohen_kappa_score(y,pred)),log_loss=float(log_loss(y,p,labels=[0,1,2])),
      balanced_accuracy=float(recall.mean()),weighted_precision=float(np.average(precision,weights=support)),weighted_sensitivity=float(np.average(recall,weights=support)),weighted_f1=float(np.average(f1,weights=support)),
      macro_average_precision=float(average_precision_score(np.eye(3)[y],p,average='macro')),micro_average_precision=float(average_precision_score(np.eye(3)[y],p,average='micro')))
    for i,name in enumerate(NAMES):r['classes'][name].update(tp=int(tp[i]),tn=int(tn[i]),fp=int(fp[i]),fn=int(fn[i]),average_precision=float(average_precision_score(y==i,p[:,i])))
    return r

def evaluate(model,data,indices,target,keep_maps):
    images,masks,y,patients=data;prob=[];rows=[];maps=[]
    for start in range(0,len(indices),8):
        batch=indices[start:start+8];out=model(images[batch,...,None].astype(np.float32)/255.,training=False)
        p=out['classification'].numpy();a=out['tumor_attention'].numpy()[...,0]
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
        prob.append(p)
        if keep_maps:maps.append(a)
        for j,idx in enumerate(batch):
            pred=a[j]>=.5;truth=masks[idx]>0
            r=mask_metrics(truth,pred);tn=np.count_nonzero(~truth&~pred);fp=np.count_nonzero(~truth&pred)
            r['specificity']=float(tn/(tn+fp)) if tn+fp else 0.
            rows.append(dict(dataset_index=int(idx),patient_id=str(patients[idx]),label=int(y[idx]),reference_area=int(truth.sum()),**r))
    p=np.concatenate(prob);ids,labels,means=aggregate(patients[indices],y[indices],p)
    patient_rows=[]
    for pid in ids:
        block=[r for r in rows if r['patient_id']==pid]
        patient_rows.append(dict(patient_id=str(pid),label=block[0]['label'],slices=len(block),reference_area=float(np.mean([r['reference_area'] for r in block])),
            **{k:float(np.mean([r[k] for r in block])) for k in (*LOCAL_METRICS,'specificity')}))
    localization={level:{k:float(np.mean([r[k] for r in block])) for k in (*LOCAL_METRICS,'specificity')} for level,block in [('slice',rows),('patient',patient_rows)]}
    if keep_maps:
        with (target/'attention.pending').open('wb') as f:np.savez_compressed(f,dataset_index=indices,attention=np.concatenate(maps))
        (target/'attention.pending').replace(target/'attention.npz')
    return dict(slice_metrics=classification(y[indices],p),patient_metrics=classification(labels,means),localization=localization,
        slice_predictions=dict(dataset_index=indices.tolist(),patient_id=patients[indices].tolist(),truth=y[indices].tolist(),probabilities=p.tolist()),
        patient_predictions=dict(id=ids.tolist(),truth=labels.tolist(),probabilities=means.tolist()),localization_slices=rows,localization_patients=patient_rows)

def train(fold,data,target,identity,smoke):
    tr,val,test=[np.asarray(fold[k],int) for k in ('train','validation','test')]
    if smoke:
        tr=np.concatenate([tr[data[2][tr]==c][:2] for c in range(3)]);val=np.concatenate([val[data[2][val]==c][:2] for c in range(3)]);test=val.copy()
    tf.keras.backend.clear_session();gc.collect();tf.keras.utils.set_random_seed(42)
    aug=base.augmentation();training=base.dataset(data,tr,aug,guided=True,training=True);validation=base.dataset(data,val,aug,guided=True,training=False)
    model=build_model('guided',fold['seed']);compile_model(model,'guided');tf.keras.utils.set_random_seed(fold['seed']+40000)
    target.mkdir(parents=True,exist_ok=True);checkpoint=target/'best.weights.h5';monitor='val_classification_accuracy'
    callbacks=[tf.keras.callbacks.ModelCheckpoint(checkpoint,monitor=monitor,mode='max',save_best_only=True,save_weights_only=True),
        tf.keras.callbacks.EarlyStopping(monitor=monitor,mode='max',patience=10,restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_lr=1e-7),base.LearningRateHistory(),tf.keras.callbacks.CSVLogger(target/'history.csv'),tf.keras.callbacks.TerminateOnNaN()]
    start=time.perf_counter();h=model.fit(training,validation_data=validation,epochs=1 if smoke else 50,callbacks=callbacks,verbose=2).history
    assert monitor in h and checkpoint.exists() and all(np.isfinite(v).all() for v in h.values())
    seconds=time.perf_counter()-start;model.load_weights(checkpoint)
    result=dict(fold=fold['fold'],identity=identity,model='resnet_guided',seed=fold['seed'],parameters=model.count_params(),environment=base.environment(),checkpoint_sha256=base.sha256(checkpoint),
        scope='development-only smoke' if smoke else 'exploratory original-patient-partition test',training_seconds=seconds,epochs_trained=len(h['loss']),best_epoch=int(np.argmax(h[monitor]))+1,
        history={k:list(map(float,v)) for k,v in h.items()},**evaluate(model,data,test,target,not smoke))
    base.save(target/'result.json',result);del model,training,validation;tf.keras.backend.clear_session();gc.collect();return result

def summarize(output,identity):
    records=[base.read(p) for p in sorted(output.glob('fold*/result.json'))];assert all(r['identity']==identity for r in records)
    complete=[r['fold'] for r in records]==[1,2,3,4,5];result=dict(complete=complete,completed_folds=[r['fold'] for r in records],scope='Exploratory ResNet50 adaptation on the existing development cohort; does not replace or independently validate original results.')
    summary_rows=[]
    for level in ('slice','patient'):
        scalar_keys=[k for k,v in records[0][level+'_metrics'].items() if isinstance(v,(int,float)) and k not in ('n','correct')]
        metrics={k:dict(mean=float(np.mean([r[level+'_metrics'][k] for r in records])),sample_sd=float(np.std([r[level+'_metrics'][k] for r in records],ddof=1)) if len(records)>1 else None) for k in scalar_keys}
        result[level+'_fold_metrics']=metrics
        for k,v in metrics.items():summary_rows.append(dict(level=level,metric=k,**v,completed_folds=len(records)))
        for name in NAMES:
            for k,v in records[0][level+'_metrics']['classes'][name].items():
                if isinstance(v,(int,float)) and k not in ('support','tp','tn','fp','fn'):
                    values=[r[level+'_metrics']['classes'][name][k] for r in records]
                    summary_rows.append(dict(level=level+'_'+name,metric=k,mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1)) if len(records)>1 else None,completed_folds=len(records)))
        # ECE lives in its own nested record, retain it in the summary table too.
        values=[r[level+'_metrics']['top_label_calibration']['ece'] for r in records]
        summary_rows.append(dict(level=level,metric='top_label_ece',mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1)) if len(records)>1 else None,completed_folds=len(records)))
        if complete:
            ids,y,p=base.pool(records,level);assert len(ids)==(233 if level=='patient' else 3064);result['pooled_'+level]=classification(y,p)
            rows=[dict(id=str(ids[j]),truth=int(y[j]),**dict(zip(base.PROBABILITIES,p[j].tolist()))) for j in range(len(ids))];base.csv_save(output/('oof_'+level+'.csv'),rows)
    result['localization_fold_metrics']={level:{k:dict(mean=float(np.mean([r['localization'][level][k] for r in records])),sample_sd=float(np.std([r['localization'][level][k] for r in records],ddof=1)) if len(records)>1 else None) for k in (*LOCAL_METRICS,'specificity')} for level in ('slice','patient')}
    for level in ('slice','patient'):
        for k,v in result['localization_fold_metrics'][level].items():summary_rows.append(dict(level=level+'_localization',metric=k,**v,completed_folds=len(records)))
    for level,key in [('slice','localization_slices'),('patient','localization_patients')]:base.csv_save(output/('localization_'+level+'.csv'),[dict(fold=r['fold'],**row) for r in records for row in r[key]])
    if complete:
        result['archived_patient_comparisons']={};ids,y,p=base.pool(records,'patient')
        for name in ('TG_CViTNet','VGG16_Baseline'):
            if not (HERE/'archived_references'/f'{name}_All_OOF_Patient_Predictions.csv').exists():continue
            rid,ry,rp=base.reference_rows(HERE/'archived_references',name,'patient');np.testing.assert_array_equal(ids,rid);np.testing.assert_array_equal(y,ry)
            result['archived_patient_comparisons'][name]=paired(y,p,rp)
        ordered=sorted(result['archived_patient_comparisons'],key=lambda k:result['archived_patient_comparisons'][k]['mcnemar_exact_p']);running=0.
        for i,name in enumerate(ordered):
            row=result['archived_patient_comparisons'][name];running=max(running,min(1.,(len(ordered)-i)*row['mcnemar_exact_p']));row['mcnemar_holm_two']=running
        patient_rows=[v for r in records for v in r['localization_patients']];result['localization_by_class']={name:{k:dict(mean=float(np.mean([v[k] for v in patient_rows if v['label']==c])),sample_sd=float(np.std([v[k] for v in patient_rows if v['label']==c],ddof=1))) for k in (*LOCAL_METRICS,'specificity')} for c,name in enumerate(NAMES)}
    # Recalculate archived references with the same metric definitions and folds.
    summary_rows=[dict(model='ResNet50-TG-CViTNet',**row) for row in summary_rows]
    if complete:
        result['archived_reference_metrics']={}
        for name in ('TG_CViTNet','VGG16_Baseline'):
            if not (HERE/'archived_references'/f'{name}_All_OOF_Patient_Predictions.csv').exists():continue
            result['archived_reference_metrics'][name]={}
            for level in ('slice','patient'):
                ids,y,p=base.reference_rows(HERE/'archived_references',name,level)
                fold_metrics=[]
                for record in records:
                    own=record[level+'_predictions'];key='id' if level=='patient' else 'dataset_index'
                    keep=np.isin(ids,np.asarray(own[key]));assert int(keep.sum())==len(own[key])
                    fold_metrics.append(classification(y[keep],p[keep]))
                result['archived_reference_metrics'][name][level]=dict(folds=fold_metrics,pooled=classification(y,p))
                for metric,v in fold_metrics[0].items():
                    if isinstance(v,(int,float)) and metric not in ('n','correct'):
                        values=[r[metric] for r in fold_metrics];summary_rows.append(dict(model=name,level=level,metric=metric,mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1)),completed_folds=5))
                values=[r['top_label_calibration']['ece'] for r in fold_metrics];summary_rows.append(dict(model=name,level=level,metric='top_label_ece',mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1)),completed_folds=5))
    base.csv_save(output/'all_metrics.csv',summary_rows);base.save(output/'resnet_guidance_summary.json',result);return result

def run(a):
    if not a.smoke and not tf.config.list_physical_devices('GPU'):raise RuntimeError('GPU required')
    assert tf.__version__=='2.20.0' and tf.keras.__version__=='3.13.2'
    tf.keras.mixed_precision.set_global_policy('float32');tf.config.experimental.enable_op_determinism()
    if a.smoke:a.output=a.output/'development_smoke'
    a.output.mkdir(exist_ok=True,parents=True);spec=base.read(HERE/'original_protocol_splits.json')
    config=dict(experiment='resnet50_original_residual_guidance_v1',lambda_tumor=.30,fold_seeds=[42,43,44,45,46],max_epochs=1 if a.smoke else 50,batch=8,lr=1e-4,
      checkpoint='best validation classification accuracy; earliest tie',early_stopping_patience=10,scheduler=dict(monitor='val_loss',factor=.5,patience=5,min_lr=1e-7),
      encoder='Full random-initialized ResNet50: native 7x7x2048 bottleneck, projection to 256; five-stage 256/128/64/32/16 decoder',
      guidance='original F+F*A; resize predicted MRI-only attention to 7x7; original ViT and fusion head',component_seed_offsets=dict(cnn=0,vit=10000,decoder=20000,fusion=30000,training=40000),
      thresholds=[.5],localization='slice-first and patient-averaged; penalized empty-map HD95/ASSD on 224-pixel grid',data_sha256=spec['data_sha256'],
      splits_sha256=base.sha256(HERE/'original_protocol_splits.json'),code_sha256={str(p.relative_to(HERE)):base.sha256(p) for p in sorted(HERE.rglob('*.py'))},
      software=dict(tf=tf.__version__,keras=tf.keras.__version__),smoke=a.smoke)
    identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    with base.exclusive(a.output):
        protocol=a.output/'protocol.json'
        if protocol.exists():assert base.read(protocol)==config,'Changed protocol; use new output folder'
        base.save(protocol,config);data=base.load_data(a.data,spec)
        for fold in (spec['folds'][:1] if a.smoke else spec['folds']):
            target=a.output/f"fold{fold['fold']}";path=target/'result.json'
            if path.exists():
                r=base.read(path);assert r['identity']==identity and r['fold']==fold['fold'];assert base.sha256(target/'best.weights.h5')==r['checkpoint_sha256']
                if not a.smoke:np.testing.assert_array_equal(r['slice_predictions']['dataset_index'],fold['test'])
                print('RESNET_GUIDED_REUSED',fold['fold'],flush=True)
            else:
                print('RESNET_GUIDED_START',fold['fold'],flush=True);r=train(fold,data,target,identity,a.smoke)
            print('RESNET_GUIDED_FOLD_COMPLETE',fold['fold'],r['patient_metrics']['accuracy'],flush=True)
            if not a.smoke:summarize(a.output,identity)
        print('RESNET_GUIDED_SMOKE_COMPLETE' if a.smoke else 'RESNET_GUIDED_ALL_FIVE_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');run(p.parse_args())
