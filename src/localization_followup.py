"""Frozen original-checkpoint localization sensitivity; no fitting or threshold selection."""
import argparse,csv,gc,hashlib,json,math
from pathlib import Path
import numpy as np
import tensorflow as tf
from scipy.ndimage import binary_erosion,distance_transform_edt,generate_binary_structure
from original_models import build_model
import run_comparison as base

THRESHOLDS=(.30,.40,.50,.60,.70)
NAMES=('Meningioma','Glioma','Pituitary')
METRICS=('dice','iou','precision','sensitivity','hd95_pixels','assd_pixels','empty_prediction')

def metrics(gt,pred):
    gt=np.asarray(gt,dtype=bool);pred=np.asarray(pred,dtype=bool)
    assert gt.shape==pred.shape and gt.any()
    tp=int(np.logical_and(gt,pred).sum());a=int(gt.sum());b=int(pred.sum())
    if b:
        structure=generate_binary_structure(2,1)
        g=gt & ~binary_erosion(gt,structure=structure,border_value=0)
        p=pred & ~binary_erosion(pred,structure=structure,border_value=0)
        distances=np.concatenate([distance_transform_edt(~g)[p],distance_transform_edt(~p)[g]])
        hd95=float(np.percentile(distances,95));assd=float(distances.mean())
    else:
        hd95=assd=math.hypot(gt.shape[0]-1,gt.shape[1]-1)
    return dict(dice=2*tp/(a+b+1e-12),iou=tp/(a+b-tp+1e-12),
                precision=tp/b if b else 0.,sensitivity=tp/a,
                hd95_pixels=hd95,assd_pixels=assd,empty_prediction=int(b==0))

def summary(rows):
    return {k:{'mean':float(np.mean([r[k] for r in rows])),
               'sample_sd':float(np.std([r[k] for r in rows],ddof=1)) if len(rows)>1 else None}
            for k in METRICS}

def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    spec=base.read(args.source/'original_protocol_splits.json')
    data=base.load_data(args.data,spec)
    images,masks,y,patients=data
    archive=args.checkpoints/'TG_CViTNet_All_OOF_Slice_Predictions.csv'
    with archive.open(encoding='utf-8-sig',newline='') as f:reference={int(r['Dataset_Index']):r for r in csv.DictReader(f)}
    assert len(reference)==3064
    tf.keras.mixed_precision.set_global_policy('float32')
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    identity={'thresholds':THRESHOLDS,'data_sha256':spec['data_sha256'],
              'archive_sha256':base.sha256(archive),'script_sha256':base.sha256(Path(__file__)),
              'software':{'tensorflow':tf.__version__,'keras':tf.keras.__version__}}
    all_rows=[]
    for fold in spec['folds']:
        fid=fold['fold'];idx=np.asarray(fold['test'],dtype=int)
        target=args.output/f'fold{fid}'
        target.mkdir(exist_ok=True)
        checkpoint=args.checkpoints/f'TumorGuided_Concat_Fold_{fid}.weights.h5'
        this={**identity,'checkpoint_sha256':base.sha256(checkpoint),'indices':idx.tolist()}
        record=target/'metrics.json'
        if record.exists():
            saved=base.read(record)
            # JSON converts tuples to lists.
            assert json.dumps(saved['identity'],sort_keys=True)==json.dumps(this,sort_keys=True)
            all_rows.extend(saved['rows']);print('LOCALIZATION_REUSED',fid,flush=True);continue
        tf.keras.backend.clear_session();gc.collect()
        model=build_model('guided');model.load_weights(checkpoint)
        rows=[];prob_errors=[];dice_errors=[];maps=[]
        for start in range(0,len(idx),8):
            batch=idx[start:start+8]
            out=model(images[batch,...,None].astype(np.float32)/255.,training=False)
            probabilities=out['classification'].numpy()
            attention=out['tumor_attention'].numpy()[...,0]
            assert np.isfinite(attention).all() and attention.min()>=0 and attention.max()<=1
            maps.append(attention)
            for i,index in enumerate(batch):
                ref=reference[int(index)]
                assert int(ref['Fold'])==fid and ref['Patient_ID']==patients[index] and int(ref['True_Label'])==y[index]
                p=np.array([float(ref[k]) for k in base.PROBABILITIES])
                prob_errors.append(float(np.max(np.abs(p-probabilities[i]))))
                assert prob_errors[-1]<5e-4,'Original classification probabilities were not reproduced'
                for threshold in THRESHOLDS:
                    score=metrics(masks[index]>0,attention[i]>=threshold)
                    rows.append({'fold':fid,'dataset_index':int(index),'patient_id':str(patients[index]),
                                 'label':int(y[index]),'threshold':threshold,**score})
                    if threshold==.5:dice_errors.append(abs(score['dice']-float(ref['Attention_Dice'])))
            if start%80==0:print('LOCALIZATION_PROGRESS',fid,start,len(idx),flush=True)
        assert max(dice_errors)<1e-3,'Original attention overlap was not reproduced'
        # Save exact float32 maps, with checkpoint/data identity and no quantization.
        with (target/'attention.pending').open('wb') as f:
            np.savez_compressed(f,dataset_index=idx,attention=np.concatenate(maps))
        (target/'attention.pending').replace(target/'attention.npz')
        base.save(record,{'identity':this,'rows':rows,'max_probability_error':max(prob_errors),
                          'max_dice_error_at_0_5':max(dice_errors)})
        all_rows.extend(rows)
        del model,out,maps;tf.keras.backend.clear_session();gc.collect()
        print('LOCALIZATION_FOLD_COMPLETE',fid,flush=True)
    assert len(all_rows)==3064*len(THRESHOLDS)
    base.csv_save(args.output/'slice_metrics.csv',all_rows)
    patient_rows=[]
    for threshold in THRESHOLDS:
        current=[r for r in all_rows if r['threshold']==threshold]
        for pid in np.unique(patients):
            block=[r for r in current if r['patient_id']==pid]
            assert len({r['fold'] for r in block})==len({r['label'] for r in block})==1
            patient_rows.append({'patient_id':str(pid),'fold':block[0]['fold'],'label':block[0]['label'],
                                 'threshold':threshold,'slices':len(block),
                                 **{k:float(np.mean([r[k] for r in block])) for k in METRICS}})
    base.csv_save(args.output/'patient_metrics.csv',patient_rows)
    report={'complete':True,'patients':233,'slices':3064,'thresholds':THRESHOLDS,
            'selection':'All thresholds reported descriptively; no threshold selected using test results.',
            'aggregation':'Slice metrics averaged within patient; mean/sample SD across patients. Slice-averaged fold means separately reproduce the original overlap convention.',
            'boundary_definition':'Four-connected pixel boundaries; Euclidean distances on resized 224-square grid. HD95 is the 95th percentile of concatenated directed boundary distances; ASSD is their mean. No physical spacing was available.',
            'empty_prediction_policy':'Reference masks must be nonempty. For empty predictions, precision/recall/Dice/IoU are zero and boundary distances are assigned the image-grid diagonal; empty-prediction fractions are also reported.',
            'identity':identity,'results':{}}
    for threshold in THRESHOLDS:
        pr=[r for r in patient_rows if r['threshold']==threshold]
        sr=[r for r in all_rows if r['threshold']==threshold]
        folds=[{k:float(np.mean([r[k] for r in sr if r['fold']==f])) for k in METRICS} for f in range(1,6)]
        report['results'][str(threshold)]={'patient':summary(pr),
            'classes':{n:summary([r for r in pr if r['label']==c]) for c,n in enumerate(NAMES)},
            'slice_averaged_fold':summary(folds)}
    base.save(args.output/'localization_summary.json',report)
    print('ALL_LOCALIZATION_ANALYSES_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
