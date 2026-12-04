"""Automatic plots from a user's completed training outputs; no preset scores.

Author: Mustafa Mulla
Date: 4 December 2026

Training is never repeated here. Optional MRI inference reads the saved best
checkpoints only, verifies their recorded hashes and checks OOF probabilities.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import publication_figures as pf
from metrics import aggregate, scores, NAMES

TITLES = {'vgg16_original':'VGG-16','vit_original':'ViT-only',
          'direct_fusion':'CNN + ViT','tgcvit_original':'TG-CViTNet',
          'cross_attention':'CNN + ViT + Cross-Att.', 'guided_cross_attention':'Tumor guidance + Cross-Att.',
          'resnet50':'ResNet50','efficientnet_b0':'EfficientNet-B0',
          'convnext_tiny':'ConvNeXt-Tiny','vit_b16':'ViT-B/16',
          'swin_tiny':'Swin-Tiny','mobilevit_xxs':'MobileViT-XXS',
          'guided':'Residual guidance','auxiliary':'Auxiliary decoder',
          'resnet_guided':'ResNet guidance'}


def load_runs(args):
    root = args.results
    protocol = json.loads((root/'protocol.json').read_text())
    assert not protocol.get('smoke',False), 'Development smoke runs are not full experiments.'
    if args.kind in ('original','baselines'):
        names = protocol['requested_models']; filename = 'result.json'
    elif args.kind == 'lambda':
        selection = json.loads((root/'lambda_selection.json').read_text())
        assert selection['complete'] and not selection['selection_uses_outer_test']
        names = [f"lambda_{r['lambda']:.2f}" for r in sorted(selection['ranking'],key=lambda x:x['lambda'])]
        filename = 'outer_test_result.json'
    elif args.kind == 'decoder': names, filename = ['guided','auxiliary'], 'result.json'
    else: names, filename = ['resnet_guided'], 'result.json'
    runs = {}; paths = []
    for name in names:
        folder = root if args.kind == 'resnet' else root/name
        files = sorted(folder.glob('fold*/'+filename)); records = [json.loads(p.read_text()) for p in files]
        assert sorted(r['fold'] for r in records) == [1,2,3,4,5], f'{name}: all five folds are required.'
        assert len({r['identity'] for r in records}) == 1, 'Mixed experiment identities.'
        if args.kind == 'lambda':
            assert all(r['selection_sha256']==pf.sha(root/'lambda_selection.json') for r in records)
            assert all(r['identity']==selection['identity'] for r in records)
        assert all('smoke' not in r.get('scope','').lower() for r in records)
        prediction_rows(records)
        runs[name] = records; paths.extend(files)
    assert len({r['identity'] for records in runs.values() for r in records}) == 1, 'Models use different run identities.'
    return runs, paths


def prediction_rows(records):
    rows = []
    for r in records:
        d = r['slice_predictions']
        for i,index in enumerate(d['dataset_index']):
            row = dict(Fold=r['fold'], Dataset_Index=index, Patient_ID=str(d['patient_id'][i]),
                       True_Label=d['truth'][i], Predicted_Label=int(np.argmax(d['probabilities'][i])),
                       **dict(zip(pf.PROB,d['probabilities'][i])))
            if 'dice' in d: row['Attention_Dice'] = float(d['dice'][i])
            elif 'localization_slices' in r:
                lookup = {int(x['dataset_index']):x for x in r['localization_slices']}
                row['Attention_Dice'] = float(lookup[int(index)]['dice'])
            rows.append(row)
    return pf.validate_rows(rows)


def fold_scores(records, level):
    values = []
    for r in records:
        d = r['slice_predictions']; y,p = np.asarray(d['truth']),np.asarray(d['probabilities'])
        if level == 'patient': _,y,p = aggregate(np.asarray(d['patient_id']).astype(str),y,p)
        values.append(scores(y,p))
    return values


def comparisons(runs, output):
    """Use actual fold scores; even class sensitivities are recalculated."""
    plt = pf.plt; data = {n:{level:fold_scores(r,level) for level in ['slice','patient']} for n,r in runs.items()}
    fig,axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,(level,metric,label) in zip(axes.flat,[('patient','accuracy','Patient accuracy (%)'),
            ('patient','macro_f1','Patient macro F1 (%)'),('slice','accuracy','Slice accuracy (%)'),
            ('slice','macro_f1','Slice macro F1 (%)')]):
        means = [np.mean([r[metric] for r in data[n][level]])*100 for n in runs]
        sd = [np.std([r[metric] for r in data[n][level]],ddof=1)*100 for n in runs]
        bars = ax.bar(range(len(runs)),means,yerr=sd,capsize=3)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
        ax.set(xticks=range(len(runs)),xticklabels=[TITLES.get(n,n.replace('lambda_','λ=')) for n in runs],
               ylabel=label,ylim=(0,110)); ax.tick_params(axis='x',labelrotation=25); ax.grid(axis='y',alpha=.2)
    for ext in ['pdf','png']: fig.savefig(output/f'model_comparison.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    return data


def original_comparisons(data, args, output):
    plt = pf.plt; generated = []
    fig,ax = plt.subplots(figsize=(8,4.8))
    names = list(data); means = [np.mean([r['accuracy'] for r in data[n]['patient']])*100 for n in names]
    bars = ax.bar(range(len(names)),means); ax.bar_label(bars,fmt='%.2f',padding=4)
    ax.set(xticks=range(len(names)),xticklabels=[TITLES.get(n,n) for n in names],
           ylabel='Patient-level accuracy (%)',ylim=(0,105)); ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); pf.save(fig,output,3); generated.append(3)
    needed = ['vgg16_original','tgcvit_original']
    if all(n in data for n in needed):
        fig,ax = plt.subplots(figsize=(6.8,4.7))
        for j,name in enumerate(needed):
            sens = [np.mean([r['classes'][c]['sensitivity'] for r in data[name]['slice']])*100 for c in NAMES]
            bars = ax.bar(np.arange(3)+(j-.5)*.35,sens,.35,label=TITLES[name]); ax.bar_label(bars,fmt='%.1f',padding=3)
        ax.set(xticks=range(3),xticklabels=NAMES,ylabel='Slice class sensitivity (%)',ylim=(0,110))
        ax.legend(frameon=False,loc='lower right'); ax.grid(axis='y',alpha=.2)
        fig.tight_layout(); pf.save(fig,output,4); generated.append(4)
        if args.imagewise:
            rows = pf.read_csv(args.imagewise); fig,ax = plt.subplots(figsize=(6.8,4.9))
            for name in needed:
                block = [r for r in rows if r['model']==name]
                assert sorted(int(r['fold']) for r in block)==[1,2,3,4,5]
                a = np.array([float(r['accuracy']) for r in block]); assert np.isfinite(a).all() and ((0<=a)&(a<=1)).all()
                b = np.array([r['accuracy'] for r in data[name]['slice']])
                ax.errorbar([0,1],[a.mean()*100,b.mean()*100],yerr=[a.std(ddof=1)*100,b.std(ddof=1)*100],
                            marker='o',capsize=4,label=TITLES[name])
            ax.set(xticks=[0,1],xticklabels=['Image-wise','Patient-disjoint'],ylabel='Slice accuracy (%)',ylim=(0,105))
            ax.legend(frameon=False); ax.grid(axis='y',alpha=.2); fig.tight_layout(); pf.save(fig,output,2); generated.append(2)
    return generated


def infer_localization(records, args, output):
    """Post-training inference only; reuse best checkpoints, never refit."""
    import tensorflow as tf
    from original_models import build_model
    from spatial_metrics import spatial_metrics,THRESHOLDS
    hashes = json.loads(Path(__file__).with_name('figure_cache_hashes.json').read_text())
    for name,expected in hashes.items(): assert pf.sha(args.data/name)==expected, f'Cache mismatch: {name}'
    images = np.load(args.data/'images.npy',mmap_mode='r'); masks = np.load(args.data/'masks.npy',mmap_mode='r')
    paths = []
    for r in records:
        checkpoint = args.results/'tgcvit_original'/f"fold{r['fold']}"/'best.weights.h5'
        assert pf.sha(checkpoint)==r['checkpoint_sha256'], 'Checkpoint changed after the recorded evaluation.'
        paths.append(checkpoint)
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(42)
        tf.keras.mixed_precision.set_global_policy('float32'); model = build_model('guided'); model.load_weights(checkpoint)
        d = r['slice_predictions']; indices = np.array(d['dataset_index'],int); dice = []; iou = []; spatial = []; local = []
        for start in range(0,len(indices),8):
            idx = indices[start:start+8]; out = model(images[idx,...,None].astype(np.float32)/255,training=False)
            probs = out['classification'].numpy(); reference = np.asarray(d['probabilities'][start:start+len(idx)])
            np.testing.assert_allclose(probs,reference,atol=5e-4,rtol=0,
                                       err_msg='Checkpoint inference differs from this run; do not combine runs.')
            np.testing.assert_array_equal(probs.argmax(1),reference.argmax(1))
            attention = out['tumor_attention'].numpy()[...,0]
            assert np.isfinite(attention).all() and attention.min()>=0 and attention.max()<=1
            binary = attention>=.5; gt = masks[idx]>0; overlap = (binary & gt).sum((1,2))
            dice.extend(((2*overlap+1e-12)/(binary.sum((1,2))+gt.sum((1,2))+1e-12)).tolist())
            iou.extend(((overlap+1e-12)/((binary|gt).sum((1,2))+1e-12)).tolist())
            for j,index in enumerate(idx):
                for threshold in THRESHOLDS:
                    values = spatial_metrics(gt[j],attention[j]>=threshold)
                    item = dict(dataset_index=int(index),patient_id=str(d['patient_id'][start+j]),
                                label=int(d['truth'][start+j]),fold=r['fold'],threshold=threshold,
                                reference_area=int(gt[j].sum()),**values)
                    spatial.append(item)
                    if threshold==.5:local.append(item)
        # Sidecar only: leave training result.json and its resume identity intact.
        (output/f"fold{r['fold']}_localization.json").write_text(json.dumps({'dice':dice,'iou':iou,'rows':spatial,'checkpoint_sha256':pf.sha(checkpoint)}))
        r['slice_predictions']['dice'] = dice; r['slice_predictions']['iou'] = iou
        r['localization_slices'] = local; r['spatial_rows'] = spatial
        del model
    tf.keras.backend.clear_session()
    return paths


def overview(output):
    paths = sorted(output.glob('figure_*.png')) or [output/'model_comparison.png']
    if (output/'model_comparison.png').is_file() and len(paths)>1: paths.append(output/'model_comparison.png')
    if len(paths)==1:
        (output/'overview.png').write_bytes(paths[0].read_bytes())
        return
    plt = pf.plt; fig,axes = plt.subplots((len(paths)+1)//2,2,figsize=(12,4*((len(paths)+1)//2)),squeeze=False,layout='constrained')
    for ax,path in zip(axes.flat,paths): ax.imshow(plt.imread(path)); ax.set_title(path.stem); ax.axis('off')
    for ax in list(axes.flat)[len(paths):]: ax.axis('off')
    fig.savefig(output/'overview.png',dpi=150); plt.close(fig)


def run(args):
    runs,paths = load_runs(args)
    # Contemporary baseline reports also include completed original anchors
    # from the same cache and held-out partitions when they are available.
    reference = args.results.parent/'original_models'
    if args.kind=='baselines' and (reference/'protocol.json').is_file():
        own = json.loads((args.results/'protocol.json').read_text());ref = json.loads((reference/'protocol.json').read_text())
        for key in ['data_sha256','splits_sha256']:
            assert own[key]==ref[key],f'Original anchors differ in {key}'
        for name in ['tgcvit_original','vgg16_original']:
            files = sorted((reference/name).glob('fold*/result.json'))
            if len(files)!=5:continue
            records = [json.loads(p.read_text()) for p in files];prediction_rows(records)
            assert sorted(r['fold'] for r in records)==[1,2,3,4,5]
            assert len({r['identity'] for r in records})==1
            runs[name]=records;paths.extend(files)
        paths.append(reference/'protocol.json')
    if getattr(args,'candidate',None):
        from post_training_tables import load_candidate
        name,records,extra = load_candidate(args.results,args.candidate,args.candidate_name)
        assert name not in runs,'Candidate name already exists.'
        prediction_rows(records)
        # Match held-out patients, labels, indices and fold assignment, not only scores.
        reference = next(iter(runs.values()))
        def alignment(records):
            return {int(i):(str(pid),int(y),r['fold']) for r in records for i,pid,y in zip(
                r['slice_predictions']['dataset_index'],r['slice_predictions']['patient_id'],r['slice_predictions']['truth'])}
        assert alignment(reference)==alignment(records),'Candidate OOF partitions/labels differ.'
        runs[name]=records;paths.extend(extra)
    # Hashes select a separate plot folder if any input or plot code changes.
    sources = [Path(__file__),Path(pf.__file__),*[Path(__file__).with_name(n) for n in ['metrics.py','post_training_tables.py','spatial_metrics.py']]]
    paths += [args.results/'protocol.json',*sources]
    if args.imagewise: paths.append(args.imagewise)
    if args.attention:
        paths += sorted(args.attention.glob('fold*/attention.npz'))
    fingerprint = hashlib.sha256(json.dumps({str(p):pf.sha(p) for p in paths},sort_keys=True).encode()).hexdigest()
    output = args.results/'figures'/fingerprint[:12]
    if output.exists():
        attempt = 2
        while output.with_name(output.name+f'_run{attempt}').exists(): attempt += 1
        output = output.with_name(output.name+f'_run{attempt}')
    output.mkdir(parents=True)
    pf.plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    data = comparisons(runs,output)
    manifest = {'kind':args.kind,'source':'This completed training run only; no preset manuscript values.',
                'training_repeated':False,'generated':[],'additional_plots':['model_comparison','overview'],
                'unavailable':{},'inputs_sha256':{str(p):pf.sha(p) for p in paths}}
    if args.kind == 'original':
        manifest['generated'] = original_comparisons(data,args,output)
        if 2 not in manifest['generated']: manifest['unavailable']['2'] = 'Image-wise training results were not supplied; no fixed values substituted.'
        if 'tgcvit_original' in runs:
            if not all('dice' in r['slice_predictions'] for r in runs['tgcvit_original']) and args.data:
                for p in infer_localization(runs['tgcvit_original'],args,output): manifest['inputs_sha256'][str(p)] = pf.sha(p)
            rows = prediction_rows(runs['tgcvit_original'])
            manifest['discrimination'] = pf.discrimination(rows,output); manifest['generated'] += [5,6]
            if all('Attention_Dice' in r for r in rows):
                _,truth,means = aggregate(*pf.arrays(rows)); correct = means.argmax(1)==truth
                if correct.any() and (~correct).any():
                    manifest['localization_association'] = pf.localization_association(rows,output); manifest['generated'].append(8)
                else:
                    manifest['unavailable']['8'] = 'Correct-versus-incorrect patient comparison is undefined because one group is empty.'
                slice_correct = np.array([int(r['True_Label'])==int(r['Predicted_Label']) for r in rows])
                if args.data and slice_correct.any() and (~slice_correct).any():
                    # The checkpoints are this run's best weights, not the author's archived weights.
                    a = SimpleNamespace(data=args.data,attention=args.attention,
                                        checkpoints=args.results/'tgcvit_original',output=output,
                                        checkpoint_layout='training')
                    manifest['examples'],extra = pf.examples(rows,a); manifest['generated'].append(7)
                    for p in extra: manifest['inputs_sha256'][str(p)] = pf.sha(p)
                else: manifest['unavailable']['7'] = 'Exact cache and nonempty correct/incorrect slice groups are needed for the three-case layout.'
            else:
                for i in [7,8]: manifest['unavailable'][str(i)] = 'Supply this run\'s MRI cache for automatic best-checkpoint localization inference.'
            if all(name in runs for name in pf.MODEL_DIRS.values()):
                preds = {key:prediction_rows(runs[name]) for key,name in pf.MODEL_DIRS.items()}
                manifest['calibration'] = pf.calibration(preds,output); manifest['generated'].append(9)
            else: manifest['unavailable']['9'] = 'TG-CViTNet, VGG16 and direct-fusion completed runs are all needed.'
    if args.kind == 'lambda':
        selection = json.loads((args.results/'lambda_selection.json').read_text())
        manifest['selected_lambda'] = selection['selected_lambda']
        manifest['selection_rule'] = 'Existing validation-only selection; never changed using the plots.'
    overview(output)
    from post_training_tables import export_tables
    manifest['tables'] = export_tables(args,runs,output,manifest)
    manifest['output'] = str(output)
    (output/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.results/'LATEST_FIGURES.json').write_text(json.dumps({'output':str(output),'manifest':str(output/'figure_manifest.json')},indent=2))
    print('POST_TRAINING_FIGURES_COMPLETE',output,flush=True)
    print('Generated:',manifest['generated'],manifest['additional_plots'],'Unavailable:',manifest['unavailable'],flush=True)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['original','baselines','lambda','decoder','resnet'],required=True)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--attention',type=Path,help='Optional held-out maps from this same training run.')
    p.add_argument('--imagewise',type=Path,help='Optional actual image-wise fold CSV: model,fold,accuracy (0–1).')
    p.add_argument('--candidate',type=Path,help='Optional own-model folder with protocol.json and five fold result.json files.')
    p.add_argument('--candidate-name',default='custom_model')
    run(p.parse_args())
