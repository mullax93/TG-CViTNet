"""Tables from completed runs: CSV, LaTeX, Markdown and coverage manifest.

Author: Mustafa Mulla
Date: 4 December 2026
No manuscript result values are supplied or substituted. Missing experiments
are explicitly identified; calculations never select models using test scores.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, spearmanr
from metrics import aggregate, scores, NAMES

MEASURES = ('accuracy','precision','sensitivity','specificity','macro_f1','macro_auc')


def latex(value):
    escapes = {'\\':r'\textbackslash{}','_':r'\_','%':r'\%','&':r'\&','#':r'\#',
               '{':r'\{','}':r'\}','$':r'\$','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
               '±':r'$\pm$','λ':r'$\lambda$','\n':' '}
    return ''.join(escapes.get(c,c) for c in str(value))


def write_table(output, name, rows):
    if not rows:return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (output/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    def fmt(x):
        if x is None:return '--'
        if isinstance(x,float):return f'{x:.6g}' if np.isfinite(x) else '--'
        return str(x)
    lines = [r'% Requires \usepackage{graphicx}',r'\begingroup\small',r'\setlength{\tabcolsep}{3pt}',
             r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+'l'*len(keys)+'}',r'\hline',' & '.join(map(latex,keys))+r' \\',r'\hline']
    lines += [' & '.join(latex(fmt(row.get(k))) for k in keys)+r' \\' for row in rows]
    lines += [r'\hline',r'\end{tabular}',r'}',r'\endgroup']
    (output/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    markdown = ['| '+' | '.join(keys)+' |','|'+'|'.join(['---']*len(keys))+'|']
    markdown += ['| '+' | '.join(fmt(row.get(k)).replace('|','/') for k in keys)+' |' for row in rows]
    (output/(name+'.md')).write_text('\n'.join(markdown)+'\n',encoding='utf-8')


def pooled(records, level):
    index = np.concatenate([np.asarray(r['slice_predictions']['dataset_index'],int) for r in records])
    pid = np.concatenate([np.asarray(r['slice_predictions']['patient_id']).astype(str) for r in records])
    y = np.concatenate([r['slice_predictions']['truth'] for r in records]).astype(int)
    p = np.concatenate([r['slice_predictions']['probabilities'] for r in records])
    order = np.argsort(index); index,pid,y,p = index[order],pid[order],y[order],p[order]
    assert len(set(index))==len(index)
    if level=='patient':return aggregate(pid,y,p)
    return index,y,p


def fold_metrics(records, level):
    result = []
    for r in records:
        d = r['slice_predictions'];y,p = np.array(d['truth']),np.array(d['probabilities'])
        if level=='patient':_,y,p = aggregate(np.array(d['patient_id']).astype(str),y,p)
        result.append(scores(y,p))
    return result


def mean_sd(values, scale=1, digits=4):
    values = np.asarray(values,float)
    return f'{values.mean()*scale:.{digits}f} ± {values.std(ddof=1)*scale:.{digits}f}'


def classification_rows(runs):
    long = []; compact = []; classes = []; calibration = []
    for name,records in runs.items():
        for level in ['slice','patient']:
            folds = fold_metrics(records,level); _,y,p = pooled(records,level); overall = scores(y,p)
            row = dict(model=name,level=level,folds=len(records))
            for metric in MEASURES:
                v = np.array([r[metric] for r in folds]);mean,sd = float(v.mean()),float(v.std(ddof=1))
                long.append(dict(model=name,level=level,metric=metric,mean=mean,sample_sd=sd,pooled=overall[metric]))
                scale = 1 if metric=='macro_auc' else 100
                row[metric] = f'{mean*scale:.4f} ± {sd*scale:.4f}'
            compact.append(row)
            for c in NAMES:
                for metric in ['precision','sensitivity','specificity','f1','auc']:
                    v = np.array([r['classes'][c][metric] for r in folds])
                    classes.append(dict(model=name,level=level,tumor_class=c,metric=metric,
                                        mean=float(v.mean()),sample_sd=float(v.std(ddof=1))))
            calibration.append(dict(model=name,level=level,scope='multiclass/top-label',n=overall['n'],
                                    brier=overall['multiclass_brier'],ece=overall['top_label_calibration']['ece']))
            for c in NAMES:
                d = overall['classes'][c]
                calibration.append(dict(model=name,level=level,scope=c+' one-vs-rest',n=overall['n'],brier=d['brier'],ece=d['calibration']['ece']))
    return long,compact,classes,calibration


def cm_metrics(cms):
    cms = np.asarray(cms,float);tp = np.diagonal(cms,axis1=-2,axis2=-1)
    support,predicted = cms.sum(-1),cms.sum(-2)
    def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    return {'accuracy':tp.sum(-1)/cms.sum((-2,-1)),
            'macro_f1':div(2*tp,support+predicted).mean(-1),
            'sensitivity':div(tp,support).mean(-1)}


def cm_blocks(y,a,b,groups,order=None):
    ids = list(dict.fromkeys(map(str,groups if order is None else order))); lookup = {v:i for i,v in enumerate(ids)}
    group = np.array([lookup[str(x)] for x in groups]); ca = np.zeros((len(ids),3,3)); cb = ca.copy()
    np.add.at(ca,(group,y,a),1);np.add.at(cb,(group,y,b),1)
    return ca,cb


def paired_statistics(first, second, first_name, second_name, n_boot=None):
    rows = []
    for level,seed in [('slice',2026),('patient',2027)]:
        ids,y,a = pooled(first,level);ids2,y2,b = pooled(second,level)
        np.testing.assert_array_equal(ids,ids2);np.testing.assert_array_equal(y,y2)
        pred_a,pred_b = a.argmax(1),b.argmax(1)
        if level=='slice':
            mapping = {int(i):str(pid) for r in first for i,pid in zip(r['slice_predictions']['dataset_index'],r['slice_predictions']['patient_id'])}
            groups = [mapping[int(i)] for i in ids]
        else:groups = ids
        # Preserve original fold order and within-fold patient order for seeded
        # resampling. Sorting only for pairing must not alter the RNG-to-patient map.
        order = [pid for r in sorted(first,key=lambda x:x['fold']) for pid in (
            r['slice_predictions']['patient_id'] if level=='slice' else np.unique(np.asarray(r['slice_predictions']['patient_id']).astype(str)))]
        ca,cb = cm_blocks(y,pred_a,pred_b,groups,order)
        samples = n_boot if n_boot is not None else (5000 if level=='slice' else 10000)
        rng = np.random.default_rng(seed)
        if level=='slice':counts = rng.multinomial(len(ca),np.ones(len(ca))/len(ca),size=samples)
        else:
            draws = rng.integers(0,len(ca),size=(samples,len(ca)))
            counts = np.array([np.bincount(row,minlength=len(ca)) for row in draws])
        ba,bb = cm_metrics(np.einsum('bp,pij->bij',counts,ca)),cm_metrics(np.einsum('bp,pij->bij',counts,cb))
        oa,ob = cm_metrics(ca.sum(0)),cm_metrics(cb.sum(0))
        wins = int(((pred_a==y)&(pred_b!=y)).sum());losses = int(((pred_b==y)&(pred_a!=y)).sum())
        exact_p = float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.
        for metric in ['accuracy','macro_f1','sensitivity']:
            delta = ba[metric]-bb[metric];ci = np.percentile(delta,[2.5,97.5])
            rows.append(dict(first=first_name,second=second_name,level=level,metric=metric,
                observed_difference_pp=float(100*(oa[metric]-ob[metric])),bootstrap_mean_pp=float(delta.mean()*100),
                ci_low_pp=float(ci[0]*100),ci_high_pp=float(ci[1]*100),bootstrap_samples=samples,seed=seed,
                sampling='paired patient clusters' if level=='slice' else 'paired patients',
                first_only_correct=wins if metric=='accuracy' else None,second_only_correct=losses if metric=='accuracy' else None,
                mcnemar_exact_p=exact_p if metric=='accuracy' else None,
                inference_scope='Exploratory; slice McNemar ignores within-patient correlation and is supplementary.'))
    return rows


def patient_localization(records):
    rows = []
    for r in records:
        d = r['slice_predictions'];lookup = {int(x['dataset_index']):x for x in r.get('localization_slices',[])}
        for i,index in enumerate(d['dataset_index']):
            local = lookup.get(int(index),{})
            dice = d.get('dice',[None]*len(d['truth']))[i] if 'dice' in d else local.get('dice')
            iou = d.get('iou',[None]*len(d['truth']))[i] if 'iou' in d else local.get('iou')
            if dice is not None:
                rows.append(dict(patient=str(d['patient_id'][i]),fold=r['fold'],label=d['truth'][i],
                                 index=int(index),dice=float(dice),iou=None if iou is None else float(iou),area=local.get('reference_area')))
    if not rows:return [],[]
    patients = []
    for pid in sorted({r['patient'] for r in rows}):
        block = [r for r in rows if r['patient']==pid]
        patients.append(dict(patient=pid,label=block[0]['label'],fold=block[0]['fold'],
                             **{k:float(np.mean([r[k] for r in block])) if all(r[k] is not None for r in block) else None for k in ['dice','iou','area']}))
    return rows,patients


def localization_tables(records, data_path, output):
    rows,patients = patient_localization(records)
    if not rows:return False
    # Mask area is a descriptive resized pixel-area measure, not physical volume.
    if data_path:
        hashes = json.loads(Path(__file__).with_name('figure_cache_hashes.json').read_text())
        mask_path = data_path/'masks.npy'
        assert hashlib.sha256(mask_path.read_bytes()).hexdigest()==hashes['masks.npy']
        masks = np.load(mask_path,mmap_mode='r')
        for p in patients:
            indices = [r['index'] for r in rows if r['patient']==p['patient']]
            p['area'] = float(np.mean(np.count_nonzero(masks[indices],axis=(1,2))))
    def summarize(block,group):
        out = dict(group=group,patients=len(block))
        for k in ['dice','iou']:
            v = np.array([r[k] for r in block if r[k] is not None])
            out[k+'_mean'] = float(v.mean()) if len(v) else None
            out[k+'_sample_sd'] = float(v.std(ddof=1)) if len(v)>1 else None
        return out
    strata = [summarize([r for r in patients if r['label']==c],name) for c,name in enumerate(NAMES)]
    if all(r['area'] is not None for r in patients):
        # Original analysis: patient mean-area quantiles; ties stay together.
        area = np.array([r['area'] for r in patients]);cutoffs = np.quantile(area,[1/3,2/3])
        group = np.searchsorted(cutoffs,area,side='right')
        for i,name in enumerate(['Small mean mask area','Middle mean mask area','Large mean mask area']):
            strata.append(summarize([r for j,r in enumerate(patients) if group[j]==i],name))
    write_table(output,'localization_strata_numeric',strata)
    write_table(output,'table09_localization_strata',[dict(group=r['group'],patients=r['patients'],
        dice=f"{r['dice_mean']:.4f} ± {r['dice_sample_sd']:.4f}" if r['dice_mean'] is not None else None,
        iou=f"{r['iou_mean']:.4f} ± {r['iou_sample_sd']:.4f}" if r['iou_mean'] is not None else None) for r in strata])
    ids,y,p = pooled(records,'patient');correct = dict(zip(ids,p.argmax(1)==y))
    association = []
    for value,name in [(True,'Correct patients'),(False,'Incorrect patients')]:
        block = [r for r in patients if correct[r['patient']]==value]
        row = summarize(block,name);row['dice_median'] = float(np.median([r['dice'] for r in block])) if block else None;association.append(row)
    if all(r['area'] is not None for r in patients):
        for metric in ['dice','iou']:
            if all(r[metric] is not None for r in patients):
                rho,pvalue = spearmanr([r['area'] for r in patients],[r[metric] for r in patients])
                association.append(dict(group='Patient mean mask area versus '+metric,spearman_rho=float(rho) if np.isfinite(rho) else None,
                                        spearman_p=float(pvalue) if np.isfinite(pvalue) else None))
    for metric in ['dice','iou']:
        means = [np.mean([r[metric] for r in rows if r['fold']==f]) for f in range(1,6)] if all(r[metric] is not None for r in rows) else []
        if means:association.append(dict(group='Slice-averaged fold '+metric,mean=float(np.mean(means)),sample_sd=float(np.std(means,ddof=1))))
    write_table(output,'table06_localization_association',association)
    threshold_rows = [x for r in records for x in r.get('spatial_rows',[])]
    if threshold_rows:threshold_tables(threshold_rows,output)
    return True



def threshold_tables(threshold_rows,output):
    summary = [];classes = []
    for threshold in sorted({r['threshold'] for r in threshold_rows}):
        block = [r for r in threshold_rows if r['threshold']==threshold];pr = []
        for pid in sorted({r['patient_id'] for r in block}):
            b = [r for r in block if r['patient_id']==pid]
            pr.append(dict(label=b[0]['label'],**{k:float(np.mean([r[k] for r in b])) for k in ['dice','iou','precision','sensitivity','hd95_pixels','assd_pixels']}))
        def describe(items):
            return {k+suffix:float(func([r[k] for r in items])) for k in ['dice','iou','precision','sensitivity','hd95_pixels','assd_pixels']
                    for suffix,func in [('_mean',np.mean),('_sample_sd',lambda x:np.std(x,ddof=1))]}
        summary.append(dict(threshold=threshold,patients=len(pr),empty_slices=sum(r['empty_prediction'] for r in block),**describe(pr)))
        if threshold==.5:
            for c,name in enumerate(NAMES):
                items = [r for r in pr if r['label']==c];sr = [r for r in block if r['label']==c]
                classes.append(dict(tumor_class=name,patients=len(items),slices=len(sr),empty_slices=sum(r['empty_prediction'] for r in sr),**describe(items)))
    write_table(output,'threshold_localization_numeric',summary);write_table(output,'class_localization_numeric',classes)
    def compact(row):
        result = {k:v for k,v in row.items() if not k.endswith('_mean') and not k.endswith('_sample_sd')}
        for key in ['dice','iou','precision','sensitivity','hd95_pixels','assd_pixels']:
            scale = 100 if key in ['precision','sensitivity'] else 1
            result[key+('_percent' if scale==100 else '')] = f"{row[key+'_mean']*scale:.4f} ± {row[key+'_sample_sd']*scale:.4f}"
        return result
    write_table(output,'table14_threshold_localization',[compact(r) for r in summary])
    write_table(output,'table15_class_localization',[compact(r) for r in classes])


def export_tables(args, runs, output, figure_manifest):
    output = output/'tables';output.mkdir(exist_ok=True)
    protocol = json.loads((args.results/'protocol.json').read_text())
    (output/'run_configuration.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    compact_keys = ['experiment','requested_models','max_epochs','batch_size','batch','optimizer','initial_lr','lr',
                    'early_stopping','early_stopping_patience','scheduler','model_seeds','fold_seeds','initialization','input','evaluation','lambda_tumor']
    write_table(output,'table01_run_configuration',[dict(setting=k,value=json.dumps(protocol[k],ensure_ascii=False)) for k in compact_keys if k in protocol])
    long,compact,classes,calibration = classification_rows(runs)
    write_table(output,'classification_numeric',long);write_table(output,'class_specific_numeric',classes)
    write_table(output,'table08_calibration',calibration)
    write_table(output,'table11_patient_classification',[r for r in compact if r['level']=='patient'])
    write_table(output,'table12_slice_classification',[r for r in compact if r['level']=='slice'])
    paired = []
    if 'tgcvit_original' in runs:
        for name in runs:
            if name!='tgcvit_original':paired += paired_statistics(runs['tgcvit_original'],runs[name],'tgcvit_original',name)
    elif 'guided' in runs and 'auxiliary' in runs:paired = paired_statistics(runs['guided'],runs['auxiliary'],'guided','auxiliary')
    for level in ['slice','patient']:
        family = sorted([r for r in paired if r['level']==level and r['metric']=='accuracy'],key=lambda r:r['mcnemar_exact_p'])
        running = 0.
        for i,row in enumerate(family):
            running = max(running,min(1.,(len(family)-i)*row['mcnemar_exact_p']))
            row['mcnemar_holm_p'] = running
    write_table(output,'paired_statistics_numeric',paired)
    write_table(output,'table05_paired_statistics',[dict(first=r['first'],second=r['second'],level=r['level'],metric=r['metric'],
        observed_pp=f"{r['observed_difference_pp']:+.4f}",bootstrap_mean_pp=f"{r['bootstrap_mean_pp']:+.4f}",
        ci95_pp=f"[{r['ci_low_pp']:.4f}, {r['ci_high_pp']:.4f}]",mcnemar_exact_p=r.get('mcnemar_exact_p'),
        mcnemar_holm_p=r.get('mcnemar_holm_p')) for r in paired])
    special = {'original':'table03_original_classification','lambda':'table10_lambda_classification','decoder':'table16_decoder_classification'}
    if args.kind in special:write_table(output,special[args.kind],compact)
    if args.kind=='original':
        ablation = []
        for name,records in runs.items():
            sl,pa = fold_metrics(records,'slice'),fold_metrics(records,'patient')
            ablation.append(dict(model=name,slice_accuracy_percent=float(np.mean([r['accuracy'] for r in sl])*100),
                slice_macro_f1_percent=float(np.mean([r['macro_f1'] for r in sl])*100),
                slice_macro_auc=float(np.mean([r['macro_auc'] for r in sl])),
                meningioma_sensitivity_percent=float(np.mean([r['classes']['Meningioma']['sensitivity'] for r in sl])*100),
                patient_accuracy_percent=float(np.mean([r['accuracy'] for r in pa])*100)))
        write_table(output,'table04_available_ablations',ablation)
        if all(n in runs for n in ['tgcvit_original','vgg16_original']):
            table = []
            def compare(metric,level,cls=None):
                first,second = fold_metrics(runs['vgg16_original'],level),fold_metrics(runs['tgcvit_original'],level)
                a = [r['classes'][cls][metric] if cls else r[metric] for r in first]
                b = [r['classes'][cls][metric] if cls else r[metric] for r in second]
                scale = 1 if metric=='macro_auc' else 100
                table.append(dict(metric=level+' '+(cls+' ' if cls else '')+metric,
                    vgg16=mean_sd(a,scale),tgcvit=mean_sd(b,scale),difference=float((np.mean(b)-np.mean(a))*scale),
                    units='AUC' if scale==1 else 'percent / percentage-point difference'))
            for metric in MEASURES:compare(metric,'slice')
            for cls in NAMES:compare('sensitivity','slice',cls)
            for metric in ['accuracy','macro_f1']:compare(metric,'patient')
            write_table(output,'table03_original_comparison',table)
    local = [];local_available = False
    for name,records in runs.items():
        rows,pr = patient_localization(records)
        if rows:
            for metric in ['dice','iou']:
                if all(r[metric] is not None for r in rows):
                    values = [np.mean([r[metric] for r in rows if r['fold']==f]) for f in range(1,6)]
                    local.append(dict(model=name,metric=metric,mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1))))
        if name=='tgcvit_original':local_available = localization_tables(records,args.data,output)
    write_table(output,'localization_fold_metrics',local)
    local_compact = []
    for name in runs:
        row = dict(model=name)
        for r in local:
            if r['model']==name:row[r['metric']] = f"{r['mean']:.4f} ± {r['sample_sd']:.4f}"
        if len(row)>1:local_compact.append(row)
    if args.kind=='decoder':write_table(output,'table16_decoder_localization',local_compact)
    if 'localization_association' in figure_manifest:
        write_table(output,'table06_dice_bootstrap',[figure_manifest['localization_association']])
    if args.kind=='lambda':
        selection = json.loads((args.results/'lambda_selection.json').read_text())
        write_table(output,'table10_validation_selection',[dict(**r,selected=r['lambda']==selection['selected_lambda']) for r in selection['ranking']])
        lookup = {f"lambda_{r['lambda']:.2f}":r for r in selection['ranking']}
        write_table(output,'table10_localization_and_selection',[dict(**r,
            validation_patient_macro_f1_percent=lookup[r['model']]['mean_validation_patient_macro_f1']*100,
            selected=lookup[r['model']]['lambda']==selection['selected_lambda']) for r in local_compact])
    imagewise = getattr(args,'imagewise',None)
    if imagewise:
        with imagewise.open(newline='',encoding='utf-8-sig') as f:raw = list(csv.DictReader(f))
        image_rows = []
        for name in sorted({r['model'] for r in raw}):
            block = [r for r in raw if r['model']==name]
            assert sorted(int(r['fold']) for r in block)==[1,2,3,4,5]
            for metric in MEASURES:
                if all(r.get(metric) not in [None,''] for r in block):
                    v = np.array([float(r[metric]) for r in block]);assert np.isfinite(v).all() and ((0<=v)&(v<=1)).all()
                    image_rows.append(dict(model=name,metric=metric,mean=float(v.mean()),sample_sd=float(v.std(ddof=1))))
        write_table(output,'table02_available_imagewise_metrics',image_rows)
    coverage = dict(source='Own completed run; no published result values',kind=args.kind,generated=sorted(p.stem for p in output.glob('*.csv')),
        units='Numeric classification CSVs are fractions. Compact classification tables use percent except AUC. Spatial distances are pixels; no physical spacing is assumed.',
        statistics='Original analysis-code settings: 5,000 patient-cluster replicates (seed 2026), 10,000 patient replicates (seed 2027). Observed difference and bootstrap mean are separate. Exact and Holm-adjusted McNemar p-values are separately labeled; no statistical superiority claim.',
        missing={'table02':'Requires a separate image-wise experiment with all fold metrics; not inferred from patient-disjoint training.',
                 'table07':'Literature comparison requires source attribution and is not an output of model training.',
                 'table13':'Use Notebook07 to measure resources on the same GPU; training runtime is not inference latency.'})
    if args.kind=='original':coverage['scope_note']='Table04 includes only supplied trained architectures; historical cross-attention scores are never substituted.'
    if imagewise:
        present = {r['metric'] for r in image_rows}
        coverage['missing']['table02'] = 'Only supplied image-wise metrics are exported; missing columns: '+', '.join(k for k in MEASURES if k not in present)
        if set(MEASURES)<=present:coverage['missing'].pop('table02')
    resource_report = args.results.parent/'resource_profile'/'tables'/'table13_resources.csv'
    if resource_report.is_file():
        coverage['external_tables'] = {'table13':str(resource_report)}
        coverage['missing'].pop('table13',None)
    if not local_available and args.kind=='original':coverage['missing']['table06_09_14_15']='Needs same-run localization outputs and exact MRI cache.'
    elif args.kind=='original' and 'tgcvit_original' in runs:
        spatial_available = any(r.get('spatial_rows') for r in runs['tgcvit_original'])
        if not spatial_available:coverage['missing']['table14_15']='No threshold/boundary rows were supplied; rerun postprocessing with this run\'s cache and checkpoints.'
    coverage['tables'] = {str(n):'not part of this experiment; see generated files and missing-input notes' for n in range(1,17)}
    for n in [1,8,11,12]:coverage['tables'][str(n)]='generated from this run'
    if args.kind=='original':
        for n in [3,4]:coverage['tables'][str(n)]='generated for available models'
        if not {'cross_attention','guided_cross_attention'}<=set(runs):coverage['tables']['4']='partial: historical cross-attention fits not supplied'
        for n in [6,9]:coverage['tables'][str(n)]='generated for available localization fields' if local_available else 'missing localization inputs'
        for n,stem in [(14,'table14_threshold_localization'),(15,'table15_class_localization')]:
            coverage['tables'][str(n)]='generated' if (output/(stem+'.csv')).is_file() else 'missing threshold/boundary outputs'
    if paired:coverage['tables']['5']='generated; bootstrap settings recorded in numeric CSV'
    if imagewise:coverage['tables']['2']='generated for supplied image-wise metrics only'
    if args.kind=='lambda':coverage['tables']['10']='generated with validation-only selection and available localization'
    if args.kind=='decoder':coverage['tables']['16']='generated with available localization'
    coverage['tables']['7']='literature/source table, not a training result'
    coverage['tables']['13']='external measured report linked' if resource_report.is_file() else 'run Notebook07 resource measurements'
    (output/'table_manifest.json').write_text(json.dumps(coverage,indent=2))
    index = '# Tables from this run\n\n'+coverage['units']+'\n\n'+coverage['statistics']+'\n\n'
    for p in sorted(output.glob('*.md')): index += '## '+p.stem+'\n\n'+p.read_text(encoding='utf-8')+'\n\n'
    (output/'ALL_TABLES.md').write_text(index,encoding='utf-8')
    print('POST_TRAINING_TABLES_COMPLETE',output,flush=True)
    return coverage


def resource_tables(folder):
    """Export measured architecture resources, preserving unavailable counts."""
    output = folder/'tables';output.mkdir(exist_ok=True);rows = []
    for path in sorted(folder.glob('*.json')):
        d = json.loads(path.read_text())
        if 'parameters_total' not in d or 'batch_1' not in d:continue
        flops = d.get('gflops_estimate_batch1');scope = d.get('flops_scope','')
        if d['model']=='convnext_tiny':
            audit = folder/'convnext_operation_audit.json'
            if audit.is_file():
                g = json.loads(audit.read_text()).get('equivalent_exposed_graph',{})
                assert g.get('parameters_identical') and g.get('covers_core_operation_floor')
                flops = g['gflops'];scope = 'Computation-equivalent graph for FLOPs; original graph for latency.'
        rows.append(dict(model=d['model'],parameters=d['parameters_total'],gflops=flops,
                         latency_ms_batch1=d['batch_1']['latency_ms_median'],
                         gpu=d['environment'].get('gpu'),precision=d['environment'].get('precision'),flops_scope=scope))
    assert rows,'No completed resource measurements.'
    assert len({(r['gpu'],r['precision']) for r in rows})==1,'Do not combine hardware/precision environments in a resource ranking.'
    write_table(output,'table13_resources',rows)
    return output


def load_candidate(reference, folder, name):
    """Import own-model predictions only after matching data and split identity."""
    assert name and name not in ['tgcvit_original','vgg16_original','vit_original','direct_fusion']
    own = json.loads((folder/'protocol.json').read_text());ref = json.loads((reference/'protocol.json').read_text())
    for key in ['data_sha256','splits_sha256']:
        assert key in own and key in ref and own[key]==ref[key], f'Candidate differs in {key}'
    paths = sorted(folder.glob('fold*/result.json'));records = [json.loads(p.read_text()) for p in paths]
    assert sorted(r['fold'] for r in records)==[1,2,3,4,5]
    assert len({r['identity'] for r in records})==1 and not own.get('smoke',False)
    assert all('smoke' not in r.get('scope','').lower() for r in records)
    return name,records,[folder/'protocol.json',*paths]


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Export calibration, threshold or resource tables after their analysis notebook.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--resources',type=Path)
    source.add_argument('--localization',type=Path)
    source.add_argument('--calibration',type=Path)
    a = parser.parse_args()
    if a.resources:print(resource_tables(a.resources))
    elif a.localization:
        output = a.localization/'tables';output.mkdir(exist_ok=True)
        with (a.localization/'slice_metrics.csv').open(encoding='utf-8-sig',newline='') as f:raw = list(csv.DictReader(f))
        rows = [{k:(v if k=='patient_id' else int(v) if k in ['label','fold','dataset_index','empty_prediction'] else float(v)) for k,v in r.items()} for r in raw]
        assert len(rows)==3064*5 and len({(r['dataset_index'],r['threshold']) for r in rows})==len(rows)
        threshold_tables(rows,output);print(output)
    else:
        d = json.loads(a.calibration.read_text());rows = []
        for name,r in d['models'].items():
            rows.append(dict(model=name,scope='multiclass/top-label',n=r['n'],brier=r['multiclass_brier'],ece=r['top_label_calibration']['ece']))
            for name_class,c in r['classes'].items():rows.append(dict(model=name,scope=name_class+' one-vs-rest',n=r['n'],brier=c['brier'],ece=c['calibration']['ece']))
        output = a.calibration.parent/'tables';output.mkdir(exist_ok=True);write_table(output,'table08_calibration',rows);print(output)
