"""Patient-level probability diagnostics and paired accuracy for completed fits.

Author: Mustafa Mulla
Prepared: 2026-11-18

Uses all five completed test folds. Slice probabilities are averaged per patient
before classification, calibration or paired resampling. No model is refitted.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from metrics import aggregate,scores,paired,NAMES

def read_predictions(folder):
    paths=sorted(folder.glob('fold*/result.json'))
    if len(paths)!=5:raise ValueError(f'{folder.name}: all five completed folds are required')
    records=[json.loads(p.read_text()) for p in paths]
    assert sorted(r['fold'] for r in records)==[1,2,3,4,5]
    ids=[];labels=[];prob=[]
    for r in records:
        d=r['slice_predictions'];pids,y,means=aggregate(np.asarray(d['patient_id']),np.asarray(d['truth']),np.asarray(d['probabilities']))
        ids.extend(pids);labels.extend(y);prob.extend(means)
    ids=np.asarray(ids);order=np.argsort(ids)
    assert len(ids)==len(np.unique(ids))==233
    return ids[order],np.asarray(labels)[order],np.asarray(prob)[order]

def run(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.output.mkdir(parents=True,exist_ok=True)
    predictions={name:read_predictions(a.results/name) for name in a.models}
    report={'scope':'Patient-level diagnostics on the existing development cohort; no external calibration claim.','models':{},'paired_accuracy':{}}
    fig,axes=plt.subplots(1,4,figsize=(16,4),constrained_layout=True)
    for name,(ids,y,p) in predictions.items():
        r=scores(y,p);report['models'][name]=r
        bins=r['top_label_calibration']['bins'];axes[0].plot([b['probability'] for b in bins],[b['observed'] for b in bins],'-o',label=name)
    if a.reference not in predictions:raise ValueError('The reference must appear in --models')
    ids,y,p=predictions[a.reference]
    for c,name in enumerate(NAMES):
        bins=report['models'][a.reference]['classes'][name]['calibration']['bins']
        axes[c+1].plot([b['probability'] for b in bins],[b['observed'] for b in bins],'-o')
        for b in bins:axes[c+1].annotate(str(b['n']),(b['probability'],b['observed']),xytext=(3,4),textcoords='offset points',fontsize=8)
        axes[c+1].set_title(name+' (one-vs-rest)')
    axes[0].set_title('Top-label reliability');axes[0].legend(fontsize=7)
    for ax in axes:ax.plot([0,1],[0,1],'k--',linewidth=1);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed frequency')
    fig.savefig(a.output/'patient_reliability.pdf');fig.savefig(a.output/'patient_reliability.png',dpi=250);plt.close(fig)
    for name,(other_ids,other_y,other_p) in predictions.items():
        if name==a.reference:continue
        np.testing.assert_array_equal(ids,other_ids);np.testing.assert_array_equal(y,other_y)
        report['paired_accuracy'][name]=paired(y,p,other_p)
    # Apply Holm only to the comparison family actually requested in this run.
    ordered=sorted(report['paired_accuracy'],key=lambda n:report['paired_accuracy'][n]['mcnemar_exact_p']);running=0.
    for i,name in enumerate(ordered):
        row=report['paired_accuracy'][name];running=max(running,min(1.,(len(ordered)-i)*row['mcnemar_exact_p']));row['holm_p']=running
    (a.output/'probability_and_paired_summary.json').write_text(json.dumps(report,indent=2))
    with (a.output/'patient_probability_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['model','n','accuracy','macro_f1','macro_auc','multiclass_brier','top_label_ece']);w.writeheader()
        for name,r in report['models'].items():w.writerow(dict(model=name,**{k:r[k] for k in ['n','accuracy','macro_f1','macro_auc','multiclass_brier']},top_label_ece=r['top_label_calibration']['ece']))
    print('Completed patient-level calibration and paired analysis:',a.output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--models',nargs='+',default=['tgcvit_original','direct_fusion','vgg16_original']);p.add_argument('--reference',default='tgcvit_original');run(p.parse_args())
