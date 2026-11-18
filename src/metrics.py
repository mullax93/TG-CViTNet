"""Classification, probability diagnostics, and paired patient comparisons."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix,roc_auc_score

NAMES=('Meningioma','Glioma','Pituitary')

def ece(p,z):
    bins=np.minimum((p*10).astype(int),9)
    records=[]
    for i in range(10):
        keep=bins==i
        if keep.any():records.append({'lower':i/10,'upper':(i+1)/10,'n':int(keep.sum()),
                                      'probability':float(p[keep].mean()),'observed':float(z[keep].mean())})
    return {'ece':float(sum(r['n']*abs(r['probability']-r['observed']) for r in records)/len(p)),'bins':records}

def scores(y,p):
    y,p=np.asarray(y),np.asarray(p)
    assert p.shape==(len(y),3) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
    cm=confusion_matrix(y,p.argmax(1),labels=[0,1,2])
    tp=np.diag(cm);support=cm.sum(1);predicted=cm.sum(0)
    def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    sensitivity=div(tp,support);precision=div(tp,predicted)
    specificity=div(len(y)-support-predicted+tp,len(y)-support)
    f1=div(2*tp,support+predicted)
    auc=np.asarray([roc_auc_score(y==i,p[:,i]) if 0<(y==i).sum()<len(y) else np.nan for i in range(3)])
    onehot=np.eye(3)[y]
    return {'n':len(y),'correct':int(tp.sum()),'accuracy':float(tp.sum()/len(y)),
            'precision':float(precision.mean()),'sensitivity':float(sensitivity.mean()),
            'specificity':float(specificity.mean()),'macro_f1':float(f1.mean()),
            'macro_auc':float(auc.mean()),'confusion_matrix':cm.tolist(),
            'multiclass_brier':float(((p-onehot)**2).sum(1).mean()),
            'top_label_calibration':ece(p.max(1),p.argmax(1)==y),
            'classes':{name:{'support':int(support[i]),'precision':float(precision[i]),
                              'sensitivity':float(sensitivity[i]),'specificity':float(specificity[i]),
                              'f1':float(f1[i]),'auc':float(auc[i]),
                              'brier':float(((p[:,i]-onehot[:,i])**2).mean()),
                              'calibration':ece(p[:,i],y==i)} for i,name in enumerate(NAMES)}}

def aggregate(patients,y,p):
    ids,first,inverse,counts=np.unique(patients,return_index=True,return_inverse=True,return_counts=True)
    np.testing.assert_array_equal(y[first][inverse],y)
    means=np.zeros((len(ids),3));np.add.at(means,inverse,p)
    return ids,y[first],means/counts[:,None]

def paired(y,a,b):
    delta=(a.argmax(1)==y).astype(int)-(b.argmax(1)==y).astype(int)
    wins=int((delta>0).sum());losses=int((delta<0).sum())
    rng=np.random.default_rng(2027)
    ci=np.percentile(rng.choice(delta,(5000,len(delta))).mean(1),[2.5,97.5])
    return {'direction':'first model minus second model','delta_accuracy':float(delta.mean()),
            'percentile_95_ci':ci.tolist(),'bootstrap_samples':5000,'bootstrap_seed':2027,
            'first_only_correct':wins,'second_only_correct':losses,
            'mcnemar_exact_p':float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.}
