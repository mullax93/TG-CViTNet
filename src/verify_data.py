"""Validate the original cache and freeze patient-disjoint evaluation boundaries.

Author: Mustafa Mulla
Prepared: 2026-11-18
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def verify(directory,splits):
    spec=json.loads(splits.read_text())
    for name,expected in spec['data_sha256'].items():
        with (directory/name).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected:raise ValueError(f'{name}: original cache identity/order differs; do not use the frozen indices with a different cache.')
    images=np.load(directory/'images.npy',mmap_mode='r');masks=np.load(directory/'masks.npy',mmap_mode='r')
    y=np.load(directory/'labels.npy').astype(int)-1;patients=np.load(directory/'patient_ids.npy').astype(str)
    assert images.shape==masks.shape==(3064,224,224) and images.dtype==masks.dtype==np.uint8
    assert set(y)=={0,1,2} and len(np.unique(patients))==233
    assert set(np.unique(masks))<={0,1},'Masks must be binary.'
    tests=[];counts=[]
    for fold in spec['folds']:
        parts=[np.asarray(fold[k],int) for k in ('train','validation','test')]
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(3064))
        sets=[set(patients[i]) for i in parts]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        for indices in parts:assert set(y[indices])=={0,1,2}
        tests.extend(parts[2].tolist());counts.append(dict(fold=fold['fold'],seed=fold['seed'],slices=[len(i) for i in parts],patients=[len(i) for i in sets]))
    np.testing.assert_array_equal(np.sort(tests),np.arange(3064))
    return dict(valid=True,total_slices=3064,total_patients=233,classes=['Meningioma','Glioma','Pituitary'],folds=counts)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--splits',type=Path,default=Path(__file__).with_name('original_protocol_splits.json'));p.add_argument('--output',type=Path)
    a=p.parse_args();result=verify(a.data,a.splits);print(json.dumps(result,indent=2))
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
