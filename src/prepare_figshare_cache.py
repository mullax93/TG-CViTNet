"""Prepare the exact frozen cache from the original Figshare MAT files.

Author: Mustafa Mulla
Date: 4 December 2026
Implements the archived loader: MATLAB transpose, float32 min-max stretch,
uint8 before cubic image resizing, nearest-neighbor binary masks, numeric
filename ordering. Hash validation rejects a different source or ordering.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import cv2
import h5py
import numpy as np
from verify_data import verify

NAMES = ['Meningioma','Glioma','Pituitary']


def index_of(name):
    p = Path(name)
    return int(p.stem) if p.suffix.lower()=='.mat' and p.stem.isdigit() else None


def prepare(source, output, splits):
    assert source.is_dir(), 'Provide a directory of numeric MAT files or the original four data ZIPs.'
    mat = {}
    for path in source.rglob('*.mat'):
        idx = index_of(path.name)
        if idx is not None:
            assert idx not in mat, f'Duplicate MAT number: {idx}'
            mat[idx] = path
    entries = {}; archives = []
    try:
        if sorted(mat)==list(range(1,3065)):entries = {i:('mat',p,None) for i,p in mat.items()}
        else:
            for path in sorted(source.rglob('brainTumorDataPublic*.zip')):
                z = zipfile.ZipFile(path);archives.append(z)
                for name in z.namelist():
                    idx = index_of(name)
                    if idx is not None:
                        assert idx not in entries, f'Duplicate ZIP MAT number: {idx}'
                        entries[idx] = ('zip',z,name)
        assert sorted(entries)==list(range(1,3065)), 'Expected original 1.mat through 3064.mat exactly once.'
        output.mkdir(parents=True,exist_ok=True)
        expected = json.loads(splits.read_text())['data_sha256']
        for name,value in expected.items():
            if (output/name).is_file():
                with (output/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==value,f'Unexpected cache file: {output/name}; choose a new cache directory.'
        if all((output/name).is_file() for name in expected):return verify(output,splits)
        images = np.empty((3064,224,224),np.uint8);masks = np.empty_like(images)
        labels = np.empty(3064,np.int8);patients = np.empty(3064,dtype='<U9');metadata = []
        for number in range(1,3065):
            kind,container,name = entries[number]
            content = container.read(name) if kind=='zip' else container.read_bytes()
            with h5py.File(io.BytesIO(content),'r') as f:
                d = f['cjdata'];label = int(d['label'][0,0])
                pid = ''.join(chr(int(v)) for v in np.asarray(d['PID']).ravel() if int(v)>0).strip()
                image = np.asarray(d['image']).T.astype(np.float32)
                mask = (np.asarray(d['tumorMask']).T>0).astype(np.uint8)
            assert label in [1,2,3] and 0<len(pid)<=9 and image.ndim==2 and mask.shape==image.shape
            low,high = image.min(),image.max()
            if high-low<1e-8:image = np.zeros_like(image,dtype=np.uint8)
            else:image = np.clip((image-low)/(high-low)*255.,0,255).astype(np.uint8)
            i = number-1
            images[i] = cv2.resize(image,(224,224),interpolation=cv2.INTER_CUBIC)
            masks[i] = cv2.resize(mask,(224,224),interpolation=cv2.INTER_NEAREST)
            labels[i],patients[i] = label,pid
            metadata.append([i,f'{number}.mat',pid,label,NAMES[label-1]])
            if number%250==0:print('PREPARED',number,3064,flush=True)
        for name,value in [('images',images),('masks',masks),('labels',labels),('patient_ids',patients)]:
            with (output/(name+'.npy.pending')).open('wb') as f:np.save(f,value,allow_pickle=False)
        with (output/'metadata.csv.pending').open('w',encoding='utf-8',newline='') as f:
            writer = csv.writer(f,lineterminator='\r\n');writer.writerow(['index','filename','patient_id','label','class_name']);writer.writerows(metadata)
        for name,value in expected.items():
            with (output/(name+'.pending')).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==value,f'Prepared {name} differs from the original cache. Keep the pinned Colab/Linux preprocessing environment.'
        for name in expected:(output/(name+'.pending')).replace(output/name)
        report = verify(output,splits)
        print('EXACT_ORIGINAL_CACHE_HASHES_VERIFIED',json.dumps(report),flush=True)
        return report
    finally:
        for z in archives:z.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--splits',type=Path,default=Path(__file__).with_name('original_protocol_splits.json'))
    a = p.parse_args();prepare(a.source,a.output,a.splits)
