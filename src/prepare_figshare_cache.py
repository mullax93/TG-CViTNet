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
import os
import platform
import sys
from pathlib import Path
import zipfile
# Pin the IPP dispatch path before importing/initializing OpenCV. AVX-512
# changes five border pixels on the verified Colab T4 host with this same wheel.
os.environ['OPENCV_IPP'] = 'avx2'
import cv2
import h5py
import numpy as np
from verify_data import verify

NAMES = ['Meningioma','Glioma','Pituitary']


# Fixture contains procedural pixels only, never MRI or patient data.
RESIZE_PROBE_SHA256 = '1551eeb6aee8bafe3005170d5c06940feb13dd4abbf34637409f90b7e69199c3'
PREPROCESSING_VERSIONS = {'numpy': '2.0.2', 'opencv': '4.11.0', 'h5py': '3.14.0'}


def preprocessing_environment():
    ipp = getattr(cv2, 'ipp', None)
    return dict(python=sys.version.split()[0], executable=sys.executable,
                platform=platform.platform(), machine=platform.machine(),
                versions=dict(numpy=np.__version__, opencv=cv2.__version__, h5py=h5py.__version__),
                module_paths=dict(numpy=np.__file__, opencv=cv2.__file__, h5py=h5py.__file__),
                optimized=cv2.useOptimized(), ipp=bool(ipp and ipp.useIPP()),
                ipp_version=ipp.getIppVersion() if ipp else None, required_ipp_dispatch='avx2',
                ipp_not_exact=bool(ipp and ipp.useIPP_NotExact()), cpu=cv2.getCPUFeaturesLine(),
                opencv_build_sha256=hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
                environment={k:os.environ[k] for k in ['OPENCV_IPP','OPENCV_CPU_DISABLE','NPY_DISABLE_CPU_FEATURES'] if k in os.environ})


def configure_preprocessing():
    before = preprocessing_environment()
    if before['versions'] != PREPROCESSING_VERSIONS:
        print('PREPROCESSING_ENVIRONMENT', json.dumps(before), flush=True)
        raise RuntimeError('Preprocessing package versions differ from the frozen release. '
                           'Rerun notebook setup cells 2 and 3 in a fresh runtime, or install requirements.txt '
                           'in a fresh local Python 3.12 environment. Existing verified cache files remain valid.')
    if 'AVX2' not in (before['ipp_version'] or '').upper():
        print('PREPROCESSING_ENVIRONMENT', json.dumps(before), flush=True)
        raise RuntimeError('Frozen preprocessing requires the IPP AVX2 dispatch path. '
                           'OpenCV was initialized earlier with a different CPU path, or AVX2 is unavailable. '
                           'Run preparation in a fresh process with OPENCV_IPP=avx2 set before importing cv2.')
    cv2.setUseOptimized(True)
    if hasattr(cv2, 'ipp'):
        cv2.ipp.setUseIPP(True)
        cv2.ipp.setUseIPP_NotExact(False)
    x = np.arange(512*512, dtype=np.uint32).reshape(512,512)
    fixture = ((x*73+(x//512)*19+(x//13)%251)%256).astype(np.uint8)
    actual = hashlib.sha256(cv2.resize(fixture,(224,224),interpolation=cv2.INTER_CUBIC).tobytes()).hexdigest()
    report = preprocessing_environment()
    report.update(initial_optimized=before['optimized'], initial_ipp=before['ipp'],
                  resize_probe_sha256=actual, resize_probe_expected_sha256=RESIZE_PROBE_SHA256)
    print('PREPROCESSING_ENVIRONMENT', json.dumps(report), flush=True)
    if actual != RESIZE_PROBE_SHA256:
        raise RuntimeError('OpenCV resize backend differs from the frozen release even with pinned versions. '
                           'Use the official OpenCV 4.11.0.86 wheel on an x86-64 Colab/Linux/Windows runtime '
                           'with Intel IPP available. Diagnostics above identify the backend; cache checks remain enabled.')
    return report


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
        environment = configure_preprocessing()
        (output/'preprocessing_environment.json').write_text(json.dumps(environment,indent=2)+'\n')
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
        actual_hashes = {}
        for name in expected:
            with (output/(name+'.pending')).open('rb') as f:actual_hashes[name] = hashlib.file_digest(f,'sha256').hexdigest()
        mismatches = {name:dict(expected=expected[name],actual=actual_hashes[name])
                      for name in expected if actual_hashes[name]!=expected[name]}
        diagnostic = dict(environment=environment,expected_sha256=expected,actual_sha256=actual_hashes,mismatches=mismatches)
        (output/'preprocessing_diagnostics.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
        if mismatches:
            print('PREPROCESSING_HASH_MISMATCH',json.dumps(diagnostic),flush=True)
            raise RuntimeError('Prepared cache differs from the frozen release: '+', '.join(mismatches)+
                               '. Diagnostic report: '+str(output/'preprocessing_diagnostics.json')+
                               '. Keep pending files for diagnosis; no cache files were promoted and training must not proceed.')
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
