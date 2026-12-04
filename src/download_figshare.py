"""Download the original public Figshare files, with resume and checksum checks.

Author: Mustafa Mulla
Date: 4 December 2026
Source: Figshare article 1512427, version 8. No API key or sign-in required.
File IDs/checksums are dataset identity metadata, not experiment result values.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

SOURCE = 'https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8'
FILES = [
    ('brainTumorDataPublic_1-766.zip',3381290,214401279,'74b949ad33f042e6e103523091cd1428'),
    ('brainTumorDataPublic_1533-2298.zip',3381293,215563856,'8227bf6080cb71f15a88be8d25c79ae7'),
    ('brainTumorDataPublic_767-1532.zip',3381296,217848429,'7e8a875500d2c8a346f270538e29890e'),
    ('brainTumorDataPublic_2299-3064.zip',3381302,231679762,'b378a80d6174e5317d59eb28430c6652'),
    ('cvind.mat',7005344,5736,'5ea82eb3212c9fcb84290ccf0beb486d'),
    ('README 2024.txt',51340418,3303,'4188f7c30957e9673c3611613071bd6e'),
]


def md5(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'md5').hexdigest()


def download(directory):
    directory.mkdir(parents=True,exist_ok=True)
    records = []
    for name,file_id,size,checksum in FILES:
        target = directory/name
        if target.is_file() and target.stat().st_size==size and md5(target)==checksum:
            print('DOWNLOAD_REUSED',name,flush=True)
        else:
            assert not target.exists(), f'Unexpected file already exists: {target}. Choose a new download folder.'
            pending = directory/(name+'.part');url = f'https://ndownloader.figshare.com/files/{file_id}'
            for attempt in range(3):
                try:
                    offset = pending.stat().st_size if pending.exists() else 0
                    assert offset<=size, f'Invalid partial download: {pending}'
                    if offset==size:
                        assert md5(pending)==checksum,f'Checksum mismatch: {pending}. Choose a new download folder.'
                        pending.replace(target);print('DOWNLOAD_COMPLETE',name,size,flush=True);break
                    headers = {'User-Agent':'TG-CViTNet-reproduction/1.0'}
                    if offset:headers['Range']=f'bytes={offset}-'
                    request = urllib.request.Request(url,headers=headers)
                    with urllib.request.urlopen(request,timeout=60) as response:
                        resumed = offset>0 and response.status==206
                        if resumed:assert response.headers.get('Content-Range','').startswith(f'bytes {offset}-')
                        with pending.open('ab' if resumed else 'wb') as f:
                            written = offset if resumed else 0;last = written
                            for block in iter(lambda:response.read(1024*1024),b''):
                                f.write(block);written += len(block)
                                if written-last>=32*1024*1024:
                                    print('DOWNLOADING',name,written,size,flush=True);last=written
                    assert pending.stat().st_size==size, f'Incomplete file: {name}'
                    assert md5(pending)==checksum, f'Figshare checksum mismatch: {name}'
                    pending.replace(target);print('DOWNLOAD_COMPLETE',name,size,flush=True);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2**attempt)
            assert target.is_file()
        records.append(dict(name=name,file_id=file_id,bytes=size,md5=checksum))
    report = dict(source=SOURCE,doi='10.6084/m9.figshare.1512427.v8',files=records,
                  split_note='cvind.mat is downloaded for provenance; patient-disjoint experiments use the supplied patient-level frozen split JSON, not cvind.mat.')
    (directory/'download_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('FIGSHARE_DOWNLOAD_VERIFIED',directory,flush=True)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,required=True)
    download(p.parse_args().destination)
