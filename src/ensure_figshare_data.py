"""Download, prepare, verify and stage Figshare data for the Colab notebooks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from download_figshare import download,FILES
from prepare_figshare_cache import prepare,configure_preprocessing
from verify_data import verify


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def copy_checked(source, target, expected):
    if target.is_file() and sha(target)==expected:return
    target.parent.mkdir(parents=True,exist_ok=True)
    pending = target.with_name(target.name+'.pending')
    shutil.copyfile(source,pending)
    assert sha(pending)==expected,f'Copy checksum mismatch: {source}'
    pending.replace(target)


def ensure(drive_cache,local_cache,raw_drive,raw_local,splits):
    spec = json.loads(splits.read_text());hashes = spec['data_sha256']
    drive_cache.mkdir(parents=True,exist_ok=True);local_cache.mkdir(parents=True,exist_ok=True)
    # Never overwrite an unexpected user cache in Drive with a different dataset.
    for name,value in hashes.items():
        if (drive_cache/name).is_file():assert sha(drive_cache/name)==value,f'Unexpected cache: {drive_cache/name}. Choose an empty cache folder.'
    if all((drive_cache/name).is_file() for name in hashes):
        print('VERIFIED_DRIVE_CACHE_REUSED',drive_cache,flush=True)
        for name,value in hashes.items():copy_checked(drive_cache/name,local_cache/name,value)
    else:
        configure_preprocessing()  # Detect incompatible preprocessing before a large download.
        print('PREPARING_PUBLIC_FIGSHARE_DATA_NO_API_KEY_REQUIRED',flush=True)
        download(raw_drive)
        raw_local.mkdir(parents=True,exist_ok=True)
        # Local runtime I/O is much faster than thousands of random ZIP reads on Drive.
        from download_figshare import md5
        for name,_,size,checksum in FILES:
            target = raw_local/name
            if target.is_file() and target.stat().st_size==size and md5(target)==checksum:continue
            pending = target.with_name(name+'.pending');shutil.copyfile(raw_drive/name,pending)
            assert pending.stat().st_size==size and md5(pending)==checksum
            pending.replace(target)
        prepare(raw_local,local_cache,splits)
        for name,value in hashes.items():copy_checked(local_cache/name,drive_cache/name,value)
        verify(drive_cache,splits)
    report = verify(local_cache,splits)
    print('DATA_READY_FOR_TRAINING',json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['drive-cache','local-cache','raw-drive','raw-local','splits']:p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args();ensure(a.drive_cache,a.local_cache,a.raw_drive,a.raw_local,a.splits)
