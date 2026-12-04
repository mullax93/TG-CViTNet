"""Local TG-CViTNet workflow: public data -> local disk -> training -> reports.

Author: Mustafa Mulla
Last Update: 4 December 2026
Run from any directory; no Colab or Google Drive dependency.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

REPO = Path(__file__).resolve().parents[1]
CORE = ['vgg16_original','vit_original','direct_fusion','tgcvit_original']
ABLATIONS = ['cross_attention','guided_cross_attention']
BASELINES = ['resnet50','efficientnet_b0','convnext_tiny','vit_b16','swin_tiny','mobilevit_xxs']
KINDS = ['original','lambda','decoder','baselines','resnet','resources']


def sha(data):return hashlib.sha256(data).hexdigest()


def source_payload():
    root = REPO/'src'
    payload = {p.relative_to(root).as_posix():p.read_bytes() for p in sorted(root.rglob('*'))
               if p.is_file() and '__pycache__' not in p.parts and (p.suffix in ['.py','.json'] or p.name=='LICENSE')}
    # Match the original Colab runtime split bytes, independent of checkout EOL.
    for name in payload:
        if name.endswith('.py'):payload[name] = payload[name].replace(b'\r\n',b'\n')
    spec = json.loads(payload['original_protocol_splits.json'])
    payload['original_protocol_splits.json'] = (json.dumps(spec,indent=2)+'\n').encode()
    digest = sha(json.dumps({n:sha(v) for n,v in payload.items()},sort_keys=True).encode())
    return payload,digest


def stage_source(workspace):
    payload,digest = source_payload();target = workspace/'source'/digest[:16]
    target.mkdir(parents=True,exist_ok=True)
    for name,value in payload.items():
        path = target/name
        if path.exists():assert path.read_bytes()==value,f'Modified snapshot: {path}; edit repository src and use a new source snapshot.'
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            pending = path.with_name(path.name+'.pending');pending.write_bytes(value);pending.replace(path)
    return target,digest


def experiment_entries(args):
    selected = KINDS if 'all' in args.experiments else args.experiments
    entries = []
    if 'original' in selected:
        names = CORE if args.core_only else CORE+ABLATIONS
        entries.append(('original','original_models','run_comparison.py',['--models',*names],5*len(names),len(names)))
    for name,folder,script,fits,smoke in [('lambda','lambda_sensitivity','run_lambda_original.py',20,4),
            ('decoder','decoder_control','run_original_decoder_pair.py',10,2),
            ('baselines','contemporary_baselines','run_comparison.py',30,6),
            ('resnet','resnet_guidance','run_resnet_guidance.py',5,1)]:
        if name in selected:entries.append((name,folder,script,['--models',*BASELINES] if name=='baselines' else [],fits,smoke))
    return entries,'resources' in selected


def build_plan(args,source):
    python = sys.executable;results = args.workspace/'results';data = args.workspace/'data_cache'
    entries,resources = experiment_entries(args);jobs = []
    def add(label,command,folder):jobs.append(dict(label=label,command=list(map(str,command)),folder=str(folder),status='planned'))
    if args.mode in ['check','data']:return jobs
    if resources and args.mode=='train':
        folder = results/'resource_profile'
        for name in ['vgg16_original','tgcvit_original',*BASELINES]:
            add('Profile '+name,[python,source/'profile_resources.py','--model',name,'--output',folder/(name+'.json')],folder)
        add('Audit ConvNeXt operations',[python,source/'audit_operations.py','--model','convnext_tiny','--output',folder/'convnext_operation_audit.json'],folder)
    if resources and args.mode in ['train','reports']:
        folder = results/'resource_profile'
        add('Resource table',[python,source/'post_training_tables.py','--resources',folder],folder)
    for kind,folder,script,extra,_,_ in entries:
        out = results/folder
        if args.mode in ['train','smoke']:
            command = [python,source/script,'--data',data,'--output',out,*extra]
            if args.mode=='smoke':command += ['--smoke']
            add(('Smoke ' if args.mode=='smoke' else 'Train ')+kind,command,out)
        if args.mode!='smoke':
            command = [python,source/'post_training_figures.py','--kind',kind,'--results',out]
            if kind=='original' and not args.no_localization:command += ['--data',data]
            if kind in ['original','baselines'] and args.candidate:
                command += ['--candidate',args.candidate,'--candidate-name',args.candidate_name]
            if kind=='original' and args.imagewise:command += ['--imagewise',args.imagewise]
            add('Figures and tables '+kind,command,out/'plot_logs')
    return jobs


def run_logged(command,folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'execution.log').open('a',encoding='utf-8',buffering=1) as log:
        child = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in child.stdout:print(line,end='',flush=True);log.write(line)
            status = child.wait()
            if status:raise subprocess.CalledProcessError(status,command)
        except BaseException:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise


def environment_check(require_gpu=False,prepare_only=False):
    assert sys.version_info[:2]==(3,12),'Use Python 3.12 and the pinned local requirements.'
    if prepare_only:
        code = "import numpy,cv2,h5py; assert numpy.__version__=='2.0.2'; assert cv2.__version__=='4.11.0'; assert h5py.__version__=='3.14.0'; print('Data preparation dependencies ready')"
    else:
        code = "import tensorflow as tf,numpy,cv2,h5py; assert tf.__version__=='2.20.0'; assert tf.keras.__version__=='3.13.2'; assert numpy.__version__=='2.0.2'; assert cv2.__version__=='4.11.0'; assert h5py.__version__=='3.14.0'; g=tf.config.list_physical_devices('GPU'); print('TensorFlow:',tf.__version__,'Keras:',tf.keras.__version__,'GPU:',g)"
        if require_gpu:code += "; assert g, 'A compatible GPU is required for full training/profiling. Native Windows: use WSL2 with NVIDIA GPU access; see local/README.md.'"
    subprocess.run([sys.executable,'-c',code],check=True)


def ensure_data(args,source,runner):
    cache = args.workspace/'data_cache';raw = args.raw_dir or args.workspace/'raw_figshare'
    spec = json.loads((source/'original_protocol_splits.json').read_text())
    complete = all((cache/name).is_file() for name in spec['data_sha256'])
    if not complete:
        if not args.raw_dir:runner([sys.executable,str(source/'download_figshare.py'),'--destination',str(raw)],args.workspace/'logs/data')
        runner([sys.executable,str(source/'prepare_figshare_cache.py'),'--source',str(raw),'--output',str(cache),
                '--splits',str(source/'original_protocol_splits.json')],args.workspace/'logs/data')
    runner([sys.executable,str(source/'verify_data.py'),'--data',str(cache),'--splits',str(source/'original_protocol_splits.json'),
            '--output',str(args.workspace/'data_split_validation.json')],args.workspace/'logs/data')


def execute(jobs,path,runner):
    def save():
        pending = path.with_suffix('.json.pending');pending.write_text(json.dumps(jobs,indent=2),encoding='utf-8');pending.replace(path)
    save()
    for job in jobs:
        print('STAGE:',job['label'],flush=True);job['status']='running';save()
        try:runner(job['command'],Path(job['folder']))
        except BaseException:job['status']='failed';save();raise
        job['status']='complete';save()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True,help='Local disk folder for downloads, cache, checkpoints, figures and tables.')
    p.add_argument('--mode',choices=['train','smoke','reports','data','check'],default='train')
    p.add_argument('--experiments',nargs='+',choices=[*KINDS,'all'],default=['original'])
    p.add_argument('--core-only',action='store_true',help='Four core original architectures instead of six (20 instead of 30 fits).')
    p.add_argument('--no-localization',action='store_true',help='Skip additional original-model spatial inference/reporting.')
    p.add_argument('--candidate',type=Path,help='Completed own-model prediction directory; no manually entered score table.')
    p.add_argument('--candidate-name',default='custom_model')
    p.add_argument('--imagewise',type=Path,help='Optional separately trained image-wise fold metrics.')
    p.add_argument('--raw-dir',type=Path,help='Use already downloaded original MAT/ZIP files instead of downloading.')
    p.add_argument('--dry-run',action='store_true',help='Print stages only; no installation, download, training or files written.')
    return p


def main(argv=None):
    args = parser().parse_args(argv);args.workspace = args.workspace.expanduser().resolve()
    for name in ['candidate','imagewise','raw_dir']:
        value = getattr(args,name)
        if value is not None:setattr(args,name,value.expanduser().resolve())
    assert len(set(args.experiments))==len(args.experiments),'Repeated experiment.'
    assert 'all' not in args.experiments or len(args.experiments)==1,'Use all alone.'
    entries,resources = experiment_entries(args)
    if args.candidate:
        assert any(e[0] in ['original','baselines'] for e in entries),'Candidate comparison needs original or baseline results.'
        assert args.candidate_name.strip(),'Provide a candidate model name.'
    _,digest = source_payload();source = args.workspace/'source'/digest[:16]
    jobs = build_plan(args,source)
    fits = sum(e[4] if args.mode=='train' else e[5] for e in entries) if args.mode in ['train','smoke'] else 0
    print('Local workspace:',args.workspace,'\nMode:',args.mode,'| Planned fits:',fits,'\nSource identity:',digest)
    for i,job in enumerate(jobs,1):print(i,job['label'])
    if args.dry_run:return jobs
    for name in ['candidate','imagewise','raw_dir']:
        value = getattr(args,name)
        if value is not None and not value.exists():raise FileNotFoundError(value)
    environment_check(require_gpu=args.mode=='train' and bool(entries or resources),prepare_only=args.mode=='data')
    if args.mode=='check':return
    source,_ = stage_source(args.workspace)
    session = args.workspace/'results/local_runs'/uuid.uuid4().hex[:12];session.mkdir(parents=True)
    needs_data = args.mode=='data' or (args.mode in ['train','smoke'] and bool(entries)) or (
        args.mode=='reports' and not args.no_localization and any(e[0]=='original' for e in entries))
    if needs_data:ensure_data(args,source,run_logged)
    execute(jobs,session/'stages.json',run_logged)
    index = []
    for _,folder,_,_,_,_ in entries:
        latest = args.workspace/'results'/folder/'LATEST_FIGURES.json'
        if latest.is_file() and args.mode not in ['smoke','data']:index.append(json.loads(latest.read_text()))
    summary = dict(mode=args.mode,source_identity=digest,workspace=str(args.workspace),
                   all_selected_stages_complete=True,results=index)
    (session/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('ALL_SELECTED_LOCAL_STAGES_COMPLETE\nResults:',args.workspace/'results','\nLaunch summary:',session/'summary.json')
    return summary


if __name__=='__main__':main()
