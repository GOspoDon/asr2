"""Run from the isolated worktree. The original screening stays read-only."""
from pathlib import Path
import os, sys, subprocess as sp, datetime, time, json, hashlib, shutil, ctypes, msvcrt, traceback, random, math
home=Path(__file__).resolve().parent
root=Path.cwd()
src=root.parent/'asr2-screen'
r=root/'runs/epoch2x2'
models=root/'models/epoch2x2'
logs=r/'logs'
base=src/'runs/hparam/iter1/base'
cfg=root/'training/configs/hparam/iter1_base.json'
dev=root/'data/corpus_hparam_5h/dev'
sha='0a0dfde2686dc3de8d3b95cfab02c49b5a9dfef0'
os.environ.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(root),PYTHONHASHSEED='42')
sys.path.insert(0,str(root))
py=sys.executable
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    t.replace(p)
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(p,q):
    q.parent.mkdir(parents=True,exist_ok=True)
    if not q.exists():
        t=q.with_suffix('.tmp')
        shutil.copy2(p,t)
        t.replace(q)
    assert hashfile(p)==hashfile(q),q
def persist(p,obj):
    if p.exists():assert read(p)==obj,p
    else:save(p,obj)
def job(k,stage):
    import torch, numpy as np
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    assert torch.cuda.is_available()
    if stage=='eval':
        from training.hparam_study import _score_model
        results=_score_model(models/k,dev)
        print(results)
        save(r/k/'score.json',results)
    else:
        from training.train_pipeline import run_pipeline
        run_pipeline(r/'configs'/f'{k}.json',stage,resume=True)
def tick():
    state['updated']=now()
    save(r/'state.json',state)
    if (home/'journal.py').is_file():
        try:sp.run([py,'-B',home/'journal.py'],timeout=20,check=True)
        except Exception:traceback.print_exc()
def execute(k,name,*args):
    key=k+'/'+name
    if key in state['times']:return
    log=logs/f'{k}_{name}.log'
    state.update(stage=key,log=log.name)
    s=time.monotonic()
    print(now(),key)
    with log.open('ab') as f:
        f.write((now()+' '+key+'\n').encode());f.flush()
        cmd=list(args) if args else [__file__,'job',k,name]
        p=sp.Popen([py,'-B','-u',*cmd],stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL)
        state['child']=p.pid
        while True:
            tick()
            try:p.wait(timeout=25);break
            except sp.TimeoutExpired:pass
        state.pop('child')
        if p.returncode:raise RuntimeError(f'{key} exit {p.returncode} see {log.name}')
    state['times'][key]=round(time.monotonic()-s,2)
    tick()
def verify_score(k):
    row=read(r/k/'score.json')
    assert row['utterances']==415 and row['pdfs']==450 and row['params']==724610
    assert round(100*(row['sub']+row['del']+row['ins'])/3410,3)==row['wer']
    assert math.isfinite(row['cer']) and row['rtf']>0
def prepare():
    import torch,ruasr2,numpy
    assert torch.cuda.is_available() and Path(ruasr2.__file__).is_relative_to(root)
    state.update(python=sys.version.split()[0],torch=str(torch.__version__),numpy=numpy.__version__,cuda=torch.version.cuda)
    tick()
    sums={l[66:]:l[:64] for l in (root/'docs/results/rtx-14-20261226/SHA256SUMS').read_text().splitlines()}
    for rel,h in sums.items():
        if rel.startswith(('runs/hparam/iter1/base/','runs/hparam/summary.json','models/hparam/iter1_base/','data/corpus_hparam_5h/','training/configs/hparam/iter1_base.json')):
            assert hashfile(src/rel)==h,rel
            if rel.startswith(('data/','training/')):assert hashfile(root/rel)==h
    for p in base.rglob('*'):
        if p.is_file():copy(p,r/'A'/p.relative_to(base))
    for p in (src/'models/hparam/iter1_base').iterdir():copy(p,models/'A'/p.name)
    baseline=next(x for x in read(src/'runs/hparam/summary.json') if x['id']=='base')
    persist(r/'A/score.json',{k:baseline[k] for k in ('utterances','wer','cer','sub','del','ins','rtf','params','left','right','frontend','pdfs')})
    verify_score('A')
    inputs=[dev/'text',dev/'wav.scp',cfg,root/'data/lm_ru_75k/lm_corpus.txt',root/'data/lm_ru_75k/lexicon_variants.txt']
    for k,ce,lf in [('A',1,3),('B',10,3),('C',1,10),('D',10,10)]:
        conf=read(cfg)
        conf['context_ce']['epochs']=ce
        conf['context_lfmmi']['epochs']=lf
        conf.pop('hparam')
        conf['run_dir']=f'../../../runs/epoch2x2/{k}'
        persist(r/'configs'/f'{k}.json',conf)
        inputs.append(r/'configs'/f'{k}.json')
        for rel in ['phones.json','tree.json','clean_train/wav.scp','clean_train/text','clean_report.json','triphone_stats.npz']:
            copy(base/rel,r/k/rel)
            inputs.append(r/k/rel)
    aug=r/'configs'/conf['augment']['rirs_noises_dir']
    for name in ['noise_list.txt','rir_list.txt']:
        inputs.append(root/'data/corpus_250h/augment_rirs_noises'/name)
        assert (aug/name).samefile(inputs[-1])
    for d,n in [(dev,415),(base/'clean_train',3289)]:
        lines=(d/'wav.scp').read_text(encoding='utf8').splitlines()
        assert len(lines)==n and all(Path(l.split(maxsplit=1)[1]).is_file() for l in lines)
    persist(r/'inputs.json',{p.relative_to(root).as_posix():hashfile(p) for p in inputs})
def main():
    prepare()
    for k in 'BCD':
        if k=='B':
            execute(k,'context_ce')
            execute(k,'calib_bn')
        else:copy(r/('A' if k=='C' else 'B')/'context_bn_calib.pt',r/k/'context_bn_calib.pt')
        persist(r/k/'start.json',dict(bn_source={'B':'B','C':'A','D':'B'}[k],sha256=hashfile(r/k/'context_bn_calib.pt'),config=hashfile(r/'configs'/f'{k}.json')))
        execute(k,'context_lfmmi')
        execute(k,'compile','-m','training.compile_bundle','--checkpoint',r/k/'context_final.pt','--tree',r/k/'tree.json','--lm-dir',root/'data/lm_ru_75k','--out',models/k,'--beam','14','--max-active','3500','--lm-scale','1','--word-cost','0','--min-trailing-silence','1')
        for rel in ['lm.arpa','lexicon.txt','tree.json','arcs.npy','offsets.npy','final.npy','words.txt']:
            assert hashfile(models/k/rel)==hashfile(models/'A'/rel),rel
        execute(k,'eval')
        verify_score(k)
    state['stage']='done'
    tick()
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='job':
        job(*sys.argv[2:])
        sys.exit(0)
    assert root.name=='asr2-factorial'
    assert sp.check_output(['git','rev-parse','HEAD'],text=True).strip()==sha
    assert sp.check_output(['git','branch','--show-current'],text=True).strip()=='experiment/tdnnf-epochs-2x2'
    lock=(r/'lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    state=read(r/'state.json') if (r/'state.json').exists() else dict(start=now(),times={},sha=sha)
    assert state['sha']==sha and state.get('stage')!='done'
    state.update(stage='init',pid=os.getpid(),error='')
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        main()
    except BaseException as exc:
        state.update(error=f"{state['stage']} {exc!r}",stage='error')
        tick()
        raise
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
