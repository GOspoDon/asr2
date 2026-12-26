"""Run from the isolated worktree. The original screening stays read-only."""
from pathlib import Path
import os, sys, subprocess as sp, datetime, time, json, hashlib, shutil, ctypes, msvcrt, traceback, random, math
home=Path(__file__).resolve().parent
root=Path.cwd()
src=root.parent/'asr2-screen'
r=root/'runs/inputsD'
models=root/'models/inputsD'
logs=r/'logs'
base=src/'runs/hparam/iter1/base'
cfg=root/'training/configs/hparam/iter1_base.json'
dev=root/'data/corpus_hparam_5h/dev'
sha='b5af55198dd6f162e54897e19915fe498be7e34c'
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
        from training import hparam_study as hs
        edits=hs.edits
        rows=[]
        def capture(a,b):
            v=edits(a,b)
            if isinstance(a,list):rows.append([len(a),int(v[0])])
            return v
        hs.edits=capture
        results=hs._score_model(models/k,dev)
        assert len(rows)==415
        save(r/k/'counts.json',rows)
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
    assert row['utterances']==415 and row['pdfs']==450 and row['params']>0
    assert round(100*(row['sub']+row['del']+row['ins'])/3410,3)==row['wer']
    assert math.isfinite(row['cer']) and row['rtf']>0
def prepare():
    import torch,ruasr2,numpy
    assert torch.cuda.is_available() and Path(ruasr2.__file__).is_relative_to(root)
    state.update(python=sys.version.split()[0],torch=str(torch.__version__),numpy=numpy.__version__,cuda=torch.version.cuda)
    tick()
    old=root.parent/'asr2-factorial'
    for repo,folder in [(src,'rtx-14-20261226'),(old,'epochs-2x2')]:
        for l in (root/'docs/results'/folder/'SHA256SUMS').read_text().splitlines():
            assert hashfile(repo/l[66:])==l[:64],l
    for f in (src/'data/corpus_hparam_5h/dev').iterdir():
        assert hashfile(dev/f.name)==hashfile(f)
    for rel,h in read(old/'runs/epoch2x2/inputs.json').items():
        if rel.startswith('data/'):assert hashfile(root/rel)==h
    copy(old/'runs/epoch2x2/D/score.json',r/'D/score.json')
    verify_score('D')
    for k in variants:
        wide=k=='wide512'
        ref=base if wide else src/'runs/hparam/iter2'/k
        conf=read(cfg if wide else cfg.parent/f'iter2_{k}.json')
        conf.pop('hparam')
        conf['run_dir']=f'../../../runs/inputsD/{k}'
        for stage in ['context_ce','context_lfmmi']:conf[stage]['epochs']=10
        if wide:conf['model'].update(width=512,rank=96,prefinal_dim=192)
        persist(r/'configs'/f'{k}.json',conf)
        for rel in ['phones.json','tree.json','clean_train/wav.scp','clean_train/text','clean_report.json','triphone_stats.npz']:
            copy(ref/rel,r/k/rel)
        assert read(r/k/'tree.json')['pdf_count']==450
        lines=(ref/'clean_train/wav.scp').read_text(encoding='utf8').splitlines()
        assert len(lines)==3289 and all(Path(l.split(maxsplit=1)[1]).is_file() for l in lines)
variants=['feat_13_39','feat_26_78','feat_40_80','feat_40_40','wide512']
def main():
    prepare()
    for k in variants:
        execute(k,'context_ce')
        execute(k,'calib_bn')
        execute(k,'context_lfmmi')
        execute(k,'compile','-m','training.compile_bundle','--checkpoint',r/k/'context_final.pt','--tree',r/k/'tree.json','--lm-dir',root/'data/lm_ru_75k','--out',models/k,'--beam','14','--max-active','3500','--lm-scale','1','--word-cost','0','--min-trailing-silence','1')
        for rel in ['lm.arpa','lexicon.txt','tree.json','arcs.npy','offsets.npy','final.npy','words.txt']:
            ref=src/'models/hparam'/('iter1_base' if k=='wide512' else 'iter2_'+k)
            assert hashfile(models/k/rel)==hashfile(ref/rel),rel
        execute(k,'eval')
        verify_score(k)
    state['stage']='done'
    tick()
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='job':
        job(*sys.argv[2:])
        sys.exit(0)
    assert root.name=='asr2-inputs'
    assert sp.check_output(['git','rev-parse','HEAD'],text=True).strip()==sha
    assert sp.check_output(['git','branch','--show-current'],text=True).strip()=='experiment/tdnnf-inputs-d'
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
