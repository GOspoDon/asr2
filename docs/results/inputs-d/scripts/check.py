from pathlib import Path as P
import sys,random,csv,json,hashlib,zipfile,tempfile
sys.path.insert(0,str(P.cwd()))
import numpy as np
from training.hparam_study import _score_model
from ruasr2.evaluate import table
o=P(__file__).parent
r=P('runs/inputsD')
m=P('models/inputsD')
ref=P('../asr2-factorial/models/epoch2x2/D')
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,rows):
    with (o/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert load(r/'state.json')['stage']=='done'
rows=list(csv.DictReader(open('docs/results/epochs-2x2/paired_counts.csv')))
assert len(rows)==415
idx=np.random.default_rng(42).integers(len(rows),size=(10000,len(rows)),dtype=np.int32)
words=np.array([int(t['words']) for t in rows])
base=np.array([int(t['D']) for t in rows])
groups=[];effects=[]
train=table(r/'wide512/clean_train/wav.scp')
for model in load(r/'summary.json'):
    k=model['id']
    if k=='D':counts=base
    else:
        pair=np.array(load(r/k/'counts.json'))
        assert np.array_equal(words,pair[:,0])
        counts=pair[:,1]
        for row,x in zip(rows,counts):row[k]=int(x)
        for stage,n in [('context_ce',1030),('context_lfmmi',2060)]:
            steps=[json.loads(l)['step'] for l in (r/k/stage/'metrics.jsonl').read_text().splitlines()]
            assert steps==list(range(1,n+1))
        delta=base-counts
        lo,hi=np.quantile(100*delta[idx].sum(1)/words[idx].sum(1),[.025,.975])
        effects.append(dict(id=k,shared_train_ids=len(set(train)&set(table(r/k/'clean_train/wav.scp'))),gain_pp=round(100*delta.sum()/words.sum(),3),low95=round(lo,3),high95=round(hi,3)))
    assert round(100*counts.sum()/words.sum(),3)==model['wer']
    for group in ['golos','sova','ruls','all']:
        mask=np.array([group=='all' or a['source']==group for a in rows])
        groups.append(dict(id=k,source=group,n=mask.sum(),words=words[mask].sum(),errors=counts[mask].sum(),exact=(counts[mask]==0).sum(),wer=round(100*counts[mask].sum()/words[mask].sum(),3)))
save('sources.csv',groups);save('effects.csv',effects)
save('paired.csv',[{k:v for k,v in row.items() if k not in ('A','B','C')} for row in rows])
print(effects,flush=True)
with tempfile.TemporaryDirectory(dir=o) as tmp:
    keys=random.Random(42).sample(sorted(train),128)
    for name in ['wav.scp','text']:
        tab=table(r/'wide512/clean_train'/name)
        (P(tmp)/name).write_text(''.join(k+' '+tab[k]+'\n' for k in keys),encoding='utf8')
    out=[]
    for k,path in [('D',ref),('wide512',m/'wide512')]:
        res=_score_model(path,P(tmp))
        out.append(dict(id=k,**res))
        print(k,res,flush=True)
    save('train128.csv',out)
files=sorted(p for p in m.rglob('*') if p.is_file())
assert len(files)==55
with (o/'SHA256SUMS').open('w',encoding='utf8') as f:
    for p in files+sorted(r.rglob('*.pt')):print(sha(p),p.as_posix(),sep='  ',file=f)
for repo,folder in [(P('../asr2-screen'),'rtx-14-20261226'),(P('../asr2-factorial'),'epochs-2x2')]:
    for l in (P('docs/results')/folder/'SHA256SUMS').read_text().splitlines():assert sha(repo/l[66:])==l[:64]
for name,paths in [('models',files),('state',[p for p in r.rglob('*') if p.is_file() and p.name!='lock'])]:
    with zipfile.ZipFile(o/f'inputsD_{name}.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in paths:z.write(p)
    with zipfile.ZipFile(o/f'inputsD_{name}.zip') as z:assert z.testzip() is None
print('verified')
