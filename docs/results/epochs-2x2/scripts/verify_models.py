from pathlib import Path as P
import hashlib, zipfile,json
out=P(__file__).parent
r=P('runs/epoch2x2')
m=P('models/epoch2x2')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bundle(name,files):
    target=out/name
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files:z.write(p)
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    print(target.name,sha(target),target.stat().st_size,flush=True)
files=sorted(p for p in m.rglob('*') if p.is_file())
assert len(files)==44
bundle('ASR2_ABCD_models.zip',files)
for k in 'ABCD':
    rows=[json.loads(l) for l in (r/k/'context_lfmmi/metrics.jsonl').read_text().splitlines()]
    assert len(rows)==(618 if k in 'AB' else 2060) and [v['step'] for v in rows]==list(range(1,len(rows)+1))
    print(k,sum(v['batch_used'] for v in rows))
    if k in 'AB':
        other={'A':'C','B':'D'}[k]
        assert sha(r/k/'context_bn_calib.pt')==sha(r/other/'context_bn_calib.pt')
        compare=[json.loads(l) for l in (r/other/'context_lfmmi/metrics.jsonl').read_text().splitlines()]
        for field in ['lfmmi','xent','lr']:
            print(k,other,field,max(abs(x[field]-y[field]) for x,y in zip(rows[:50],compare[:50])))
for p,d in json.loads((r/'inputs.json').read_text()).items():assert sha(P(p))==d,p
for line in P('docs/results/rtx-14-20261226/SHA256SUMS').read_text().splitlines():assert sha(P('../asr2-screen')/line[66:])==line[:64]
print('baseline verified')
with (out/'SHA256SUMS').open('w',encoding='utf8',newline='\n') as f:
    for p in files+sorted(p for p in r.rglob('*') if p.is_file() and (p.suffix in {'.pt','.jsonl'} or p.parent.name=='configs' or p.name in ('tree.json','phones.json','score.json'))):
        print(sha(p),p.as_posix(),sep='  ',file=f)
