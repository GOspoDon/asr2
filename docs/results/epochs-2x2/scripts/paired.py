"""Re-score saved models, retaining counts and no transcripts."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from training import hparam_study as study
from ruasr2.evaluate import edits,table
root=Path('runs/epoch2x2')
dev=Path('data/corpus_hparam_5h/dev')
def save(name,rows):
    tmp=root/(name+'.tmp')
    with tmp.open('w',encoding='utf8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root/name)
ids=list(table(dev/'wav.scp'))
assert len(ids)==415
rows=[dict(index=i,source=uid.split('_')[1]) for i,uid in enumerate(ids)]
groups=[]
for k in 'ABCD':
    i=0
    def capture(a,b):
        global i
        score=edits(a,b)
        if isinstance(a,list):
            row=rows[i]
            n=max(1,len(a))
            assert row.setdefault('words',n)==n
            row[k]=int(score[0])
            i+=1
        return score
    study.edits=capture
    score=study._score_model(Path('models/epoch2x2')/k,dev)
    official=json.loads((root/k/'score.json').read_text(encoding='utf8'))
    assert i==415
    for name in ['sub','del','ins','cer','wer','utterances','params','pdfs','frontend']:
        assert score[name]==official[name],(k,name,score[name],official[name])
    for group in ['golos','ruls','sova','all']:
        subset=[q for q in rows if group=='all' or q['source']==group]
        n=sum(q['words'] for q in subset)
        err=sum(q[k] for q in subset)
        if group=='all':assert n==3410 and round(100*err/n,3)==official['wer']
        groups.append(dict(id=k,source=group,utterances=len(subset),words=n,errors=err,
                           exact=sum(q[k]==0 for q in subset),wer=round(100*err/n,3)))
    print('verified',k,groups[-1],flush=True)
    save('paired_counts.csv',rows)
save('sources.csv',groups)
# Use the same indices for all four predictions on each resample.
rng=np.random.default_rng(42)
idx=rng.integers(len(rows),size=(10000,len(rows)),dtype=np.int32)
def col(key):return np.array([q[key] for q in rows],dtype=np.int32)
words=col('words')
den=words[idx].sum(1)
effects=[]
for label,x in [('A-B',col('A')-col('B')),('C-D',col('C')-col('D')),
                ('A-C',col('A')-col('C')),('B-D',col('B')-col('D')),
                ('A-D',col('A')-col('D')),('(B-D)-(A-C)',col('B')-col('D')-col('A')+col('C'))]:
    lo,hi=np.quantile(100*x[idx].sum(1)/den,[.025,.975])
    effects.append(dict(contrast=label,pp=round(100*x.sum()/words.sum(),3),
                        low95=round(lo,3),high95=round(hi,3)))
save('effects.csv',effects)
print(effects)
