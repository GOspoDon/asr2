"""Сводки из локальных измерений без публикации текста и имён."""
import csv
import json
import math
import os
import platform
from importlib.metadata import version
from .prepare import CACHE, OUT, dump, csvout, sha
from .run import NAMES


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def aggregate(rows, meta, corpus):
    def total(key):
        return sum(float(r[key]) for r in rows)
    def ratio(a,b):
        return round(a/b,7) if b else ''
    count = len(rows)
    events = total('events')
    return dict(model=rows[0]['model'],corpus=corpus,n=count,seconds=round(total('seconds'),6),
                words=int(total('words')),chars=int(total('chars')),
                **{k:int(total(k)) for k in ('S','D','I','CE','exact','complete','oov')},
                WER=ratio(sum(total(k) for k in 'SDI'),total('words')),
                CER=ratio(total('CE'),total('chars')),accuracy=ratio(total('exact'),count),
                decode_s=round(total('decode_s'),6),RTF=ratio(total('decode_s'),total('seconds')),
                active_mean=ratio(total('active'),total('frames')),
                peak_mib=round(meta['peak_mib'],2),lm_bytes=meta['lm_bytes'],
                build_s=meta['build_s'],ppl_sentences=sum(r['events']>0 for r in rows),
                events=int(events),PPL=round(math.exp(total('nll')/events),4) if events else '',
                coverage=ratio(total('hits'),total('eligible')))


def main():
    summary,parts,detail,examples = [],[],[],[]
    manifest = list(csv.DictReader((OUT/'dataset_manifest.csv').open(encoding='utf8')))
    checks = read(OUT/'validation.json')
    assert checks['filtered_sha256']==sha(CACHE/'train.txt')
    assert len({r['uid'] for r in manifest})==150
    for r in manifest:
        assert sha(CACHE/(r['uid']+'.npy'))==r['scores_sha256']
    checks['smoke_errors'] = {}
    params = None
    for name in NAMES:
        meta = read(CACHE/(name+'.json'))
        rows = meta['rows']
        settings = {k:meta[k] for k in ('beam','lm_scale','word_cost')}
        assert params is None or settings==params
        params = settings
        assert len(rows)==len(manifest)==150
        for r,m in zip(rows,manifest):
            assert r['uid']==m['uid'] and r['words']==int(m['words'])
            assert r['model']==name and r['corpus']==m['corpus']
        pilot = read(CACHE/('smoke_'+name+'.json'))
        smoke = pilot['rows']
        assert len(smoke)==3 and len(meta['fingerprints'])==150
        assert all(pilot[k]==v for k,v in settings.items())
        assert pilot['fingerprints']==[meta['fingerprints'][i] for i in (0,50,110)]
        if name=='russian':
            baseline = meta['fingerprints']
        if name=='stock':
            checks['control_differences'] = [r['uid'] for r,a,b in
                zip(rows,baseline,meta['fingerprints']) if a!=b]
        checks['smoke_errors'][name] = {}
        for a,b in zip(smoke,[rows[0],rows[50],rows[110]]):
            assert all(a[k]==b[k] for k in a if k!='decode_s')
            checks['smoke_errors'][name][a['uid']] = sum(a[k] for k in 'SDI')
        summary.append(aggregate(rows,meta,'all'))
        for corpus in sorted({r['corpus'] for r in rows}):
            part = [r for r in rows if r['corpus']==corpus]
            parts.append(aggregate(part,meta,corpus))
            for key in 'SDI':
                r = max(part,key=lambda x:x[key])
                if r[key]:
                    examples.append(dict(type=key,**{k:r[k] for k in
                                         ['model','uid','corpus','words','S','D','I','CE']}))
        for r in rows:
            r.update(WER=sum(r[k] for k in 'SDI')/r['words'],CER=r['CE']/r['chars'],
                     RTF=r['decode_s']/float(r['seconds']),active_mean=r['active']/r['frames'])
            detail.append(r)
    assert len({r['events'] for r in summary[1:]})==1
    assert abs(summary[2]['PPL']/(checks['vocab']+1)-1)<1e-6
    for filename, rows in [('summary',summary),('by_corpus',parts),
                           ('utterance_metrics',detail),('example_errors',examples)]:
        csvout(OUT/(filename+'.csv'),rows)
    checks.update(records=len(detail),smoke_matches=True,
                  unique_audio=len({m['audio_sha256'] for m in manifest}),
                  checked_score_hashes=len(detail))
    dump(OUT/'validation.json',checks)
    dump(OUT/'config.json',dict(**params,seed=42,acoustic_scale=1,min_active=200,max_active=3000,
         endpoint=False,alpha=10,orders=[0,1,2,3],vocab=checks['vocab'],
         splits={'golos_dev':50,'golos_test':60,'voxforge_dev':20,'voxforge_test':20},
         acoustic='russian',graph='vosk-model-small-ru-0.22',threads_blas=1))
    dump(OUT/'environment.json',dict(base='0065c26',os=platform.system(),release=platform.release(),
         cpu=platform.processor(),logical_cpu=os.cpu_count(),python=platform.python_version(),
         versions={p:version(p) for p in ['numpy','scipy','numba','soundfile','threadpoolctl']}))


if __name__=='__main__':
    main()
