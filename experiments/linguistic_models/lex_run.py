"""Run 05 on cached custom scores. Resume by configuration and recording."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits

from ruasr2.decoder import Decoder
from ruasr2.evaluate import edits
from .language import scaled, build
from .lex_prepare import LOCAL, DEST, rows, read, CACHE, WORK, sha, norm
from .scale_run import digest, atomic

CFG = {'beam':14, 'min-active':200, 'max-active':3000}
MAIN = ['phone','context','lex','g0','g2','g3']
GRID = {name:(name,1,0,0) for name in MAIN}
GRID.update(g2s=('g2',.6,0,0), g3s=('g3',.8,0,0))
for name in MAIN:
    GRID[name+'_p'] = (name,1,1,0)
    if name not in ('phone','context'):
        GRID[name+'_w'] = (name,1,0,1)


def model(tag):
    name,scale,pp,wp = GRID[tag]
    graph = 'lex' if name.startswith('g') else name
    offsets, arcs = [np.load(LOCAL/f'{graph}_{f}.npy', mmap_mode='r') for f in ('offsets','arcs')]
    weights = arcs[:,2].view('f4').copy()
    final = np.full(len(offsets)-1, np.inf, 'f4')
    final[0] = 0
    start, lm = 0, None
    if graph == 'lex':
        words = {int(i):w for i,w in read(LOCAL/'words.json').items()}
    else:
        words = {}
    if name.startswith('g'):
        if name == 'g0':
            start,raw = build(sorted(words),[],0)
        else:
            with np.load(WORK/(name+'.npz')) as data:
                start = int(data['start'])
                raw = tuple(data[f'arr_{i}'] for i in range(8))
        lm = scaled(raw,scale,0)
        weights += scale*np.load(LOCAL/'delta.npy')
    if pp:
        t = arcs[:,0]
        weights[(t>2)&(t%2==0)] += pp
    if wp:
        weights[arcs[:,1]>0] += wp
    with np.load(LOCAL/'tid.npz') as data:
        return SimpleNamespace(cfg=CFG, words=words, offsets=offsets, arcs=arcs, weights=weights,
            final=final, start=start*len(final), lm=lm, manifest=dict(phones=read(LOCAL/'phones.json')), **data)


def decode(d, scores):
    t = perf_counter()
    d.reset()
    for x in scores:
        d.step(x)
    path = list(d.path(True)[0])
    elapsed = perf_counter()-t
    assert d.n
    finished = bool(np.isfinite(d.final_costs()).any())
    pred = [d.m.manifest['phones'][d.m.phone[-w]] for w in path if w<0]
    assert pred == d.best_phones()
    hyp = norm(' '.join(d.m.words[w] for w in path if w>0))
    return pred,hyp,finished,elapsed,digest(str(path))


def run(tag, batch, signature):
    with threadpool_limits(1):
        refs, proxy = read(CACHE/'refs.json'), read(LOCAL/'proxy.json')
        d = Decoder(model(tag),trace=True)
        warm = np.load(LOCAL/'u001.npy')
        a,b = decode(d,warm),decode(d,warm)
        assert a[:3] == b[:3] and a[4] == b[4]
        for uid in batch:
            pred,hyp,finished,elapsed,h = decode(d,np.load(LOCAL/(uid+'.npy')))
            e,s,de,i = edits(proxy[uid],pred)
            assert e == s+de+i and len(pred) == len(proxy[uid])-de+i
            wer = edits(refs[uid].split(),hyp.split())[0] if d.m.words else ''
            row = dict(tag=tag,uid=uid,S=s,D=de,I=i,hyp_phones=len(pred),word_errors=wer,
                       unfinished=int(not finished),decode_s=elapsed,path_sha256=h)
            atomic(LOCAL/f'{tag}-{uid}.json',dict(signature=signature,row=row))


def signature():
    files = [Path(__file__),Path(__file__).with_name('lex_prepare.py'),Path('ruasr2/decoder.py'),
             Path(__file__).with_name('language.py'),DEST/'graphs.json',DEST/'manifest.csv',
             CACHE/'refs.json',LOCAL/'proxy.json',LOCAL/'tid.npz',LOCAL/'words.json',LOCAL/'phones.json']
    files.extend(sorted(LOCAL.glob('*.npy')))
    files.extend(WORK/f'g{k}.npz' for k in (2,3))
    return digest(''.join(map(sha,files)))


def main():
    sig = signature()
    data = rows(DEST/'manifest.csv')
    for r in data:
        assert sha(LOCAL/(r['uid']+'.npy')) == r['scores_sha256']
    with ProcessPoolExecutor(4) as pool:
        for tag in GRID:
            pending = []
            for r in data:
                uid = r['uid']
                file = LOCAL/f'{tag}-{uid}.json'
                if not file.exists() or read(file)['signature'] != sig:
                    pending.append(uid)
            if pending:
                print(tag,len(pending),flush=True)
                jobs = [pool.submit(run, tag, pending[j::4],sig) for j in range(min(4,len(pending)))]
                for job in jobs:
                    job.result()


if __name__ == '__main__':
    main()
