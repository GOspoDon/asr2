"""06. Trace exit phones from the exact word path or either tree loop."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from ruasr2.decoder import Decoder
from ruasr2.evaluate import edits
from . import scale_run as prior
from .beam_run import location, signature as beam_signature
from .language import build, attach
from .lex_run import GRID, CFG, decode
from .ru_tree import LOCAL, ROOT, CACHE, read, sha, table
from .scale_run import digest, atomic, WORK


def signature():
    assert beam_signature()==read(ROOT/'graphs.json')['beam04_signature']
    files = [Path(__file__),Path(__file__).with_name('ru_tree.py'),Path(__file__).with_name('lex_run.py'),
             ROOT/'graphs.json',ROOT/'manifest.csv',LOCAL/'phones.json',LOCAL/'proxy.json',
             LOCAL/'phone.npz',LOCAL/'context.npz']
    return digest(''.join(map(sha,files)))


def init():
    global proxy, manifest, current, uniform
    prior.init()
    current = uniform = None
    proxy = read(LOCAL/'proxy.json')
    manifest = dict(phones=read(LOCAL/'phones.json'))


def setup(tag):
    global uniform
    m = prior.model
    name,scale,pp,wp = GRID[tag]
    if name in ('phone','context'):
        with np.load(LOCAL/(name+'.npz')) as data:
            m = SimpleNamespace(pdf=m.pdf,phone=m.phone,silent=m.silent,start=0,
                                words={},cfg=dict(CFG),**data)
        m.weights = m.arcs[:,2].view('f4').copy()
        m.search_weights = m.weights
    else:
        m.cfg.update(CFG)
        if name in ('lex','g0'):
            if uniform is None:
                uniform = build(prior.vocab,[],0)
            start,raw = uniform
            if name=='lex':
                scale = 0
        else:
            with np.load(WORK/(name+'.npz')) as pack:
                start = int(pack['start'])
                raw = tuple(pack[f'arr_{i}'] for i in range(8))
        attach(m,start,raw,prior.vocab,scale,wp)
    m.manifest = manifest
    if pp:
        t = m.arcs[:,0]
        m.search_weights[(t>0)&(t%2==0)&~m.silent[t]] += pp
    d = Decoder(m,trace=True)
    assert d.params==(14,3000,200)
    decode(d,np.load(CACHE/'u001.npy'))
    return d


def batch(tag,items):
    global current, decoder
    if current!=tag:
        decoder = setup(tag)
        current = tag
    result = []
    for row in items:
        uid = row['uid']
        path = CACHE/(uid+'.npy')
        assert sha(path)==row['scores_sha256']
        pred,hyp,done,seconds,h = decode(decoder,np.load(path))
        e,s,d,i = edits(proxy[uid],pred)
        assert e==s+d+i and len(pred)==len(proxy[uid])+i-d
        we = edits(prior.refs[uid].split(),hyp.split())[0] if decoder.m.words else ''
        result.append(dict(tag=tag,uid=uid,S=s,D=d,I=i,hyp_phones=len(pred),word_errors=we,
                           unfinished=int(not done),decode_s=seconds,path_sha256=h,words_sha256=digest(hyp)))
    return result


def compare(tag,records):
    if tag not in ('g2','g3','g2s','g3s'):
        return 0
    name,scale,_,_ = GRID[tag]
    old = read(location((int(name[1]),round(10*scale),14,3000)))
    assert old['signature']==read(ROOT/'graphs.json')['beam04_signature']
    for x,y in zip(records,old['rows'],strict=True):
        assert x['uid']==y['uid'] and x['words_sha256']==y['fingerprint'],(tag,x['uid'])
        assert x['word_errors']==y['S']+y['D']+y['I'] and x['unfinished']==1-y['complete']
    return len(records)


def main():
    sig = signature()
    data = table(ROOT/'manifest.csv')
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for tag in GRID:
            file = LOCAL/(tag+'.json')
            old = read(file) if file.exists() else {}
            saved = {r['uid']:r for r in old['rows']} if old.get('signature')==sig else {}
            todo = [r for r in data if r['uid'] not in saved]
            print(tag,len(todo),flush=True)
            jobs = [pool.submit(batch,tag,todo[i:i+5]) for i in range(0,len(todo),5)]
            for job in as_completed(jobs):
                for row in job.result():
                    saved[row['uid']] = row
                atomic(file,dict(signature=sig,rows=[saved[r['uid']] for r in data if r['uid'] in saved]))
            compare(tag,read(file)['rows'])


if __name__=='__main__':
    main()
