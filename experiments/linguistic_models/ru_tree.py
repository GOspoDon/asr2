"""06: verify Kaldi left-context tree and compile two nonlexical loops."""
from pathlib import Path
import numpy as np
from ruasr2.kaldi import Reader, transitions
from ruasr2.g2p import g2p_word
from .prepare import CACHE, RU, OUT, SMALL, sha, dump, csvout
from .report import read
from .scale_run import table
from .beam_run import signature

KIT = Path('models/vosk-model-ru-0.22-compile/exp/chain/tdnn')
ROOT = OUT.parent/'06_russian_tree'
LOCAL = CACHE/'ru_tree'


def parse(r):
    tag = r.token()
    if tag == 'CE':
        return r.number()
    assert tag == 'SE'
    k, subset = r.number(), set(r.ints())
    assert k in (-1,0,1)
    r.token('{')
    yes,no = parse(r),parse(r)
    r.token('}')
    return k,subset,yes,no


def lookup(node, left, central, cls):
    while isinstance(node,tuple):
        key,subset,yes,no = node
        node = yes if (left,central,cls)[key] in subset else no
    return node


def compile_loop(name, edges, boundary):
    # Edges are (previous state, odd TID, destination after exit).
    # All occurrences of a TID share a hold state since they have the same continuation.
    holds, arcs = {}, []
    for a,t,b in edges:
        assert t%2 == 1
        if t not in holds:
            h = len(boundary)+len(holds)
            holds[t] = h,b
            arcs.extend([(h,t,h),(h,t+1,b)])
        h,end = holds[t]
        assert end == b
        arcs.extend([(a,t,h),(a,t+1,b)])
    src,tid,dst = np.array(sorted(arcs),dtype='i4').T
    final = np.full(len(boundary)+len(holds),np.inf,'f4')
    final[np.flatnonzero(boundary)] = 0
    data = np.zeros((len(src),4),'i4')
    data[:,0],data[:,3] = tid,dst
    data[:,2].view('f4')[:] = np.log(2)
    offsets = np.r_[0,np.bincount(src,minlength=len(final)).cumsum()].astype('i4')
    np.savez(LOCAL/(name+'.npz'),arcs=data,offsets=offsets,final=final)
    return dict(states=len(final),arcs=len(src),pairs=len(holds),edges=len(edges))


def prepare():
    ROOT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    sig = signature()
    r = Reader(KIT/'tree')
    r.token('ContextDependency')
    assert (r.number(),r.number()) == (2,1)
    r.token('ToPdf')
    tree = parse(r)
    r.token('EndContextDependency')
    pdf,ph = transitions(Reader(KIT/'final.mdl'))
    with np.load(RU/'transition.npz') as tr:
        np.testing.assert_array_equal(pdf,tr['pdf'])
        np.testing.assert_array_equal(ph,tr['phone'])
    np.testing.assert_array_equal(ph[1::2],ph[2::2])
    ids = {(ph[t],pdf[t],pdf[t+1]):t for t in range(1,len(ph),2)}
    chosen = {(l,c):ids[c,lookup(tree,l,c,1),lookup(tree,l,c,0)]
              for l in range(203) for c in range(1,203)}
    assert len(set(chosen.values())) == len(ids) == 4927
    symbols = {int(i):s for s,i in (line.split() for line in
               (KIT/'graph/phones.txt').read_text('utf8').splitlines())}
    def canonical(s):
        base = s.split('_')[0].rstrip('01')
        return 'ts' if base=='c' else base
    phones = [canonical(symbols[i]) for i in range(203)]
    dump(LOCAL/'phones.json',phones)
    refs = read(CACHE/'refs.json')
    proxy = {u:[p for w in text.split() for p in g2p_word(w)] for u,text in refs.items()}
    assert set(sum(proxy.values(),[])) == set(phones[11:])
    dump(LOCAL/'proxy.json',proxy)
    assert sha(LOCAL/'proxy.json') == read(OUT.parent/'05_lexicon_constraints/graphs.json')['proxy_sha256']
    manifest = table(OUT/'dataset_manifest.csv')
    for row in manifest:
        uid = row['uid']
        x = np.load(CACHE/(uid+'.npy'),mmap_mode='r')
        assert x.shape[1]==2112
        row.update(phones=len(proxy[uid]),frames=len(x))
    csvout(ROOT/'manifest.csv',manifest)
    # Ordinary silence only. GBG and lexicalized noise are not free acoustic shortcuts.
    allowed = [0,1,*range(11,203)]
    end = [i in (0,1) or symbols[i][-1] in 'ES' for i in range(203)]
    context = [(l,chosen[l,c],c) for l in allowed for c in allowed[1:]
               if end[l] == (c==1 or symbols[c][-1] in 'BS')]
    free = [(0,t,0) for t in ids.values() if ph[t]==1 or ph[t]>10]
    paths = [KIT/'tree', KIT/'graph/phones.txt', KIT/'final.mdl', RU/'transition.npz',
             SMALL/'graph/HCLr.fst',LOCAL/'proxy.json']
    dump(ROOT/'graphs.json',dict(beam04_signature=sig,contexts_checked=len(chosen),pairs=len(ids),
        phone=compile_loop('phone',free,[True]),context=compile_loop('context',context,end),
        hashes={f.name:sha(f) for f in paths}))


if __name__=='__main__':
    prepare()
