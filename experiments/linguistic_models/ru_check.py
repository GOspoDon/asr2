"""Audit actual compiled arcs and force a three-frame example through Decoder."""
import numpy as np
from . import ru_run
from .ru_tree import KIT, ROOT, LOCAL, Reader, parse, lookup, dump, read


def check():
    ru_run.init()
    symbols = {int(i):s for s,i in (x.split() for x in
               (KIT/'graph/phones.txt').read_text('utf8').splitlines())}
    r = Reader(KIT/'tree')
    r.token('ContextDependency')
    assert (r.number(),r.number())==(2,1)
    r.token('ToPdf')
    tree = parse(r)
    result = {}
    for name in ('phone','context'):
        dec = ru_run.setup(name)
        m = dec.m
        n = 1 if name=='phone' else 203
        ends = set(np.flatnonzero(np.isfinite(m.final)))
        src = np.repeat(np.arange(len(m.final)),np.diff(m.offsets))
        np.testing.assert_allclose(m.weights,np.log(2))
        seen = set()
        for a,t,h,b in zip(src[::2],m.arcs[::2,0],m.arcs[::2,3],m.arcs[1::2,3],strict=True):
            assert t%2 and h>=n
            start = m.offsets[h]
            assert m.offsets[h+1]==start+2 and m.arcs[start,0]==t
            assert m.arcs[start,3]==h and m.arcs[start+1,3]==b
            if a>=n:
                assert a==h
                continue
            c = m.phone[t]
            assert c==1 or c>10
            if name=='context':
                assert b==c and m.pdf[t]==lookup(tree,a,c,1) and m.pdf[t+1]==lookup(tree,a,c,0)
                assert (a in ends)==(c==1 or symbols[c][-1] in 'BS')
                assert (b in ends)==(c==1 or symbols[c][-1] in 'ES')
                seen.add((a,int(c)))
            else:
                assert b==0
                seen.add(int(t))
        np.testing.assert_array_equal(m.arcs[1::2,0],m.arcs[::2,0]+1)
        assert len(seen)==read(ROOT/'graphs.json')[name]['edges']
        result[name+'_edges'] = len(seen)
    # Force silence, then hold and exit on a single-phone vowel.
    scores = np.full((3,2112),-100.,'f4')
    for row,(l,c,k) in zip(scores,[(0,1,0),(1,14,1),(1,14,0)]):
        row[lookup(tree,l,c,k)] = 0
    pred,words,done,_,_ = ru_run.decode(dec,scores)
    assert done and pred==['a'] and not words
    result['synthetic_trace'] = pred
    result['canonical_phones'] = len(set(read(LOCAL/'phones.json')[11:]))
    dump(ROOT/'checks.json',result)


if __name__=='__main__':
    check()
