"""Audit structural invariants, the actual decoder trace and the LM arithmetic."""
import numpy as np
from ruasr2.decoder import Decoder
from .lex_run import model, decode
from .lex_prepare import LOCAL, DEST, dump, read, sha, WORK
from .language import validate
from ruasr2 import Model
from ruasr2.context import contexts, lookup
from scripts.probe_hclg import check_topology, SMALL, RU
from .lex_prepare import CUSTOM


def audit_russian():
    check_topology()
    m, ru = Model(SMALL), Model(RU)
    np.testing.assert_array_equal(m.pdf,ru.pdf)
    np.testing.assert_array_equal(m.phone,ru.phone)
    tid = m.arcs[:,0]
    odd = tid%2 == 1
    src = np.repeat(np.arange(len(m.final)), np.diff(m.offsets))
    np.testing.assert_array_equal(src[odd],m.arcs[odd,3])
    pairs = set(zip(m.pdf[1:],m.phone[1:]))
    from collections import Counter
    counts = Counter(p for p,c in pairs)
    return dict(tids=len(m.pdf)-1,phones=len(set(m.phone[1:])),pdfs=len(counts),
                ambiguous=sum(n>1 for n in counts.values()),states=len(m.final),
                arcs=len(tid),labels=len(set(tid)),odd_loops=int(odd.sum()))


def verify_contexts(m, src, dst, tid, even, terminals, first_hold):
    # Reconstruct each complete PDF chain independently from the compiled trie.
    tree = read(CUSTOM/'tree.json')
    direct = even[src[even]<first_hold]
    assert len(set(dst[direct])) == len(direct) == first_hold-1
    incoming = np.zeros(first_hold,dtype=int)
    incoming[dst[direct]] = direct
    observed = {}
    for node in terminals:
        pdfs = []
        while node:
            i = incoming[node]
            pdfs.append(int(m.pdf[tid[i]]))
            node = src[i]
        pdfs.reverse()
        for triple,pdf in zip(contexts([int(m.phone[2*p+2])-1 for p in pdfs]),pdfs):
            if triple not in observed:
                observed[triple] = lookup(tree,triple)
            assert pdf == observed[triple]
    loop = model('context')
    labels = loop.arcs[:,0]
    sources = np.repeat(np.arange(len(loop.final)), np.diff(loop.offsets))
    limit = min(sources[labels%2==1][sources[labels%2==1]==loop.arcs[labels%2==1,3]])
    actual = [(s,int(d),int(m.pdf[t])) for s,(t,_,_,d) in zip(sources,loop.arcs)
              if s<limit and t>2 and t%2==0]
    # Each nonboundary state has exactly one previous and one next central phone.
    left,right = {},{}
    for s,d,p in actual:
        c = int(m.phone[2*p+2])-1
        if s:
            assert right.setdefault(s,c)==c
        if d:
            assert left.setdefault(d,c)==c
    assert len(set(zip([left[i] for i in range(1,limit)],
                       [right[i] for i in range(1,limit)])))==limit-1
    decoded = {(left.get(s,-1),int(m.phone[2*p+2])-1,right.get(d,-1)):p for s,d,p in actual}
    assert decoded == observed and len(actual)==len(observed)
    return len(observed)


def check():
    out = {'language':validate(),'russian':audit_russian()}
    for n,h in read(DEST/'graphs.json')['lm_sha256'].items():
        assert sha(WORK/f'g{n}.npz') == h
    for tag in ('phone','phone_p','context','lex'):
        m = model(tag)
        a = m.arcs
        src = np.repeat(np.arange(len(m.final)), np.diff(m.offsets))
        tid,word,_,dst = a.T
        assert np.all((tid==0) == (word>0))
        assert np.all(dst[word>0]==0)
        assert np.flatnonzero(tid==2).tolist()==[0] and src[0]==dst[0]==0
        # Compare odd entry and odd self-loop against their corresponding exits.
        odd = np.flatnonzero(tid%2==1)
        even = np.flatnonzero((tid>2)&(tid%2==0))
        np.testing.assert_array_equal(src[odd],src[even])
        np.testing.assert_array_equal(tid[odd]+1,tid[even])
        np.testing.assert_allclose(m.weights[even], np.log(2)+int(tag=='phone_p'))
        np.testing.assert_allclose(m.weights[odd], np.log(2))
        hold = odd[src[odd]==dst[odd]]
        entry = odd[src[odd]!=dst[odd]]
        assert len(hold)==len(entry)
        np.testing.assert_array_equal(np.sort(dst[entry]),src[hold])
        np.testing.assert_array_equal(tid[entry],tid[m.offsets[dst[entry]]])
        if tag.startswith('phone'):
            d = Decoder(m,trace=True)
            test = np.full((4,1500),-100.,'f4')
            test[np.arange(4),[0,1,1,0]] = 0
            pred,_,done,_,_ = decode(d,test)
            assert done and pred == [m.manifest['phones'][m.phone[4]]]*(1 if tag=='phone_p' else 2)
            out[tag+'_two_frames'] = pred
        if tag=='lex':
            out['verified_triples'] = verify_contexts(m,src,dst,tid,even,src[word>0],src[hold].min())
            np.testing.assert_array_equal(np.sort(word[word>0]),sorted(m.words))
            # Recover a potential from direct exits in trie depth order.
            delta = np.load(LOCAL/'delta.npy')
            phi = np.zeros(len(m.final))
            done = np.zeros(len(m.final),bool)
            done[0] = True
            todo = np.flatnonzero((src<src[hold].min())&(tid>2))
            while len(todo):
                known = done[src[todo]]
                assert known.any()
                j = todo[known]
                phi[dst[j]] = phi[src[j]]+delta[j]
                done[dst[j]] = True
                todo = todo[~known]
            assert done.all()
            err = abs(phi[dst]-phi[src]-delta).max()
            assert err < 1e-5
            out.update(max_potential_residual=float(err),labels=len(m.words),
                       homophone_excess=int(sum(word>0)-len(set(src[word>0]))))
    dump(DEST/'checks.json',out)


if __name__ == '__main__':
    check()
