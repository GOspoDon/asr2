"""Build the common custom250h inputs and three search graphs for 05."""
import random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from ruasr2 import Model
from ruasr2.context import contexts, lookup, pdf_parents
from ruasr2.g2p import g2p_word
from .prepare import BASE, RU, CACHE, OUT, norm, sha, dump, csvout, table
from .report import read
from .scale_run import WORK, TRAIN, PREV, table as rows

LOCAL = CACHE/'lex'
DEST = OUT.parent/'05_lexicon_constraints'
CUSTOM = Path('models/custom250h')


def inputs():
    m = Model(CUSTOM)
    phones = m.manifest['phones'][1:]
    tree = read(CUSTOM/'tree.json')
    parents = pdf_parents(tree)
    np.testing.assert_array_equal(m.pdf[1:], np.repeat(np.arange(1500), 2))
    np.testing.assert_array_equal(m.phone[1:], np.repeat(parents+1, 2))
    np.testing.assert_array_equal(m.silent[1:], np.repeat(parents == 0, 2))
    assert np.flatnonzero(parents == 0).tolist() == [0]
    np.savez(LOCAL/'tid.npz', pdf=m.pdf, phone=m.phone, silent=m.silent)
    dump(LOCAL/'phones.json', m.manifest['phones'])
    manifest = rows(OUT/'dataset_manifest.csv')
    refs = read(CACHE/'refs.json')
    rng = random.Random(42)
    proxy = {}
    for folder, size in [('dev',50), ('test',60), ('E12/dev',20), ('E12/test',20)]:
        root = BASE/'data'/folder
        text, paths = table(root/'text'), table(root/'wav.scp')
        for key in rng.sample(sorted(text), size):
            row = manifest[len(proxy)]
            uid = row['uid']
            path = root/paths[key]
            assert sha(path) == row['audio_sha256'] and norm(text[key]) == refs[uid]
            proxy[uid] = [p for w in refs[uid].split() for p in g2p_word(w)]
            assert set(proxy[uid]) <= set(phones[1:]) and proxy[uid]
            x, sr = sf.read(path)
            if x.ndim == 2:
                x = x.mean(axis=1)
            pcm = np.clip(np.rint(resample_poly(x,16000,sr)*32768),-32768,32767).astype('i2')
            assert len(pcm)/16000 == float(row['seconds'])
            scores = m.acoustic_scores(pcm)
            assert scores.shape[1] == len(parents) and np.isfinite(scores).all()
            file = LOCAL/(uid+'.npy')
            np.save(file, scores)
            row.update(scores_sha256=sha(file), frames=len(scores), phones=len(proxy[uid]))
    assert len(proxy) == len(manifest) == 150
    dump(LOCAL/'proxy.json', proxy)
    csvout(DEST/'manifest.csv', manifest)
    return phones, tree


def graph(name, nodes, edges, ends=(), potential=None):
    a,b,p = np.asarray(edges, dtype='i4').T
    h = np.arange(nodes, nodes+len(a), dtype='i4')
    odd = 2*p+1
    # Consume first frame directly. Each phone has zero or more holds and one exit.
    src = np.concatenate(([0], a,a,h,h,[s for s,w in ends])).astype('i4')
    arcs = np.zeros((len(src),4), 'i4')
    arcs[0,0] = 2
    k = 1+4*len(a)
    arcs[1:k,0] = np.concatenate((odd,odd+1,odd,odd+1))
    arcs[1:k,3] = np.concatenate((h,b,h,b))
    arcs[k:,1] = [w for s,w in ends]
    arcs[:k,2].view('f4')[:] = np.log(2)
    order = np.argsort(src, kind='stable')
    offset = np.bincount(src, minlength=nodes+len(h)).cumsum()
    np.save(LOCAL/(name+'_offsets.npy'), np.r_[0,offset].astype('i4'))
    np.save(LOCAL/(name+'_arcs.npy'), arcs[order])
    if potential is not None:
        phi = np.r_[potential,potential[b]]
        np.save(LOCAL/'delta.npy', (phi[arcs[:,3]]-phi[src])[order].astype('f4'))
    return dict(states=len(offset), arcs=len(src))


def graphs(phones, tree):
    assert sha(TRAIN) == rows(PREV/'training_sets.csv')[-1]['sha256']
    hashes = {}
    for n in (2,3):
        file = WORK/f'g{n}.npz'
        hashes[str(n)] = sha(file)
        assert hashes[str(n)] == read(file.with_suffix('.json'))['sha256']
        with np.load(file) as data:
            labels = data['arr_3'][:data['arr_1'][1]]
            if n == 2:
                vocab = set(map(int, labels))
            assert vocab == set(labels)
    words = {int(i):w for w,i in (r.split() for r in (RU/'words.txt').read_text('utf8').splitlines())
             if int(i) in vocab}
    assert len(words) == 249998
    dump(LOCAL/'words.json', words)
    lex = {}
    for line in (CUSTOM/'lexicon.txt').read_text('utf8').splitlines():
        w,*pron = line.split()
        lex.setdefault(w,pron)
    children, counts, ends, seen = {}, [0], [], {}
    direct = 0
    for wid,w in sorted(words.items()):
        pron = lex.get(w)
        if pron:
            direct += 1
        else:
            pieces = ['мягкий','знак'] if w == 'ь' else norm(w).split()
            pron = [p for part in pieces for p in g2p_word(part)]
        assert pron and 'sil' not in pron, w
        node = 0
        for triple in contexts([phones.index(p) for p in pron]):
            if triple not in seen:
                seen[triple] = lookup(tree,triple)
            pdf = seen[triple]
            assert pdf > 0
            node = children.setdefault((node,pdf),len(children)+1)
            if node == len(counts):
                counts.append(0)
            counts[node] += 1
        ends.append((node,wid))
    counts[0] = len(words)+1
    potential = np.log(counts[0]/np.array(counts))
    trie = graph('lex',len(counts),[(a,b,p) for (a,p),b in children.items()],ends,potential)
    states, edges = {}, []
    for (l,c,r),p in sorted(seen.items()):
        a = 0 if l == -1 else states.setdefault((l,c),len(states)+1)
        b = 0 if r == -1 else states.setdefault((c,r),len(states)+1)
        edges.append((a,b,p))
    context = graph('context',len(states)+1,edges)
    free = graph('phone',1,[(0,0,p) for p in range(1,1500)])
    dump(DEST/'graphs.json', dict(lex=trie,context=context,phone=free,contexts=len(seen),
         context_pdfs=len(set(seen.values())),native=direct,extended=len(words)-direct,
         train_sha256=sha(TRAIN),lm_sha256=hashes,proxy_sha256=sha(LOCAL/'proxy.json'),
         model={f:sha(CUSTOM/f) for f in ('manifest.json','tree.json','lexicon.txt')}))


if __name__ == '__main__':
    LOCAL.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    with threadpool_limits(1):
        graphs(*inputs())
