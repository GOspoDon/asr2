"""Сменные таблицы для ruasr2.openfst.match. Ноль — BOS, -1 — EOS."""
import math
from collections import Counter, defaultdict
import numpy as np
from ruasr2.openfst import header, unpack, reachability, match

EOS = -1


def vocabulary(m):
    return sorted(int(i) for i in np.unique(m.arcs[:, 1])
                  if i and m.words[i] not in {"!SIL", "[unk]", "#0", "</s>"})


def build(vocab, sentences, order, alpha=10.):
    if order not in range(4) or alpha <= 0:
        raise ValueError("order/alpha")
    rows = defaultdict(Counter)
    rows[()]
    if order:
        for words in sentences:
            history = (0,)
            for w in (*words, EOS):
                rows[()][w] += 1
                for length in range(1, min(order-1, len(history))+1):
                    rows[history[-length:]][w] += 1
                history = (history[-1], w)
    # Обратное дерево историй. Дети имеют общий суффикс.
    histories = sorted(rows, key=lambda h: (len(h), h[::-1]))
    idx = {h:i for i,h in enumerate(histories)}
    parent = np.array([idx[h[1:]] if h else -1 for h in histories], 'i8')
    tree = np.r_[1, 1 + np.bincount(parent[1:], minlength=len(rows)).cumsum()]
    context = np.array([h[0] if h else -1 for h in histories], 'i4')
    totals = {h:sum(row.values()) for h,row in rows.items()}

    def prob(h, w):
        lower = prob(h[1:], w) if h else 1/(len(vocab)+1)
        return (rows[h][w]+alpha*lower)/(totals[h]+alpha)

    labels, costs, spans, final, bo = [], [], [0], [], []
    for h in histories:
        final.append(-math.log(prob(h, EOS)))
        bo.append(math.log1p(totals[h]/alpha) if h else math.inf)
        for w in sorted(rows[h]) if h else vocab:
            if w != EOS:
                labels.append(w)
                costs.append(-math.log(prob(h,w)))
        spans.append(len(labels))
    lm = (tree, np.array(spans,'i8'), context, np.array(labels,'i4'),
          np.array(bo,'f'), np.array(costs,'f'), parent, np.array(final,'f'))
    return idx.get((0,), 0), lm


def scaled(lm, scale, word_cost):
    if not math.isfinite(scale) or scale < 0 or not math.isfinite(word_cost):
        raise ValueError("scale/cost")
    t,f,c,l,b,w,p,e = lm
    backoff = b.copy()
    backoff[1:] *= scale
    return t,f,c,l,backoff,w*scale+word_cost,p,e*scale


def attach(m, start, lm, vocab, scale=1., word_cost=0.):
    n = len(m.final)
    m.start = m.start % n + start*n
    m.lm = scaled(lm, scale, word_cost)
    with (m.directory/'graph/HCLr.fst').open('rb') as f:
        header(f,'olabel_lookahead')
        unpack(f,'I')
        header(f,'const')
        f.seek(20*n+16*len(m.arcs)+5, 1)
        last,count = unpack(f,'iq')
        assert count == n and last > max(vocab)
        table = np.fromfile(f,'<i4')
    mass = np.zeros(last+1)
    mass[vocab] = mass[last] = 1/(len(vocab)+1)
    phi = reachability(table, np.r_[0.,mass.cumsum()], n)
    phi = (phi-phi[m.start % n])*scale
    m.search_weights = m.weights + (phi[m.arcs[:,3]] - np.repeat(phi,np.diff(m.offsets)))
    m.search_final = m.final - phi


def validate():
    # Корпус A B / A A. P(A)=4/9, P(B)=2/9, P(EOS)=3/9.
    checks = {}
    for k in range(4):
        s,lm = build([1,2], [[1,2],[1,1]], k, 3.)
        err = max(abs(sum(math.exp(-match(lm,i,w)[1]) for w in (1,2))
                      + math.exp(-e)-1) for i,e in enumerate(lm[-1]))
        assert err < 1e-6
        checks[k] = float(err)
    # BOS,A -> B: (1+3*(1+3*2/9)/6)/5 = 11/30
    # A,B -> EOS: (1+3*(1+3*3/9)/4)/4 = 5/8
    expected = -math.log((2+3*4/9)/5 * (11/30) * (5/8))
    def path(t):
        a,x = match(t,s,1)
        b,y = match(t,a,2)
        return float(x+y+float(t[-1][b]))
    actual = path(lm)
    assert abs(actual-expected)<1e-6
    assert abs(path(scaled(lm,1.5,.4))-(1.5*expected+.8))<1e-6
    assert abs(math.exp(-match(lm,s,2)[1])-2/15)<1e-6
    phi = [0., 2., -1.]
    pushed = actual + (phi[1]-phi[0]) + (phi[2]-phi[1]) - phi[2]
    assert abs(pushed-expected)<1e-6
    return dict(max_mass_error=checks,manual=expected,computed=actual,pushed=pushed)
