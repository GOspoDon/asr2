"""Frame-synchronous HMM acceptors and log-domain sequence training."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp

from .context import contexts, lookup


@dataclass
class Graph:
    pdf: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    weights: np.ndarray
    initial: np.ndarray
    final: np.ndarray
    contexts: tuple | None = None
    factors: tuple | None = None


def hmm(labels, starts, ends, links, size, phone_lm=None):
    # A phone lasts Geometric(0.5) frames. A new phone costs log(size).
    n = len(labels)
    initial = np.full(n, -np.inf)
    final = np.full(n, -np.inf)
    initial[starts] = -np.log(size)
    final[ends] = np.log(0.5)
    src, dst = np.array([(i, i) for i in range(n)] + links).T
    weights = np.full(len(src), np.log(0.5 / size))
    weights[:n] = np.log(0.5)
    labels = np.asarray(labels)
    if phone_lm is not None:
        first, transition = phone_lm
        initial[starts] = np.log(first[labels[starts]])
        weights[n:] = np.log(0.5 * transition[labels[src[n:]], labels[dst[n:]]])
    return Graph(labels, src, dst, weights, initial, final)


def estimate_phone_bigram(sentences, lex, size, smoothing=1.0):
    """Smoothed phone-entry probabilities from canonical training pronunciations.

    Include both direct word joins and joins through optional silence.
    Duration self-loops are not phone entries and are not counted here.
    """
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("phone LM smoothing must be positive")
    first = np.full(size, smoothing, dtype=float)
    counts = np.full((size, size), smoothing, dtype=float)
    for words in sentences:
        parts = [lex[w][0] for w in words]
        first[0] += 0.5
        first[parts[0][0]] += 0.5
        counts[0, parts[0][0]] += 0.5
        for seq in parts:
            for a, b in zip(seq, seq[1:]):
                counts[a, b] += 1
        for left, right in zip(parts, parts[1:]):
            a, b = left[-1], right[0]
            counts[a, b] += 0.5
            counts[a, 0] += 0.5
            counts[0, b] += 0.5
        counts[parts[-1][-1], 0] += 0.5
    return first / first.sum(), counts / counts.sum(axis=1, keepdims=True)


def phone_loop(size, phone_lm=None):
    ids = list(range(size))
    return hmm(ids, ids, ids, [(i, j) for i in ids for j in ids], size, phone_lm)


def context_loop(lex, size, tree, phone_lm=None):
    """Phone loop over observed within-word contexts and legal boundary joins.

    Keep context identities separate from tied PDF identities. Entry weights
    match the numerator; this is a weighted acceptor, not a normalized LM
    over context states.
    """
    keys = sorted({(-1, 0, -1)} | {
        key for variants in lex.values() for pron in variants
        for key in contexts(pron)
    })
    starts = [i for i, key in enumerate(keys) if key[0] == -1]
    ends = [i for i, key in enumerate(keys) if key[2] == -1]
    by_pair = {}
    for i, (l, p, r) in enumerate(keys):
        by_pair.setdefault((l, p), []).append(i)
    links = []
    for i, (l, p, r) in enumerate(keys):
        targets = starts if r == -1 else by_pair.get((p, r), ())
        links.extend((i, j) for j in targets)
    g = hmm([k[1] for k in keys], starts, ends, links, size, phone_lm)
    g.contexts = tuple(keys)
    # All states ending in (p,r) have identical phone-entry arcs. All
    # destinations starting with (l,p) have identical incoming entries.
    # Factor their complete bipartite blocks, keeping duration arcs separate.
    left, right, blocks = {}, {}, {}
    source = np.array([left.setdefault(k[1:], len(left)) for k in keys])
    target = np.array([right.setdefault(k[:2], len(right)) for k in keys])
    for (i, j), weight in zip(links, g.weights[len(keys):]):
        blocks[source[i], target[j]] = weight
    u, v = np.array(list(blocks)).T
    g.factors = source, target, u, v, np.array(list(blocks.values()))
    g.pdf = np.asarray([lookup(tree, key) for key in keys], dtype=np.int32)
    return g


def transcript(words, lex, size, phone_lm=None, tree=None):
    # Parallel pronunciation chains, with an optional silence at each word boundary.
    labels, links = [0], []
    keys = [(-1, 0, -1)]
    prev = starts = [0]
    for k, w in enumerate(words):
        ends = []
        for pron in lex[w]:
            begin = len(labels)
            labels.extend(pron)
            keys.extend(contexts(pron))
            links.extend((i, begin) for i in prev)
            if k == 0:
                starts = starts + [begin]
            links.extend((i, i + 1) for i in range(begin, len(labels) - 1))
            ends.append(len(labels) - 1)
        links.extend((i, len(labels)) for i in ends)
        prev = ends + [len(labels)]
        labels.append(0)
        keys.append((-1, 0, -1))
    graph = hmm(labels, starts, prev, links, size, phone_lm)
    graph.contexts = tuple(keys)
    if tree is not None:
        graph.pdf = np.asarray([lookup(tree, key) for key in keys], dtype=np.int32)
    return graph


@njit(cache=True)
def _best(emit, src, dst, weights, initial, final):
    frames, states = emit.shape
    back = np.full((frames, states), -1, np.int32)
    cost = initial + emit[0]
    for t in range(1, frames):
        nxt = np.full(states, -np.inf)
        for a in range(len(src)):
            value = cost[src[a]] + weights[a]
            j = dst[a]
            if value > nxt[j]:
                nxt[j] = value
                back[t, j] = a
        cost = nxt + emit[t]
    cost += final
    j = np.argmax(cost)
    if not np.isfinite(cost[j]):
        raise ValueError("no complete Viterbi alignment")
    path = np.empty(frames, np.int32)
    boundaries = np.ones(frames, np.bool_)
    for t in range(frames - 1, -1, -1):
        path[t] = j
        if t:
            a = back[t, j]
            # hmm() puts the duration self-loops before all phone entries.
            boundaries[t] = a >= states
            j = src[a]
    return path, boundaries


def viterbi(scores, graph, prior=None, return_states=False):
    g = graph
    emit = scores[:, g.pdf]
    if prior is not None:
        emit += prior
    path, starts = _best(emit, g.src, g.dst, g.weights, g.initial, g.final)
    return (path if return_states else g.pdf[path]), starts


def anchored_labels(scores, samples, words, lex, width, refine, return_states=False,
                    tree=None, phone_lm=None):
    """Regularize progress in phone units, discounting quiet frames."""
    size = len(tree["roots"]) if tree is not None else scores.shape[1]
    graph = transcript(words, lex, size, phone_lm, tree)
    windows = np.lib.stride_tricks.sliding_window_view(samples, 400)[::480]
    rms = np.sqrt(np.mean(windows.astype(float) ** 2, axis=1))
    level = 20 * np.log10((rms + 1) / (np.percentile(rms, 95) + 1))
    speech = np.clip((level + 38) / 18, 0, 1)
    mass = 0.02 + speech
    lengths = [len(lex[w][0]) for w in words]
    progress = (mass.cumsum() - 0.5 * mass) * sum(lengths) / mass.sum()
    centers = [0.0]
    cursor = 0
    for w, n in zip(words, lengths):
        for pron in lex[w]:
            centers.extend(cursor + (np.arange(len(pron)) + 0.5) * n / len(pron))
        cursor += n
        centers.append(cursor)
    prior = -0.5 * ((progress[:, None] - centers) / width) ** 2
    prior[:, graph.pdf == 0] += 4 - 8 * speech[:, None]
    # Remove the utterance-wide class bias so a common vowel cannot occupy
    # almost the whole utterance just by having the largest output bias.
    evidence = scores - scores.mean(axis=0) if refine else np.zeros_like(scores)
    path = viterbi(evidence, graph, prior, return_states=return_states)[0]
    return (graph, path) if return_states else path


def forward_backward_reference(scores, graph):
    """Return log Z and its derivative with respect to the frame scores."""
    g = graph
    emit = scores[:, g.pdf]
    alpha = np.full(emit.shape, -np.inf)
    alpha[0] = g.initial + emit[0]
    for t in range(1, len(scores)):
        np.logaddexp.at(alpha[t], g.dst, alpha[t - 1, g.src] + g.weights)
        alpha[t] += emit[t]
    z = logsumexp(alpha[-1] + g.final)
    if not np.isfinite(z):
        raise ValueError("no complete alignment, check duration and transcript")
    beta = g.final
    post = np.zeros_like(scores)
    for t in reversed(range(len(scores))):
        np.add.at(post[t], g.pdf, np.exp(alpha[t] + beta - z))
        if t:
            nxt = np.full_like(beta, -np.inf)
            np.logaddexp.at(nxt, g.src, g.weights + (beta + emit[t])[g.dst])
            beta = nxt
    return z, post


@njit(cache=True)
def _logadd(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    return max(a, b) + np.log1p(np.exp(-abs(a - b)))


@njit(cache=True)
def _fb(scores, pdf, src, dst, weights, initial, final):
    frames, states = len(scores), len(pdf)
    alpha = np.full((frames, states), -np.inf)
    for j in range(states):
        alpha[0, j] = initial[j] + scores[0, pdf[j]]
    for t in range(1, frames):
        for a in range(len(src)):
            j = dst[a]
            alpha[t, j] = _logadd(alpha[t, j], alpha[t-1, src[a]] + weights[a])
        for j in range(states):
            alpha[t, j] += scores[t, pdf[j]]
    z = -np.inf
    for j in range(states):
        z = _logadd(z, alpha[-1, j] + final[j])
    if not np.isfinite(z):
        raise ValueError("no complete alignment, check duration and transcript")
    beta = final.copy()
    post = np.zeros_like(scores)
    for t in range(frames-1, -1, -1):
        for j in range(states):
            post[t, pdf[j]] += np.exp(alpha[t, j] + beta[j] - z)
        if t:
            nxt = np.full(states, -np.inf)
            for a in range(len(src)):
                i, j = src[a], dst[a]
                nxt[i] = _logadd(nxt[i], weights[a] + beta[j] + scores[t, pdf[j]])
            beta = nxt
    return z, post


@njit(cache=True)
def _propagate(x, source, target, u, v, weights):
    a = np.full(len(x), -np.inf)
    b = np.full(len(x), -np.inf)
    for i, group in enumerate(source):
        a[group] = _logadd(a[group], x[i])
    for k in range(len(u)):
        b[v[k]] = _logadd(b[v[k]], a[u[k]] + weights[k])
    for i, group in enumerate(target):
        a[i] = _logadd(x[i] + np.log(0.5), b[group])
    return a


@njit(cache=True)
def _context_fb(scores, pdf, initial, final, factors):
    source, target, u, v, weights = factors
    alpha = np.empty((len(scores), len(pdf)))
    alpha[0] = initial + scores[0, pdf]
    for t in range(1, len(scores)):
        alpha[t] = _propagate(alpha[t-1], source, target, u, v, weights) + scores[t, pdf]
    z = -np.inf
    for j in range(len(pdf)):
        z = _logadd(z, alpha[-1, j] + final[j])
    if not np.isfinite(z):
        raise ValueError("no complete alignment")
    post = np.zeros_like(scores)
    beta = final
    for t in range(len(scores)-1, -1, -1):
        for j in range(len(pdf)):
            post[t, pdf[j]] += np.exp(alpha[t, j] + beta[j] - z)
        if t:
            beta = _propagate(beta + scores[t, pdf], target, source, v, u, weights)
    return z, post


def forward_backward(scores, graph):
    """Sparse log-domain forward-backward without per-frame arc temporaries."""
    g = graph
    if g.factors is not None:
        return _context_fb(np.asarray(scores, dtype=np.float64), g.pdf,
                           g.initial, g.final, g.factors)
    return _fb(np.asarray(scores, dtype=np.float64), g.pdf, g.src, g.dst,
               g.weights, g.initial, g.final)


def lf_mmi(scores, numerator, denominator):
    num, a = forward_backward(scores, numerator)
    den, b = forward_backward(scores, denominator)
    return (den - num) / len(scores), (b - a) / len(scores)


def cross_entropy(scores, labels):
    logp = scores - logsumexp(scores, axis=1, keepdims=True)
    index = np.arange(len(scores)), labels
    grad = np.exp(logp)
    grad[index] -= 1
    return -logp[index].mean(), grad / len(scores)


def bootstrap(words, lex, frames):
    # Use the first pronunciation if possible, otherwise the shortest feasible one.
    parts = [lex[w][0] for w in words]
    if sum(map(len, parts)) > frames:
        parts = [min(lex[w], key=len) for w in words]
    ids = [p for seq in parts for p in seq]
    if len(ids) > frames:
        raise ValueError("fewer output frames than mandatory phones")
    if frames >= len(ids) + 2:
        ids = [0] + ids + [0]
    return np.asarray(ids)[np.arange(frames) * len(ids) // frames]
