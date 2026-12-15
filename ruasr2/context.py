"""Within-word triphone tying using diagonal Gaussian split likelihoods."""

from dataclasses import dataclass

import numpy as np

BOUNDARY = -1


def contexts(pron):
    return [(pron[i-1] if i else BOUNDARY, p,
             pron[i+1] if i+1 < len(pron) else BOUNDARY)
            for i, p in enumerate(pron)]


@dataclass
class Stats:
    count: int
    total: np.ndarray
    square: np.ndarray

    @classmethod
    def from_frames(cls, frames):
        x = np.asarray(frames, dtype=np.float64)
        if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("expected nonempty finite frame matrix")
        return cls(len(x), x.sum(axis=0), (x*x).sum(axis=0))

    def __add__(self, other):
        return Stats(self.count + other.count, self.total + other.total,
                     self.square + other.square)

    def likelihood(self, floor):
        var = np.maximum(self.square/self.count -
                         (self.total/self.count)**2, floor)
        # Maximized diagonal Gaussian likelihood, including variance flooring.
        residual = np.maximum(self.square - self.total**2/self.count, 0)
        return float(-0.5 * (self.count*np.log(2*np.pi*var)
                            + residual/var).sum())


def pool(keys, stats):
    result = stats[keys[0]]
    for key in keys[1:]:
        result = result + stats[key]
    return result


def fit_tree(stats, phone_count, max_pdfs=500, min_frames=100,
             min_gain=0.0, variance_floor=1e-4, groups=()):
    """Greedy global best split; every central phone has a fallback root.

    Questions test left/right membership in singleton or supplied phone groups.
    Returns a JSON-compatible tree with contiguous leaf PDF IDs.
    """
    if not (0 < phone_count <= max_pdfs and min_frames > 0
            and min_gain >= 0 and variance_floor > 0):
        raise ValueError("invalid tree configuration")
    for key, value in stats.items():
        l, p, r = key
        if not (0 <= p < phone_count and -1 <= l < phone_count
                and -1 <= r < phone_count and value.count > 0):
            raise ValueError("invalid context statistics")
    sets = sorted({(p,) for p in range(-1, phone_count)}
                  | {tuple(sorted(set(g))) for g in groups if g})
    questions = [(side, group) for side in (0, 2) for group in sets]
    roots = [{"pdf": p} for p in range(phone_count)]
    leaves = [(roots[p], sorted(k for k in stats if k[1] == p))
              for p in range(phone_count)]

    def candidate(keys):
        if not keys or keys[0][1] == 0:
            return None
        parent = pool(keys, stats)
        if parent.count < 2*min_frames:
            return None
        base = parent.likelihood(variance_floor)
        best = None
        for side, group in questions:
            yes = [k for k in keys if k[side] in group]
            no = [k for k in keys if k[side] not in group]
            if not yes or not no:
                continue
            a, b = pool(yes, stats), pool(no, stats)
            if min(a.count, b.count) < min_frames:
                continue
            gain = a.likelihood(variance_floor) + b.likelihood(variance_floor) - base
            if gain > min_gain and (best is None or gain > best[0]):
                best = (gain, side, group, yes, no)
        return best

    candidates = [candidate(keys) for _, keys in leaves]
    while len(leaves) < max_pdfs:
        valid = [i for i, c in enumerate(candidates) if c is not None]
        if not valid:
            break
        i = max(valid, key=lambda j: candidates[j][0])
        node, _ = leaves[i]
        _, side, group, yes, no = candidates[i]
        left, right = {"pdf": node["pdf"]}, {"pdf": len(leaves)}
        node.clear()
        node.update(side=side, group=list(group), yes=left, no=right)
        leaves[i] = (left, yes)
        leaves.append((right, no))
        candidates[i] = candidate(yes)
        candidates.append(candidate(no))
    return {"roots": roots, "pdf_count": len(leaves)}


def lookup(tree, context):
    node = tree["roots"][context[1]]
    while "pdf" not in node:
        node = node["yes" if context[node["side"]] in node["group"] else "no"]
    return node["pdf"]


def accumulate_alignment(stats, graph, path, frames):
    """Accumulate one feature vector per network output frame in its context."""
    x = np.asarray(frames, dtype=np.float64)
    path = np.asarray(path)
    if (graph.contexts is None or x.ndim != 2 or path.ndim != 1
            or len(path) != len(x) or not np.issubdtype(path.dtype, np.integer)
            or np.any(path < 0) or np.any(path >= len(graph.contexts))):
        raise ValueError("invalid state alignment or feature matrix")
    for state in np.unique(path):
        key = graph.contexts[state]
        value = Stats.from_frames(x[path == state])
        stats[key] = stats[key] + value if key in stats else value


def pdf_parents(tree):
    """Return the central monophone of every tied output class."""
    parents = np.full(tree["pdf_count"], -1, dtype=np.int32)
    for phone, root in enumerate(tree["roots"]):
        stack = [root]
        while stack:
            node = stack.pop()
            if "pdf" in node:
                p = node["pdf"]
                if not 0 <= p < len(parents) or parents[p] != -1:
                    raise ValueError("invalid or duplicate tree leaf")
                parents[p] = phone
            else:
                stack.extend((node["yes"], node["no"]))
    if np.any(parents < 0):
        raise ValueError("missing tree leaf")
    return parents


def initialize_network(mono, tree, seed):
    """Copy the trunk and duplicate each parent monophone's output row."""
    from .network import Network

    parents = pdf_parents(tree)
    if len(tree["roots"]) != len(mono.params["head/b"]):
        raise ValueError("tree and monophone network disagree")
    net = Network(mono.spec, len(parents), seed)
    for key, dst in net.params.items():
        src = mono.params[key]
        dst[:] = src[parents] if key.startswith("head/") else src
    for key, dst in net.stats.items():
        dst[:] = mono.stats[key]
    return net
