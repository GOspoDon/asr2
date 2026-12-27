"""Tropical Viterbi with sparse frontiers, immutable word links and epsilon relaxation."""

import heapq

import numpy as np
from .openfst import match
from numba import njit, typed, types


@njit(cache=True)
def compact(history, links):
    """Keep only ancestors of surviving paths, in original topological order."""
    move = np.zeros(len(history), np.int64)
    for link in links:
        while link and not move[link]:
            move[link] = 1
            link = history[link][0]
    keep = 1
    for i in range(1, len(history)):
        if move[i]:
            parent, word = history[i]
            history[keep] = (move[parent], word)
            move[i] = keep
            keep += 1
    del history[keep:]
    for i in range(len(links)):
        links[i] = move[links[i]]


# Numba caches the imported match() inside this kernel. Bump this marker
# when changing the suffix traversal in openfst.py (history order v2).
@njit(cache=True)
def advance(
    offsets,
    arcs,
    weights,
    pdf,
    silent,
    index,
    active,
    scores,
    links,
    tails,
    history,
    acoustic,
    beam,
    max_active,
    min_active,
    start,
    size,
    trace,
    lm,
    lattice_beam,
):
    # index is scratch, cleared only for visited states.
    states = []
    costs = []
    bp = []
    silence = []
    stack = []
    edges = []
    best = np.inf
    if start >= 0:
        states.append(start)
        costs.append(0.0)
        bp.append(0)
        silence.append(0)
        index[start] = 0
        stack.append(0)
        best = 0.0
    k = 0
    for phase in range(2):
        i = 0
        if phase:
            for j in range(len(states)):
                if costs[j] <= best + beam and start < 0:
                    stack.append(j)
        while len(stack) if phase else size - i:
            if phase:
                k = stack.pop()
                s, cost, parent, trail = states[k], costs[k], bp[k], silence[k]
                if cost > best + beam:
                    continue
            else:
                s, cost, parent, trail = active[i], scores[i], links[i], tails[i]
                i += 1
            g = 0
            if lm is not None:
                g, s = divmod(s, len(offsets) - 1)
            for a in range(offsets[s], offsets[s + 1]):
                tid = arcs[a, 0]
                if (tid == 0) != (phase == 1):
                    continue
                new = cost + weights[a]
                if tid:
                    new -= acoustic[pdf[tid]]
                if new > best + beam and min_active == 0:
                    continue
                dest = arcs[a, 3]
                word = arcs[a, 1]
                if lm is not None:
                    next_g = g
                    if word:
                        next_g, extra = match(lm, g, word)
                        if next_g < 0:
                            continue
                        new += extra
                    dest += next_g * (len(offsets) - 1)
                    j = index[dest] if dest in index else -1
                else:
                    j = index[dest]
                if lattice_beam > 0 and (j < 0 or new <= costs[j] + lattice_beam):
                    # Negative predecessors refer to active slots in the previous frame.
                    edges.append(
                        (j if j >= 0 else len(states), k if phase else -i, word, new)
                    )
                if j >= 0 and new >= costs[j]:
                    continue
                best = min(new, best)
                link = parent
                if trace and tid and tid % 2 == 0 and not silent[tid]:
                    link = len(history)
                    history.append((parent, -tid))
                if word:
                    history.append((link, word))
                    link = len(history) - 1
                tail = trail if not tid else (trail + 1 if silent[tid] else 0)
                if j < 0:
                    j = len(states)
                    index[dest] = j
                    states.append(dest)
                    costs.append(new)
                    bp.append(link)
                    silence.append(tail)
                else:
                    costs[j], bp[j], silence[j] = new, link, tail
                if phase:
                    stack.append(j)
    cutoff = best + beam
    n = len(states)
    if n > max_active:
        cutoff = min(
            cutoff, np.partition(np.array(costs), max_active - 1)[max_active - 1]
        )
    if min_active and n >= min_active:
        cutoff = max(
            cutoff, np.partition(np.array(costs), min_active - 1)[min_active - 1]
        )
    # Reserve room for strictly better tokens when many costs tie at cutoff.
    ties = max_active - sum([c < cutoff for c in costs])
    slots = np.empty(max_active if lattice_beam > 0 else 0, np.int32)
    count = 0
    for j in range(n):
        if lm is None:
            index[states[j]] = -1
        else:
            del index[states[j]]
        if costs[j] < cutoff or (costs[j] == cutoff and ties > 0):
            if costs[j] == cutoff:
                ties -= 1
            active[count], scores[count] = states[j], costs[j] - best
            links[count], tails[count] = bp[j], silence[j]
            if lattice_beam > 0:
                slots[count] = j
            count += 1
    # Incoming arcs carry excess cost over the best path into their destination.
    heads = np.full(n if lattice_beam > 0 else 0, -1, np.int32)
    links_in = np.empty((len(edges), 3), np.int32)
    excess = np.empty(len(edges), np.float32)
    used = 0
    for dst, src, label, value in edges:
        delta = value - costs[dst]
        if delta <= lattice_beam:
            links_in[used, 0] = heads[dst]
            links_in[used, 1] = src
            links_in[used, 2] = label
            excess[used] = max(delta, 0.0)
            heads[dst] = used
            used += 1
    return count, slots, heads, links_in[:used].copy(), excess[:used].copy()


class Decoder:
    def __init__(self, model, trace=False, lattice=False):
        self.trace = trace
        self.m = model
        cfg = model.cfg
        self.lattice_beam = float(cfg["lattice-beam"]) if lattice else 0.0
        self.limit = int(cfg["max-active"])
        self.params = float(cfg["beam"]), self.limit, int(cfg["min-active"])
        self.lm = getattr(model, "lm", None)
        self.idx = (
            np.full(len(model.final), -1, np.int32)
            if self.lm is None
            else typed.Dict.empty(types.int64, types.int64)
        )
        self.states, self.scores, self.links, self.tails = [
            np.empty(self.limit, t) for t in (np.int64, np.float64, np.int64, np.int64)
        ]
        self.reset()

    def reset(self):
        self.history = typed.List.empty_list(types.UniTuple(types.int64, 2))
        self.history.append((0, 0))
        self.layers = []
        self.collect_at = 150000
        self.n = 0
        self.step(np.empty(0, np.float32), self.m.start)

    def step(self, acoustic, start=-1):
        m = self.m
        self.n, slots, heads, links, excess = advance(
            m.offsets,
            m.arcs,
            getattr(m, "search_weights", m.weights),
            m.pdf,
            m.silent,
            self.idx,
            self.states,
            self.scores,
            self.links,
            self.tails,
            self.history,
            acoustic,
            *self.params,
            start,
            self.n,
            self.trace,
            self.lm,
            self.lattice_beam,
        )
        if self.lattice_beam:
            self.layers.append((slots, heads, links, excess))
        if len(self.history) > self.collect_at:
            compact(self.history, self.links[: self.n])
            self.collect_at = len(self.history) + 150000

    def final_costs(self):
        g, s = np.divmod(self.states[: self.n], len(self.m.final))
        total = self.scores[: self.n] + getattr(self.m, "search_final", self.m.final)[s]
        if self.lm is not None:
            total += self.lm[-1][g]
        return total

    def nbest(self, limit=20):
        """Distinct word sequences and costs relative to the best completed path."""
        if not self.layers:
            raise ValueError("enable lattice decoding first")
        costs = self.final_costs()
        if not np.isfinite(costs).any():
            return []
        best = costs.min()
        t = len(self.layers) - 1
        queue = [
            (float(c - best), t, int(self.layers[t][0][i]), ())
            for i, c in enumerate(costs)
            if c <= best + self.lattice_beam
        ]
        heapq.heapify(queue)
        seen, result = set(), []
        while queue and len(result) < limit:
            cost, t, node, words = heapq.heappop(queue)
            key = t, node, words
            if key in seen:
                continue
            seen.add(key)
            if t == 0 and node == 0:
                result.append((cost, words))
                continue
            _, heads, links, excess = self.layers[t]
            edge = heads[node]
            while edge >= 0:
                value = cost + float(excess[edge])
                edge, src, label = map(int, links[edge])
                if value > self.lattice_beam:
                    continue
                prev = t
                if src < 0:
                    prev -= 1
                    src = int(self.layers[prev][0][-src - 1])
                heapq.heappush(
                    queue, (value, prev, src, (label,) + words if label else words)
                )
        return result

    def path(self, final):
        if not self.n:
            return [], 0
        scores = self.scores[: self.n]
        i = scores.argmin()
        if final:
            total = self.final_costs()
            if np.isfinite(total.min()):
                i = total.argmin()
        p = self.links[i]
        words = []
        while p:
            p, w = self.history[p]
            words.append(w)
        return reversed(words), int(self.tails[i])

    def best(self, final=False):
        path, tail = self.path(final)
        return " ".join(self.m.words[w] for w in path if w > 0), tail

    def best_phones(self):
        path, _ = self.path(True)
        return [self.m.manifest["phones"][self.m.phone[-w]] for w in path if w < 0]
