"""Tropical Viterbi with sparse frontiers, immutable word links and epsilon relaxation."""

import numpy as np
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
):
    # index is scratch, cleared only for visited states.
    states = []
    costs = []
    bp = []
    silence = []
    stack = []
    best = np.inf
    if start >= 0:
        states.append(start)
        costs.append(0.0)
        bp.append(0)
        silence.append(0)
        index[start] = 0
        stack.append(0)
        best = 0.0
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
                j = index[dest]
                if j >= 0 and new >= costs[j]:
                    continue
                best = min(new, best)
                word = arcs[a, 1]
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
    count = 0
    for j in range(n):
        index[states[j]] = -1
        if costs[j] < cutoff or (costs[j] == cutoff and ties > 0):
            if costs[j] == cutoff:
                ties -= 1
            active[count], scores[count] = states[j], costs[j] - best
            links[count], tails[count] = bp[j], silence[j]
            count += 1
    return count


class Decoder:
    def __init__(self, model, trace=False):
        self.trace = trace
        self.m = model
        cfg = model.cfg
        self.limit = int(cfg["max-active"])
        self.params = float(cfg["beam"]), self.limit, int(cfg["min-active"])
        self.idx = np.full(len(model.final), -1, np.int32)
        self.states, self.scores, self.links, self.tails = [
            np.empty(self.limit, t) for t in (np.int64, np.float64, np.int64, np.int64)
        ]
        self.reset()

    def reset(self):
        self.history = typed.List.empty_list(types.UniTuple(types.int64, 2))
        self.history.append((0, 0))
        self.collect_at = 150000
        self.n = 0
        self.step(np.empty(0, np.float32), self.m.start)

    def step(self, acoustic, start=-1):
        m = self.m
        self.n = advance(
            m.offsets,
            m.arcs,
            m.weights,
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
        )
        if len(self.history) > self.collect_at:
            compact(self.history, self.links[: self.n])
            self.collect_at = len(self.history) + 150000

    def path(self, final):
        if not self.n:
            return [], 0
        scores = self.scores[: self.n]
        i = scores.argmin()
        if final:
            total = scores + self.m.final[self.states[: self.n]]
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
