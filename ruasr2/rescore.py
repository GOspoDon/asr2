"""N-best rescoring with a vector backoff G and a mapped ConstArpaLm."""

import numpy as np
from numba import njit
from .openfst import header, unpack


@njit(cache=True)
def vector_offsets(data, n):
    offsets = np.empty(n + 1, np.int64)
    pos = 0
    for s in range(n):
        offsets[s] = pos
        if pos + 3 > len(data) or data[pos + 1] < 0 or data[pos + 2]:
            raise ValueError("invalid vector FST")
        pos += 3 + 4 * data[pos + 1]
    if pos != len(data):
        raise ValueError("invalid vector FST length")
    offsets[n] = pos
    return offsets


class Baseline:
    def __init__(self, path):
        with path.open("rb") as f:
            self.start, n, _, _ = header(f, "vector")
            self.data = np.memmap(path, "<i4", "r", offset=f.tell())
        self.weights = self.data.view("<f4")
        self.offsets = vector_offsets(self.data, n)

    def cost(self, words):
        s, total = self.start, 0.0
        for word in (*words, None):
            visited = set()
            while s not in visited:
                visited.add(s)
                lo, hi = self.offsets[s : s + 2]
                if word is None:
                    if np.isfinite(self.weights[lo]):
                        return total + float(self.weights[lo])
                else:
                    keys = self.data[lo + 3 : hi : 4]
                    i = lo + 3 + 4 * keys.searchsorted(word)
                    if i < hi and self.data[i] == word:
                        total += float(self.weights[i + 2])
                        s = self.data[i + 3]
                        break
                if hi - lo < 7 or self.data[hi - 3] != 0:
                    return np.inf
                total += float(self.weights[hi - 2])
                s = self.data[hi - 1]
            else:
                raise ValueError("backoff cycle")


class Arpa:
    def __init__(self, path):
        with path.open("rb") as f:

            def expect(b):
                if f.read(len(b)) != b:
                    raise ValueError(f"expected {b}")

            def integer():
                expect(b"\x04")
                return unpack(f, "i")[0]

            expect(b"\0B<ConstArpaLm> <LmInfo> ")
            self.bos, self.eos, self.unk, self.order = [integer() for _ in range(4)]
            expect(b"</LmInfo> <LmStates> \x08")
            (size,) = unpack(f, "q")
            self.data = np.memmap(path, "<i4", "r", offset=f.tell(), shape=(size,))
            self.values = self.data.view("<f4")
            f.seek(size * 4, 1)
            expect(b"</LmStates> <LmUnigram> ")
            self.unigrams = np.fromfile(f, "<i8", integer()) - 1
            expect(b"</LmUnigram> <LmOverflow> ")
            self.overflow = np.fromfile(f, "<i8", integer()) - 1
            expect(b"</LmOverflow> </ConstArpaLm> ")

    def child(self, s, word):
        labels = self.data[s + 3 : s + 3 + 2 * int(self.data[s + 2]) : 2]
        i = labels.searchsorted(word)
        if i == len(labels) or labels[i] != word:
            return None
        pos = s + 4 + 2 * i
        v = int(self.data[pos])
        if not v & 1:
            return -1, float(self.values[pos])
        dest = s + v // 2 if v > 0 else self.overflow[(-v) // 2]
        return dest, float(self.values[dest])

    def cost(self, words):
        # States represent all suffixes of the history, shortest first.
        states = [self.unigrams[self.bos]]
        total = 0.0
        for word in (*words, self.eos):
            if word >= len(self.unigrams) or self.unigrams[word] < 0:
                word = self.unk
            root = self.unigrams[word]
            if root < 0:
                return np.inf
            prob = float(self.values[root])
            new = [root]
            for state in states:
                found = self.child(state, word)
                if found is None:
                    prob += float(self.values[state + 1])
                else:
                    dest, prob = found
                    if dest >= 0:
                        new.append(dest)
            total -= prob
            states = new[: self.order - 1]
        return total


class Rescorer:
    def __init__(self, path):
        self.old = Baseline(path / "G.fst")
        self.new = Arpa(path / "G.carpa")

    def best(self, candidates):
        ranked = []
        for cost, words in candidates:
            old = self.old.cost(words)
            if np.isfinite(old):
                ranked.append((cost + self.new.cost(words) - old, words))
        if not ranked:
            raise ValueError("no lattice path accepted by G.fst")
        return min(ranked)[1]
