"""Standard tropical const and compact ngram FST readers."""

import struct
import numpy as np
from numba import njit


def unpack(f, fmt):
    fmt = "<" + fmt
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def string(f):
    (n,) = unpack(f, "i")
    if not 0 <= n <= 1048576:
        raise ValueError("invalid FST string length")
    return f.read(n).decode()


def header(f, expected):
    if (
        unpack(f, "I") != (0x7EB2FDD6,)
        or string(f) != expected
        or string(f) != "standard"
    ):
        raise ValueError(f"expected standard {expected} FST")
    version, flags, _, start, n, k = unpack(f, "iiQqqq")
    if (
        flags & ~3
        or version
        != {"vector": 2, "const": 2, "ngram": 4, "olabel_lookahead": 1}[expected]
    ):
        raise ValueError("unsupported FST version or alignment")
    words = {}
    for flag in (1, 2):
        if flags & flag:
            if unpack(f, "I") != (0x7EB2FB74,):
                raise ValueError("bad symbol table")
            string(f)
            _, count = unpack(f, "qq")
            for _ in range(count):
                word = string(f)
                (key,) = unpack(f, "q")
                if flag == 2:
                    words[key] = word
    return start, n, k, words


def ngram(path):
    with path.open("rb") as f:
        start, n, _, words = header(f, "ngram")
        size, k, r = unpack(f, "QQQ")
        if size != n or not 0 <= start < n:
            raise ValueError("invalid ngram header")

        def bits(length):
            return np.unpackbits(
                np.fromfile(f, "u1", ((length + 63) // 64) * 8),
                bitorder="little",
                count=length,
            )

        def offsets(count):
            z = np.flatnonzero(bits(n + count + 1) == 0)
            if len(z) != n + 1 or z[-1] != n + count:
                raise ValueError("invalid ngram bitmap")
            return z - np.arange(n + 1)

        tree, future = offsets(n), offsets(k)
        mask = bits(n).astype(bool)
        context = np.fromfile(f, "<i4", n + 1)[:n]
        labels = np.fromfile(f, "<i4", k)
        backoff = np.fromfile(f, "<f4", n + 1)[:n]
        final = np.full(n, np.inf, "f")
        final[mask] = np.fromfile(f, "<f4", r)
        costs = np.fromfile(f, "<f4", k)
    parent = np.r_[-1, np.repeat(np.arange(n), np.diff(tree))]
    if (
        tree[0] != 1
        or future[0]
        or len(costs) != k
        or np.any(parent >= np.arange(n))
        or not np.isfinite(final[0])
    ):
        raise ValueError("invalid ngram tree")
    for s in np.flatnonzero(~mask):
        final[s] = backoff[s] + final[parent[s]]
    return start, words, (tree, future, context, labels, backoff, costs, parent, final)


@njit(cache=True)
def lookup(keys, spans, s, label):
    lo, hi = spans[s], spans[s + 1]
    end = hi
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < label:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < end and keys[lo] == label else -1


@njit(cache=True)
def match(lm, state, word):
    tree, future, context, labels, backoff, costs, parent, _ = lm
    cost = 0.0
    s = state
    while True:
        i = lookup(labels, future, s, word)
        if i >= 0:
            cost += costs[i]
            break
        if s == 0:
            return -1, np.inf
        cost += backoff[s]
        s = parent[s]
    dest = lookup(context, tree, 0, word)
    if dest < 0:
        return 0, cost
    # Each parent drops the oldest word. Extend the new history with
    # the newest word first, then walk back towards older words.
    stop = 0
    while state != stop and tree[dest] != tree[dest + 1]:
        node = state
        while parent[node] != stop:
            node = parent[node]
        child = lookup(context, tree, dest, context[node])
        if child < 0:
            break
        dest, stop = child, node
    return dest, cost


def load_graph(m, directory):
    path = directory / "HCLG.fst"
    split = not path.exists()
    if split:
        path = directory / "HCLr.fst"
    with path.open("rb") as f:
        if split:
            header(f, "olabel_lookahead")
            if unpack(f, "I") != (0x1A9FD15A,):
                raise ValueError("bad lookahead wrapper")
        m.start, n, k, m.words = header(f, "const")
        pos = f.tell()
    states = np.memmap(path, "<i4", "r", offset=pos, shape=(n, 5))
    arcs = np.memmap(path, "<i4", "r", offset=pos + 20 * n, shape=(k, 4))
    m.offsets = np.append(states[:, 1], np.int32(k))
    m.final = states[:, 0].view("<f4")
    if (
        not n
        or not k
        or m.offsets[0]
        or np.any(np.diff(m.offsets) < 0)
        or not np.array_equal(np.diff(m.offsets), states[:, 2])
        or arcs[:, 3].min() < 0
        or arcs[:, 3].max() >= n
        or not 0 <= m.start < n
    ):
        raise ValueError("invalid FST dimensions")
    if split:
        arcs = np.array(arcs)
        disambig = np.loadtxt(directory / "disambig_tid.int", dtype="i", ndmin=1)
        arcs[np.isin(arcs[:, 0], disambig), 0] = 0
        g, m.words, m.lm = ngram(directory / "Gr.fst")
        m.start += g * n
        with path.open("rb") as f:
            f.seek(pos + 20 * n + 16 * k)
            if f.read(5) != bytes([1, 0, 1, 0, 0]):
                raise ValueError("unsupported lookahead data")
            last, count = unpack(f, "iq")
            if count != n or not 1 <= last <= len(m.words) + 1:
                raise ValueError("invalid reachability table")
            table = np.fromfile(f, "<i4")
        limit = m.lm[1][1]
        mass = np.zeros(last + 1)
        mass[m.lm[3][:limit]] = np.exp(-m.lm[5][:limit].astype("d"))
        mass[last] = np.exp(-m.lm[-1][0])
        potential = reachability(table, np.r_[0.0, mass.cumsum()], n)
        src = np.repeat(potential, np.diff(m.offsets))
        m.search_weights = arcs[:, 2].view("f") + (potential[arcs[:, 3]] - src)
        m.search_final = m.final - potential
    m.arcs, m.weights = arcs, arcs[:, 2].view("<f4")
    if arcs[:, 0].min() < 0 or arcs[:, 0].max() >= len(m.pdf):
        raise ValueError("invalid transition id")
    if (directory / "words.txt").exists():
        with (directory / "words.txt").open(encoding="utf8") as f:
            for line in f:
                word, key = line.rsplit(None, 1)
                m.words[int(key)] = word
    if not m.words:
        raise ValueError("missing output symbols")


@njit(cache=True)
def reachability(table, cumulative, n):
    # Push unigram mass towards the beginnings of words. The differences
    # telescope on complete paths, leaving only a common start offset.
    result = np.empty(n, np.float32)
    pos = 0
    for s in range(n):
        if pos + 3 > len(table) or table[pos + 1] or table[pos] < 0:
            raise ValueError("invalid interval count")
        end = pos + 2 + 2 * table[pos]
        pos += 2
        if end >= len(table):
            raise ValueError("truncated reachability intervals")
        mass = 0.0
        while pos < end:
            a, b = table[pos], table[pos + 1]
            if not 0 <= a <= b < len(cumulative):
                raise ValueError("invalid label interval")
            mass += cumulative[b] - cumulative[a]
            pos += 2
        result[s] = -np.log(max(mass, 1e-10))
        pos += 1
    return result
