"""Online mean normalization and fixed-weight i-vector extraction."""

from collections import deque
import numpy as np
from scipy.special import softmax
from .kaldi import Reader


def config(path):
    options = {}
    for line in path.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if line:
            key, value = line.removeprefix("--").split("=", 1)
            options[key.strip()] = value.strip()
    return options


class Extractor:
    def __init__(self, path):
        splice = config(path / "splice.conf")
        self.left = int(splice["left-context"])
        self.right = int(splice["right-context"])
        opts = config(path / "online_cmvn.conf")
        self.window = int(opts.pop("cmn-window", 600))
        self.global_frames = int(opts.pop("global-frames", 200))
        if opts:
            raise ValueError(f"unsupported CMVN settings {opts}")
        stats = Reader(path / "global_cmvn.stats").matrix()
        if (stats.ndim != 2 or stats.shape[0] != 2 or stats.shape[1] < 2
                or not np.isfinite(stats).all() or stats[0, -1] <= 0
                or min(self.left, self.right, self.global_frames) < 0 or self.window <= 0):
            raise ValueError("invalid online CMVN or splice configuration")
        self.mean = stats[0, :-1] / stats[0, -1]
        self.lda = Reader(path / "final.mat").matrix()
        r = Reader(path / "final.dubm")
        r.token("<DiagGMM>")
        r.token("<GCONSTS>")
        self.const = r.matrix()
        r.token("<WEIGHTS>")
        r.matrix()
        r.token("<MEANS_INVVARS>")
        self.means = r.matrix()
        r.token("<INV_VARS>")
        self.inv = r.matrix()
        r.token("</DiagGMM>")
        r = Reader(path / "final.ie")
        r.token("<IvectorExtractor>")
        r.token("<w>")
        if r.matrix().size:
            raise ValueError("variable mixture weights unsupported")
        r.token("<w_vec>")
        r.matrix()
        r.token("<M>")
        m = np.stack([r.matrix() for _ in range(r.number())])
        r.token("<SigmaInv>")
        precision = np.stack([r.matrix() for _ in m])
        r.token("<IvectorOffset>")
        self.offset = r.number("d")
        r.token("</IvectorExtractor>")
        count, dim, _ = m.shape
        if (self.lda.shape != (dim, len(self.mean) * (1+self.left+self.right) + 1)
                or self.means.shape != (count, dim) or self.inv.shape != self.means.shape
                or self.const.shape != (count,) or precision.shape != (count, dim, dim)):
            raise ValueError("incompatible PCA, UBM or extractor dimensions")
        self.proj = m.transpose(0, 2, 1) @ precision
        self.quad = self.proj @ m


class Online:
    def __init__(self, extractor):
        self.e = e = extractor
        self.raw = deque(maxlen=e.window)
        self.total = np.zeros_like(e.mean, dtype="d")
        self.buf = deque(maxlen=e.left + e.right + 1)
        self.precision = np.eye(e.quad.shape[-1])
        self.linear = np.zeros(len(self.precision))
        self.linear[0] = e.offset
        self.seen = 0
        self.finished = False

    def update(self, frames, finish=False):
        e = self.e
        observations = []
        for x in frames:
            if len(self.raw) == e.window:
                self.total -= self.raw[0]
            self.raw.append(x.copy())
            self.total += x
            n = len(self.raw)
            k = min(e.window - n, e.global_frames)
            norm = x - (self.total + k * e.mean) / (n + k)
            pair = np.stack((x, norm)).astype("f")
            if not self.buf:
                self.buf.extend([pair] * e.left)
            self.buf.append(pair)
            self.seen += 1
            if len(self.buf) == self.buf.maxlen:
                observations.append(np.concatenate(self.buf, axis=1))
        if finish and not self.finished:
            self.finished = True
            for _ in range(e.right):
                self.buf.append(self.buf[-1])
                if len(self.buf) == self.buf.maxlen:
                    observations.append(np.concatenate(self.buf, axis=1))
        if observations:
            features = np.stack(observations) @ e.lda[:, :-1].T + e.lda[:, -1]
            x = features[:, 1]
            logp = e.const + x @ e.means.T - 0.5 * (x * x) @ e.inv.T
            top = min(5, logp.shape[1])
            ids = np.argpartition(logp, -top, axis=1)[:, -top:]
            post = softmax(np.take_along_axis(logp, ids, axis=1), axis=1)
            post[post < 0.025] = 0
            post *= 0.1 / post.sum(axis=1, keepdims=True)
            for raw, indices, weights in zip(features[:, 0], ids, post):
                self.precision += np.einsum("i,ijk->jk", weights, e.quad[indices])
                self.linear += np.einsum("i,ijk,k->j", weights, e.proj[indices], raw)
        vector = np.linalg.solve(self.precision, self.linear)
        vector[0] -= e.offset
        return vector.astype("f")[None, :]
