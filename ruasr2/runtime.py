"""Independent Russian chain TDNN-F streaming recognizer."""

import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft

from .adaptation import Extractor, Online, config
from .kaldi import read_network
from .openfst import load_graph
from .decoder import Decoder
from .nnet import eval_node
from .package import validate


class MFCC:
    def __init__(self, bins=40, ceps=40, low=20., high=7600.):
        if high <= 0:
            high += 8000
        if not (3 <= bins <= 512 and 1 <= ceps <= bins and 0 <= low < high <= 8000):
            raise ValueError("invalid MFCC dimensions or frequency range")
        self.window = (np.hanning(400) ** 0.85).astype("f")

        def mel(x):
            return 1127 * np.log1p(x / 700)

        centers = np.linspace(mel(low), mel(high), bins + 2)
        freq = mel(np.arange(257) * 16000 / 512)
        self.bank = np.maximum(
            0, 1 - abs(freq[:, None] - centers[1:-1]) / np.diff(centers)[0]
        ).astype("f")
        i = np.arange(ceps)
        dct = np.cos(np.pi / bins * (np.arange(bins)[:, None] + 0.5) * i) * np.sqrt(2 / bins)
        dct[:, 0] /= np.sqrt(2)
        self.dct = (dct * (1 + 11 * np.sin(np.pi * i / 22))).astype("f")

    def __call__(self, x):
        frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
        a = frames - frames.mean(axis=1, keepdims=True)
        a[:, 1:] -= 0.97 * a[:, :-1]
        a[:, 0] *= 0.03
        energy = abs(rfft(a * self.window, 512)) ** 2 @ self.bank
        return np.log(np.maximum(energy, np.finfo("f").eps)) @ self.dct


class Model:
    def __init__(self, directory):
        p = Path(directory)
        self.directory = p
        self.chunk = 5
        self.extractor = None
        if not (p / "model.json").exists() and (p / "am/final.mdl").exists():
            self._original(p)
            return
        self.manifest = validate(p, full=True)
        meta = json.loads((p / "model.json").read_text())
        self.cfg, self.start = meta["config"], meta["start"]
        self.left, self.right = meta["left"], meta["right"]
        self.nodes, self.comps = meta["nodes"], meta["components"]
        with np.load(p / "weights.npz") as data:
            for k, x in data.items():
                name, key = k.split("/")
                self.comps[name][key] = x
        with np.load(p / "transition.npz") as tr:
            self.pdf = tr["pdf"]
            self.phone = tr["phone"]
            self.silent = np.isin(
                tr["phone"],
                list(map(int, self.cfg["endpoint.silence-phones"].split(":"))),
            )
        self.arcs, self.offsets, self.final = [
            np.load(p / (k + ".npy"), mmap_mode="r")
            for k in ("arcs", "offsets", "final")
        ]
        self.weights = self.arcs[:, 2].view("f4")
        head = self.nodes["output"]["desc"]
        output_dim = self.comps[self.nodes[head]["component"]]["W"].shape[0]
        if (
            self.pdf.shape != self.phone.shape
            or self.pdf.max() + 1 != self.manifest["pdfs"]
            or output_dim != self.manifest["pdfs"]
            or self.pdf[1:].min() < 0
            or self.phone.max() >= len(self.manifest["phones"])
            or self.cfg["frame-subsampling-factor"] != "3"
            or self.offsets.shape != (len(self.final) + 1,)
            or self.offsets[-1] != len(self.arcs)
            or self.arcs.shape[1:] != (4,)
            or not 0 <= self.start < len(self.final)
        ):
            raise ValueError("incompatible transition or graph dimensions")
        self.words = {}
        with (p / "words.txt").open(encoding="utf8") as f:
            for line in f:
                word, i = line.rsplit(None, 1)
                self.words[int(i)] = word
        self.front = MFCC()

    def _original(self, p):
        opts = config(p / "conf/mfcc.conf")
        bins = int(opts.pop("num-mel-bins", 23))
        ceps = int(opts.pop("num-ceps", 13))
        self.front = MFCC(bins, ceps, float(opts.pop("low-freq", 20)), float(opts.pop("high-freq", 0)))
        for key, default in {"sample-frequency": 16000, "frame-length": 25, "frame-shift": 10,
                             "dither": 0, "preemphasis-coefficient": .97, "cepstral-lifter": 22}.items():
            if float(opts.pop(key, default)) != default:
                raise ValueError(f"unsupported MFCC option {key}")
        for key, default in {"window-type": "povey", "snip-edges": "true",
                             "remove-dc-offset": "true", "round-to-power-of-two": "true"}.items():
            if opts.pop(key, default) != default:
                raise ValueError(f"unsupported MFCC option {key}")
        if opts.pop("use-energy", "true") != "false" or opts.keys() - {
            "allow-downsample",
            "allow-upsample",
        }:
            raise ValueError("unsupported MFCC configuration")
        self.cfg = config(p / "conf/model.conf")
        self.pdf, self.phone, self.nodes, self.comps, self.left, self.right = (
            read_network(p / "am/final.mdl")
        )
        self.chunk = 17 if self.left > 100 else 5
        self.silent = np.isin(
            self.phone, list(map(int, self.cfg["endpoint.silence-phones"].split(":")))
        )
        dim = self.comps[self.nodes[self.nodes["output"]["desc"]]["component"]][
            "W"
        ].shape[0]
        if (
            self.pdf.max() >= dim
            or self.nodes["input"]["dim"] != ceps
            or min(self.left, self.right) < 0
            or not 0 <= int(self.cfg["min-active"]) <= int(self.cfg["max-active"])
            or int(self.cfg["max-active"]) <= 0
            or int(self.cfg["frame-subsampling-factor"]) <= 0
        ):
            raise ValueError("invalid acoustic model or decoder parameters")
        if "ivector" in self.nodes:
            self.extractor = Extractor(p / "ivector")
            if (self.nodes["ivector"]["dim"] != self.extractor.quad.shape[-1]
                    or len(self.extractor.mean) != self.nodes["input"]["dim"]):
                raise ValueError("i-vector or CMVN dimension differs from network input")
        self.manifest = {
            "version": "Kaldi",
            "family": "chain",
            "pdfs": dim,
            "phones": list(map(str, range(self.phone.max() + 1))),
        }
        load_graph(self, p / "graph")

    def forward(self, x, vector=None):
        if self.extractor is not None and vector is None:
            raise ValueError("online i-vector required")
        cache = {"input": x, "ivector": np.zeros_like(x) if vector is None else vector}
        return eval_node("output", self.nodes, self.comps, cache, len(x))

    def acoustic_scores(self, samples):
        """Offline frame scores with the same boundary padding and phase as Stream."""
        if len(samples) < 400:
            return np.empty((0, self.manifest["pdfs"]), "f")
        features = self.front(samples.astype("f"))
        if self.extractor is not None:
            online = Online(self.extractor)
            step = int(self.cfg["frame-subsampling-factor"])
            return np.vstack(
                [
                    self.batch(features, i, step, online, 0)[0]
                    for i in range(0, len(features), self.chunk * step)
                ]
            )
        padded = np.pad(features, ((self.left, self.right), (0, 0)), mode="edge")
        step = int(self.cfg["frame-subsampling-factor"])
        return self.forward(padded)[self.left : self.left + len(features) : step]

    def batch(self, feats, pos, factor, online, base):
        count = min(self.chunk, (len(feats) - pos + factor - 1) // factor)
        end = pos + (count - 1) * factor + self.right + 1
        idx = np.clip(np.arange(pos - self.left, end), 0, len(feats) - 1)
        vector = None
        if online is not None:
            stop = min(end, len(feats))
            vector = online.update(feats[online.seen - base : stop], end > len(feats))
        return (
            self.forward(feats[idx], vector)[
                self.left : self.left + count * factor : factor
            ],
            count,
        )


class Stream:
    """Input is mono signed PCM16 at 16 kHz. Return completed segments from accept."""

    def __init__(
        self, model, endpoint=True, trace_phones=False, *, lattice=False, rescore=False
    ):
        self.m = model
        self.rescorer = None
        if rescore:
            from .rescore import Rescorer

            if trace_phones:
                raise ValueError("phone tracing not available with rescoring")
            self.rescorer = Rescorer(model.directory / "rescore")
        self.decoder = Decoder(model, trace_phones, lattice or rescore)
        self.endpoint = endpoint
        self.factor = int(model.cfg["frame-subsampling-factor"])
        self.pause = float(model.cfg["endpoint.rule3.min-trailing-silence"])
        self.reset()

    def reset(self):
        self.pcm = np.empty(0, "f")
        self.feats = np.empty((0, self.m.front.dct.shape[1]), "f")
        self.online = Online(self.m.extractor) if self.m.extractor else None
        self.base = 0
        self.pos = self.frames = 0
        self.decoder.reset()

    def partial(self):
        return self.decoder.best()[0] if self.frames else ""

    def _final(self):
        if self.rescorer:
            paths = self.decoder.nbest()
            if paths:
                return " ".join(self.m.words[w] for w in self.rescorer.best(paths))
        return self.decoder.best(True)[0]

    def _run(self, flush):
        m = self.m
        done = []
        while self.pos < len(self.feats):
            count = min(
                m.chunk, (len(self.feats) - self.pos + self.factor - 1) // self.factor
            )
            end = self.pos + (count - 1) * self.factor
            if not flush and (count < m.chunk or end + m.right >= len(self.feats)):
                break
            scores, count = m.batch(
                self.feats, self.pos, self.factor, self.online, self.base
            )
            for row in scores * float(m.cfg["acoustic-scale"]):
                self.decoder.step(row)
                self.frames += 1
                if self.endpoint:
                    i = (
                        self.decoder.scores[: self.decoder.n].argmin()
                        if self.decoder.n
                        else 0
                    )
                    if (
                        self.decoder.n
                        and self.decoder.tails[i] * self.factor * 0.01 >= self.pause
                    ):
                        text = self._final()
                        if text:
                            done.append(text)
                        self.decoder.reset()
                        self.frames = 0
            self.pos += count * self.factor
            drop = max(0, self.pos - m.left)
            self.base += drop
            self.pos -= drop
            self.feats = self.feats[drop:]
        return done

    def accept(self, pcm):
        x = np.frombuffer(pcm, "<i2") if isinstance(pcm, bytes) else np.asarray(pcm)
        done = []
        for i in range(0, len(x), 8000):
            self.pcm = np.concatenate((self.pcm, x[i : i + 8000].astype("f")))
            if len(self.pcm) >= 400:
                feats = self.m.front(self.pcm)
                self.pcm = self.pcm[len(feats) * 160 :].copy()
                self.feats = np.vstack((self.feats, feats))
                done.extend(self._run(False))
        return done

    def flush(self):
        done = self._run(True)
        text = self._final() if self.frames else ""
        self.last_phones = (
            self.decoder.best_phones() if self.frames and self.decoder.trace else []
        )
        self.reset()
        return " ".join(done + ([text] if text else []))
