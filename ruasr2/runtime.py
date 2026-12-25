"""Independent Russian chain TDNN-F streaming recognizer."""

import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft

from .decoder import Decoder
from .frontend import N_MELS, parse_frontend, validate_frontend_dims
from .nnet import eval_node
from .package import validate


class MFCC:
    def __init__(self, num_ceps=40):
        self.num_ceps, _ = validate_frontend_dims(num_ceps, 2)
        self.window = (np.hanning(400) ** 0.85).astype("f")

        def mel(x):
            return 1127 * np.log1p(x / 700)

        centers = np.linspace(mel(20), mel(7600), N_MELS + 2)
        freq = mel(np.arange(257) * 16000 / 512)
        self.bank = np.maximum(
            0, 1 - abs(freq[:, None] - centers[1:-1]) / np.diff(centers)[0]
        ).astype("f")
        mel_idx = np.arange(N_MELS)
        cep_idx = np.arange(self.num_ceps)
        dct = np.cos(np.pi / N_MELS * (mel_idx[:, None] + 0.5) * cep_idx) * np.sqrt(
            2 / N_MELS
        )
        dct[:, 0] /= np.sqrt(2)
        self.dct = (dct * (1 + 11 * np.sin(np.pi * cep_idx / 22))).astype("f")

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
        self.num_ceps, self.delta_order = parse_frontend(self.manifest["frontend"])
        input_dim = int(self.nodes["input"]["dim"])
        if input_dim != self.num_ceps:
            raise ValueError(
                f"frontend cepstra {self.num_ceps} != model input dim {input_dim}"
            )
        self.front = MFCC(self.num_ceps)

    def forward(self, x, vector=None):
        cache = {"input": x, "ivector": np.zeros_like(x) if vector is None else vector}
        return eval_node("output", self.nodes, self.comps, cache, len(x))

    def acoustic_scores(self, samples):
        """Offline frame scores with the same boundary padding and phase as Stream."""
        features = self.front(samples.astype("f"))
        padded = np.pad(features, ((self.left, self.right), (0, 0)), mode="edge")
        step = int(self.cfg["frame-subsampling-factor"])
        return self.forward(padded)[self.left : self.left + len(features) : step]


class Stream:
    """Input is mono signed PCM16 at 16 kHz. Return completed segments from accept."""

    def __init__(self, model, endpoint=True, trace_phones=False):
        self.m = model
        self.decoder = Decoder(model, trace_phones)
        self.endpoint = endpoint
        self.factor = int(model.cfg["frame-subsampling-factor"])
        self.pause = float(model.cfg["endpoint.rule3.min-trailing-silence"])
        self.reset()

    def reset(self):
        self.pcm = np.empty(0, "f")
        self.feats = np.empty((0, int(self.m.num_ceps)), "f")
        self.pos = self.frames = 0
        self.decoder.reset()

    def partial(self):
        return self.decoder.best()[0] if self.frames else ""

    def _run(self, flush):
        m = self.m
        done = []
        while self.pos < len(self.feats):
            count = min(
                5, (len(self.feats) - self.pos + self.factor - 1) // self.factor
            )
            end = self.pos + (count - 1) * self.factor
            if not flush and (count < 5 or end + m.right >= len(self.feats)):
                break
            idx = np.clip(
                np.arange(self.pos - m.left, end + m.right + 1), 0, len(self.feats) - 1
            )
            scores = m.forward(self.feats[idx])[
                m.left : m.left + count * self.factor : self.factor
            ]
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
                        text = self.decoder.best(True)[0]
                        if text:
                            done.append(text)
                        self.decoder.reset()
                        self.frames = 0
            self.pos += count * self.factor
            drop = max(0, self.pos - m.left)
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
        text = self.decoder.best(True)[0] if self.frames else ""
        self.last_phones = (
            self.decoder.best_phones() if self.frames and self.decoder.trace else []
        )
        self.reset()
        return " ".join(done + ([text] if text else []))
