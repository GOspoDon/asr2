"""Trainable subset of the descriptor network, compiled into runtime nodes."""

import numpy as np

from .nnet import apply_component, clamp_offset


class Network:
    def __init__(self, spec, pdfs, seed):
        self.spec = spec
        self.params = {}
        self.stats = {}
        self.nodes = {"input": {"kind": "input", "dim": 40}}
        self.components = {}
        rng = np.random.default_rng(seed)
        width, rank = spec["width"], spec["rank"]
        if not 0 < rank < width or not spec["strides"] or min(spec["strides"]) < 1:
            raise ValueError("invalid TDNN-F dimensions")

        def matrix(rows, cols):
            return rng.normal(size=(rows, cols)) / np.sqrt(cols)

        def node(name, kind, desc, **data):
            self.nodes[name] = {"kind": "component", "component": name, "desc": desc}
            self.components[name] = dict(type="<" + kind + "Component>", **data)
            return name

        def affine(name, src, rows, cols):
            self.params[name + "/W"] = matrix(rows, cols)
            self.params[name + "/b"] = np.zeros(rows)
            return node(name, "NaturalGradientAffine", src)

        src = affine("stem", "Scale(0.01, input)", width, 40)
        for i, stride in enumerate(spec["strides"]):
            k = f"b{i}"
            self.params[k + "/W"] = matrix(rank, 3 * width)
            low = node(k, "Tdnn", src, offsets=[-stride, 0, stride])
            high = affine(k + "a", low, width, rank)
            bn = node(k + "n", "BatchNorm", high, epsilon=1e-3, targetrms=1.0)
            self.stats[bn + "/mean"] = np.zeros(width)
            self.stats[bn + "/var"] = np.ones(width)
            relu = node(k + "r", "RectifiedLinear", bn)
            src = node(k + "s", "NoOp", f"Sum({src}, {relu})")
        affine("head", src, pdfs, width)
        self.nodes["output"] = {"kind": "output", "desc": "head"}
        for key, value in self.params.items():
            name, field = key.split("/")
            self.components[name][field] = value

    def load(self, arrays):
        for key, dst in {**self.params, **self.stats}.items():
            if arrays[key].shape != dst.shape:
                raise ValueError("incompatible tensor " + key)
            dst[:] = arrays[key]

    def forward(self, features, update=False, frozen=False):
        """Normalize over the utterance or use the exported population statistics."""
        pad = sum(self.spec["strides"])
        x = np.pad(features.astype(float) * 0.01, ((pad, pad), (0, 0)), mode="edge")
        h = apply_component("stem", x, self.components)
        tape = []
        for i, stride in enumerate(self.spec["strides"]):
            k = f"b{i}"
            low = apply_component(k, h, self.components)
            high = apply_component(k + "a", low, self.components)
            if frozen:
                mean, var = self.stats[k + "n/mean"], self.stats[k + "n/var"]
            else:
                mean, var = high.mean(0), high.var(0)
            inv = (var + 1e-3) ** -0.5
            z = (high - mean) * inv
            if update and not frozen:
                for field, value in [("mean", mean), ("var", var)]:
                    a = self.stats[k + "n/" + field]
                    a += 0.1 * (value - a)
            tape.append((k, stride, h, low, z, inv))
            h = h + np.maximum(z, 0)
        cols = slice(pad, pad + len(features), 3)
        scores = apply_component("head", h[cols], self.components)
        return scores, (x, tape, h, cols, frozen)

    def backward(self, cache, gradient):
        x, tape, h, cols, frozen = cache
        grad = {}

        def affine(name, inputs, dy):
            grad[name + "/W"] = dy.T @ inputs
            grad[name + "/b"] = dy.sum(0)
            return dy @ self.params[name + "/W"]

        dh = np.zeros_like(h)
        dh[cols] = affine("head", h[cols], gradient)
        for k, stride, inputs, low, z, inv in reversed(tape):
            dz = dh * (z > 0)
            dy = inv * dz if frozen else inv * (dz - dz.mean(0) - z * (dz * z).mean(0))
            dl = affine(k + "a", low, dy)
            offsets = (-stride, 0, stride)
            splice = np.concatenate([clamp_offset(inputs, o) for o in offsets], axis=1)
            grad[k + "/W"] = dl.T @ splice
            parts = np.split(dl @ self.params[k + "/W"], 3, axis=1)
            for o, part in zip(offsets, parts):
                np.add.at(dh, np.clip(np.arange(len(h)) + o, 0, len(h) - 1), part)
        affine("stem", x, dh)
        return grad

    def metadata(self):
        comps = {
            name: {k: v for k, v in c.items() if not isinstance(v, np.ndarray)}
            for name, c in self.components.items()
        }
        pad = sum(self.spec["strides"])
        return {
            "nodes": self.nodes,
            "components": comps,
            "left": pad,
            "right": pad,
            "network": self.spec,
        }
