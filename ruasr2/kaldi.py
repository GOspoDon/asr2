"""Readers for chain TransitionModel and AmNnetSimple."""

import re
import struct
import numpy as np


class Reader:
    def __init__(self, path):
        self.data = path.read_bytes()
        self.binary = self.data.startswith(b"\0B")
        self.pos = 2 if self.binary else 0

    def token(self, expected=None):
        m = re.compile(rb"\s*(\S+)\s?").match(self.data, self.pos)
        if not m:
            raise ValueError(f"missing token at {self.pos}")
        self.pos = m.end()
        t = m[1].decode()
        if expected and t != expected:
            raise ValueError(f"expected {expected}, got {t}")
        return t

    def number(self, kind="i"):
        if not self.binary:
            return (int if kind == "i" else float)(self.token())
        size = struct.calcsize("<" + kind)
        if self.pos + size >= len(self.data) or self.data[self.pos] != size:
            raise ValueError(f"invalid scalar at {self.pos}")
        self.pos += size + 1
        return struct.unpack_from("<" + kind, self.data, self.pos - size)[0]

    def array(self, dtype, n):
        if n < 0 or n * np.dtype(dtype).itemsize > len(self.data) - self.pos:
            raise ValueError(f"invalid array size at {self.pos}")
        a = np.frombuffer(self.data, dtype, n, self.pos)
        self.pos += a.nbytes
        return a

    def ints(self):
        if self.binary:
            return self.array("<i4", self.number())
        return self.matrix().astype("i")

    def compressed(self, token):
        low, span = self.array("<f4", 2)
        rows, cols = map(int, self.array("<i4", 2))
        if min(rows, cols) < 0 or not np.isfinite([low, span]).all() or span < 0:
            raise ValueError("invalid compressed matrix header")
        if token != "CM":
            dtype, limit = ("<u2", 65535) if token == "CM2" else ("u1", 255)
            data = self.array(dtype, rows * cols).reshape(rows, cols)
            return low + data.astype("f") * (span / np.float32(limit))

        # CM stores four percentile anchors per column, then column-major codes.
        anchors = self.array("<u2", 4 * cols).reshape(cols, 4)
        codes = self.array("u1", rows * cols).reshape(cols, rows).T
        if np.any(anchors[:, 1:] < anchors[:, :-1]):
            raise ValueError("unordered column percentiles")
        a, b, c, d = (low + anchors.astype("f") * (span / np.float32(65535))).T
        x = codes.astype("f")
        return np.where(
            x <= 64, a + (b - a) * x / 64,
            np.where(x <= 192, b + (c - b) * (x - 64) / 128,
                     c + (d - c) * (x - 192) / 63),
        )

    def matrix(self):
        t = self.token()
        if self.binary and t in ("CM", "CM2", "CM3"):
            return self.compressed(t)
        if t == "[":
            end = self.data.index(b"]", self.pos)
            rows = [
                np.fromstring(line, sep=" ", dtype="f")
                for line in self.data[self.pos : end].splitlines()
                if line.strip()
            ]
            self.pos = end + 1
            return rows[0] if len(rows) == 1 else np.array(rows, dtype="f")
        if t not in ("FM", "FV", "DM", "DV", "DP"):
            raise ValueError(f"unsupported matrix {t}")
        dtype = "<f4" if t[0] == "F" else "<f8"
        n = self.number()
        if n < 0:
            raise ValueError("negative matrix dimension")
        if t[1] == "P":
            packed = self.array(dtype, n * (n + 1) // 2)
            a = np.empty((n, n), dtype)
            i, j = np.tril_indices(n)
            a[i, j] = a[j, i] = packed
            return a
        if t[1] == "V":
            return self.array(dtype, n)
        k = self.number()
        if k < 0:
            raise ValueError("negative matrix dimension")
        return self.array(dtype, n * k).reshape(n, k)


def transitions(r):
    r.token("<TransitionModel>")
    r.token("<Topology>")
    states = {}
    if r.binary:
        phones, mapping = r.ints(), r.ints()
        count = r.number()
        split = count == -1
        entries = []
        for _ in range(r.number() if split else count):
            entry = []
            for _ in range(r.number()):
                r.number()
                if split:
                    r.number()
                entry.append([])
                for _ in range(r.number()):
                    entry[-1].append(r.number())
                    r.number("f")
            entries.append(entry)
        for phone in phones:
            states[phone] = entries[mapping[phone]]
        r.token("</Topology>")
    else:
        while (tag := r.token()) == "<TopologyEntry>":
            r.token("<ForPhones>")
            phones = []
            while (t := r.token()) != "</ForPhones>":
                phones.append(int(t))
            entry = []
            while (state_tag := r.token()) == "<State>":
                if r.number() != len(entry):
                    raise ValueError("invalid state order")
                entry.append([])
                while (t := r.token()) != "</State>":
                    if t == "<Transition>":
                        entry[-1].append(r.number())
                        r.number("f")
                    elif t in ("<PdfClass>", "<ForwardPdfClass>", "<SelfLoopPdfClass>"):
                        r.number()
                    else:
                        raise ValueError(t)
            if state_tag != "</TopologyEntry>":
                raise ValueError(state_tag)
            for phone in phones:
                states[phone] = entry
        if tag != "</Topology>":
            raise ValueError(tag)
    tag = r.token()
    if tag not in ("<Triples>", "<Tuples>"):
        raise ValueError(tag)
    pdf, phone = [-1], [0]
    for _ in range(r.number()):
        p, s, forward = r.number(), r.number(), r.number()
        loop = r.number() if tag == "<Tuples>" else forward
        for dst in states[p][s]:
            pdf.append(loop if dst == s else forward)
            phone.append(p)
    r.token("</" + tag[1:])
    r.token("<LogProbs>")
    if len(r.matrix()) != len(pdf) or min(pdf[1:]) < 0:
        raise ValueError("invalid transition table")
    r.token("</LogProbs>")
    r.token("</TransitionModel>")
    return np.array(pdf, "i"), np.array(phone, "i")


def read_network(path):
    from .nnet import SUPPORTED
    r = Reader(path)
    pdf, phone = transitions(r)
    r.token("<Nnet3>")
    end = r.data.index(b"<NumComponents>", r.pos)
    nodes, comps = {}, {}
    for line in r.data[r.pos : end].decode().strip().splitlines():
        kind, rest = line.split(None, 1)
        fields = dict(re.findall(r"([\w-]+)=(.*?)(?=\s+[\w-]+=|$)", rest))
        node = nodes[fields["name"]] = {"kind": kind.removesuffix("-node")}
        if kind == "dim-range-node":
            node.update(
                kind="dimrange",
                src=fields["input-node"],
                off=int(fields["dim-offset"]),
                dim=int(fields["dim"]),
            )
        elif kind == "input-node":
            node["dim"] = int(fields["dim"])
        else:
            node.update(desc=fields["input"], component=fields.get("component"))
    r.pos = end
    r.token("<NumComponents>")
    keys = {
        "<LinearParams>": "W",
        "<Params>": "W",
        "<BiasParams>": "b",
        "<StatsMean>": "mean",
        "<StatsVar>": "var",
    }
    for _ in range(r.number()):
        r.token("<ComponentName>")
        name, typ = r.token(), r.token()
        if typ not in SUPPORTED:
            raise ValueError(f"unsupported nnet3 component {name}: {typ}")
        c = comps[name] = {"type": typ}
        while (tag := r.token()) != "</" + typ[1:]:
            if tag in keys:
                a = r.matrix()
                c[keys[tag]] = np.atleast_2d(a) if keys[tag] == "W" else a
            elif tag == "<TimeOffsets>":
                c["offsets"] = r.ints()
            elif tag in ("<Epsilon>", "<TargetRms>"):
                c[tag[1:-1].lower()] = r.number("f")
            elif tag in ("<ValueAvg>", "<DerivAvg>", "<OderivRms>"):
                r.matrix()
            elif tag != "<Continuous>":
                for _ in range(2 if tag in ("<RankInOut>", "<AlphaInOut>") else 1):
                    if r.binary:
                        size = r.data[r.pos]
                        if size not in (4, 8, 84, 70):
                            raise ValueError(f"unsupported field {tag}")
                        r.pos += 1 + (size if size <= 8 else 0)
                    else:
                        r.token()
    r.token("</Nnet3>")
    r.token("<LeftContext>")
    left = r.number()
    r.token("<RightContext>")
    right = r.number()
    r.token("<Priors>")
    if r.matrix().size:
        raise ValueError("nonempty acoustic priors unsupported")
    return pdf, phone, nodes, comps, left, right
