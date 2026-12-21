# Adapted from Vosk-Rust tools/nnet3_ref.py (Apache-2.0). Modified for Russian model export and streaming.
import re

import numpy as np


def parse_desc(s):
    s = s.strip()
    toks = re.findall(r"[A-Za-z_][\w.\-]*|-?\d+\.?\d*|[(),]", s)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def nxt():
        t = toks[pos[0]]
        pos[0] += 1
        return t

    OPS = {"Offset", "Scale", "Sum", "Append", "ReplaceIndex"}

    def parse():
        t = nxt()
        if t in OPS and peek() == "(":
            nxt()  # (
            args = [parse()]
            while peek() == ",":
                nxt()
                args.append(parse())
            if nxt() != ")":
                raise ValueError("unclosed descriptor")
            return (t, *args)
        return t  # a node name or a literal number/index-var

    result = parse()
    if peek() is not None:
        raise ValueError(f"unsupported descriptor {s}")
    return result


def clamp_offset(arr, n):
    T = arr.shape[0]
    idx = np.clip(np.arange(T) + n, 0, T - 1)
    return arr[idx]


IDENTITY = {
    "<NoOpComponent>",
    "<GeneralDropoutComponent>",
    "<SpecAugmentTimeMaskComponent>",
    "<DropoutComponent>",
}


SUPPORTED = IDENTITY | {
    "<RectifiedLinearComponent>", "<BatchNormComponent>", "<TdnnComponent>",
    "<AffineComponent>", "<NaturalGradientAffineComponent>", "<FixedAffineComponent>",
    "<LinearComponent>", "<LogSoftmaxComponent>",
}


def apply_component(cname, x, comps):
    c = comps[cname]
    t = c["type"]
    if t in IDENTITY:
        return x
    if t == "<RectifiedLinearComponent>":
        return np.maximum(x, 0.0)
    if t == "<BatchNormComponent>":
        eps = c.get("epsilon", 1e-3)
        trms = c.get("targetrms", 1.0)
        scale = trms / np.sqrt(c["var"] + eps)
        return (x - c["mean"]) * scale
    if t == "<TdnnComponent>":
        spliced = np.concatenate([clamp_offset(x, o) for o in c["offsets"]], axis=1)
        y = spliced @ c["W"].T
        b = c.get("b")
        if b is not None and b.size > 0:  # .linear Tdnns carry an empty bias
            y = y + b
        return y
    if t in ("<AffineComponent>", "<NaturalGradientAffineComponent>", "<FixedAffineComponent>"):
        y = x @ c["W"].T
        b = c.get("b")
        return y + b if (b is not None and b.size > 0) else y
    if t == "<LinearComponent>":
        return x @ c["W"].T
    if t == "<LogSoftmaxComponent>":
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
    raise ValueError("unhandled component type " + t)


def eval_desc(d, nodes, comps, cache, T):
    if isinstance(d, str):
        if re.fullmatch(r"-?\d+\.?\d*", d) or d == "t":
            return d  # literal / index var (handled by caller)
        return eval_node(d, nodes, comps, cache, T)
    op = d[0]
    if op == "Offset":
        return clamp_offset(eval_desc(d[1], nodes, comps, cache, T), int(d[2]))
    if op == "Scale":
        return float(d[1]) * eval_desc(d[2], nodes, comps, cache, T)
    if op == "Sum":
        result = eval_desc(d[1], nodes, comps, cache, T)
        for arg in d[2:]:
            result = result + eval_desc(arg, nodes, comps, cache, T)
        return result
    if op == "Append":
        return np.concatenate(
            [eval_desc(a, nodes, comps, cache, T) for a in d[1:]], axis=1
        )
    if (
        op == "ReplaceIndex"
    ):  # ReplaceIndex(x, t, 0) -> x evaluated at time index 0, broadcast
        if tuple(d[2:]) != ("t", "0"):
            raise ValueError("only ReplaceIndex(x, t, 0) supported")
        arr = eval_desc(d[1], nodes, comps, cache, T)
        return np.tile(arr[0:1], (T, 1))
    raise ValueError("unhandled descriptor op " + op)


def eval_node(name, nodes, comps, cache, T):
    if name in cache:
        return cache[name]
    node = nodes[name]
    k = node["kind"]
    if k == "input":
        raise ValueError("input node not pre-populated: " + name)
    if k == "dimrange":
        src = eval_node(node["src"], nodes, comps, cache, T)
        r = src[:, node["off"] : node["off"] + node["dim"]]
    elif k == "component":
        x = eval_desc(parse_desc(node["desc"]), nodes, comps, cache, T)
        r = apply_component(node["component"], x, comps)
    elif k == "output":
        r = eval_desc(parse_desc(node["desc"]), nodes, comps, cache, T)
    else:
        raise ValueError("bad node kind " + k)
    cache[name] = r
    return r
