"""Deterministic minibatches, atomic optimizer snapshots and model export."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .context import accumulate_alignment, fit_tree, initialize_network
from .evaluate import audio, corpus
from .g2p import normalize_text
from .graph import export, lexicon
from .network import Network
from .objective import (
    anchored_labels,
    bootstrap,
    cross_entropy,
    context_loop,
    estimate_phone_bigram,
    lf_mmi,
    phone_loop,
    transcript,
    viterbi,
)
from .package import digest, validate
from .runtime import MFCC


def update(net, gradients, state, step, lr, cfg):
    norm = np.sqrt(sum(np.sum(g * g) for g in gradients.values()))
    if not np.isfinite(norm):
        raise ValueError("non-finite gradient")
    factor = min(1.0, cfg["clip_norm"] / max(norm, 1e-12))
    for k, g in gradients.items():
        g *= factor
        if cfg["optimizer"] == "adam":
            m, v = state["m/" + k], state["v/" + k]
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            g = (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        net.params[k] -= lr * g
    return float(norm)


def save(path, net, state, signature, step):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, step=step, signature=signature, **net.params, **net.stats, **state)
    tmp.replace(path)


def train(config, resume=False):
    base = Path(config).resolve().parent
    cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    run = base / cfg["run"]
    data = base / cfg["data"]
    items = corpus(data)
    sentences = [normalize_text(ref) for _, ref, _ in items]
    if not all(sentences):
        raise ValueError("empty training transcript")
    phones, lex = lexicon(sentences, base / cfg["lexicon"] if cfg["lexicon"] else None)
    for stage in cfg["schedule"]:
        if stage["epochs"] < 1 or not isinstance(stage.get("freeze_bn", False), bool):
            raise ValueError("invalid epoch count or freeze_bn")
        if (
            stage["objective"] != "ce"
            and {"realign_from", "anchor_width"} & stage.keys()
        ):
            raise ValueError("alignment options require CE")
        width = stage.get("anchor_width", 1.0)
        first = stage.get("realign_from", 1)
        if not (
            0 < width < np.inf and type(first) is int and 1 <= first <= stage["epochs"]
        ):
            raise ValueError("invalid anchor_width or realign_from")
    stages = [
        (stage, i + 1) for stage in cfg["schedule"] for i in range(stage["epochs"])
    ]
    batch = cfg["batch_size"]
    if (
        batch < 1
        or cfg["checkpoint_batches"] < 1
        or cfg["clip_norm"] <= 0
        or cfg["optimizer"] not in ("sgd", "adam")
        or not stages
        or any(
            s["objective"] not in ("ce", "lf_mmi") or s["lr"] <= 0 for s, _ in stages
        )
    ):
        raise ValueError("invalid training configuration")
    decoder = cfg["decoder"]
    if (
        decoder["beam"] <= 0
        or decoder["max_active"] < 1
        or min(decoder["lm_scale"], decoder["word_cost"]) < 0
    ):
        raise ValueError("invalid decoder configuration")
    checkpoint = run / "checkpoint.npz"
    if not resume and run.exists() and any(run.iterdir()):
        raise FileExistsError("nonempty run directory, choose a new run or --resume")
    net = Network(cfg["network"], len(phones), cfg["seed"])
    print(
        "utterances",
        len(items),
        "pdfs",
        len(phones),
        "parameters",
        sum(x.size for x in net.params.values()),
        flush=True,
    )
    signature = hashlib.sha256(
        json.dumps([cfg, phones, lex, sentences], sort_keys=True).encode()
    )
    if cfg["initial_model"]:
        initial = base / cfg["initial_model"]
        manifest = validate(initial, True)
        meta = json.loads((initial / "model.json").read_text())
        if (
            manifest["family"] != "monophone-tdnnf"
            or manifest["phones"][1:] != phones
            or meta["network"] != net.spec
        ):
            raise ValueError("incompatible training network or phone mapping")
        signature.update(manifest["files"]["weights.npz"]["sha256"].encode())
        with np.load(initial / "weights.npz") as weights:
            net.load(weights)
    tree = None
    context_cfg = cfg.get("context")
    if context_cfg is not None:
        if not cfg["initial_model"]:
            raise ValueError("context training requires a monophone initial_model")
        cache = run / "tree.json"
        if resume and cache.is_file():
            tree = json.loads(cache.read_text())
        else:
            front = MFCC()
            stats = {}
            for (_, _, path), words in zip(items, sentences):
                x = audio(path)
                features = front(x.astype("f"))
                scores, _ = net.forward(features, frozen=True)
                graph, alignment = anchored_labels(
                    scores, x, words, lex, context_cfg.get("anchor_width", 1.5),
                    True, return_states=True
                )
                accumulate_alignment(stats, graph, alignment, features[::3])
            tree = fit_tree(stats, len(phones),
                            max_pdfs=context_cfg.get("max_pdfs", 500),
                            min_frames=context_cfg.get("min_frames", 100),
                            groups=[[phones.index(p) for p in group if p in phones]
                                    for group in context_cfg.get("groups", [])])
            run.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(tree))
            tmp.replace(cache)
        net = initialize_network(net, tree, cfg["seed"])
        signature.update(json.dumps(tree, sort_keys=True).encode())
        print("context pdfs", tree["pdf_count"], flush=True)
    for uid, _, path in items:
        signature.update(json.dumps([uid, digest(path)]).encode())
    signature = signature.hexdigest()
    run.mkdir(parents=True, exist_ok=True)
    state = {}
    if cfg["optimizer"] == "adam":
        state = {
            prefix + k: np.zeros_like(v)
            for prefix in ("m/", "v/")
            for k, v in net.params.items()
        }
    step = 0
    if resume:
        with np.load(checkpoint) as last:
            if str(last["signature"]) != signature:
                raise ValueError("configuration, corpus or mapping changed")
            net.load(last)
            step = int(last["step"])
            for k in state:
                state[k][:] = last[k]
    else:
        save(checkpoint, net, state, signature, step)
    front = MFCC()
    lm_kind = cfg.get("phone_lm", "uniform")
    if lm_kind not in ("uniform", "bigram"):
        raise ValueError("phone_lm must be uniform or bigram")
    phone_lm = (
        estimate_phone_bigram(sentences, lex, len(phones),
                              cfg.get("phone_lm_smoothing", 1.0))
        if lm_kind == "bigram" else None
    )
    den = (phone_loop(len(phones), phone_lm) if tree is None else
           context_loop(lex, len(phones), tree, phone_lm))
    batches = (len(items) + batch - 1) // batch
    log = run / "training.jsonl"
    if resume and log.exists():
        records = log.read_text().splitlines()
        log.write_text("".join(line + "\n" for line in records[:step]))
    for epoch, (stage, local_epoch) in enumerate(stages):
        # A checkpoint can precede the atomic export at the same step.
        # On equality the batch range is empty but the snapshot is still due.
        if step > (epoch + 1) * batches:
            continue
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(items))
        refine = local_epoch >= stage.get("realign_from", stage["epochs"] + 1)
        for b in range(step - epoch * batches, batches):
            begin = time.perf_counter()
            frames = 0
            ids = order[b * batch : (b + 1) * batch]
            grad = {k: np.zeros_like(v) for k, v in net.params.items()}
            loss = 0.0
            for i in ids:
                uid, _, path = items[i]
                x = audio(path)
                if len(x) < 400:
                    raise ValueError("short recording " + uid)
                scores, tape = net.forward(
                    front(x.astype("f")),
                    update=True,
                    frozen=stage.get("freeze_bn", False),
                )
                frames += len(scores)
                words = sentences[i]
                if stage["objective"] == "ce":
                    if tree is not None and stage.get("anchor_width", 0) > 0:
                        labels = anchored_labels(scores, x, words, lex, stage["anchor_width"],
                                                 refine, tree=tree, phone_lm=phone_lm)
                    elif tree is not None:
                        labels, _ = viterbi(scores, transcript(words, lex, len(phones), phone_lm, tree))
                    elif stage.get("anchor_width", 0) > 0:
                        labels = anchored_labels(
                            scores, x, words, lex, stage["anchor_width"], refine
                        )
                    elif refine:
                        labels, _ = viterbi(scores, transcript(words, lex, len(phones)))
                    else:
                        labels = bootstrap(words, lex, len(scores))
                    value, dy = cross_entropy(scores, labels)
                else:
                    value, dy = lf_mmi(
                        scores, transcript(words, lex, len(phones), phone_lm, tree), den
                    )
                loss += value / len(ids)
                for k, v in net.backward(tape, dy).items():
                    grad[k] += v / len(ids)
            step += 1
            norm = update(net, grad, state, step, stage["lr"], cfg)
            record = {
                "epoch": epoch + 1,
                "step": step,
                "loss": loss,
                "gradient": norm,
                "frames": frames,
                "count": len(ids),
                "seconds": time.perf_counter() - begin,
            }
            with log.open("a") as f:
                print(json.dumps(record), file=f)
            if step % cfg["checkpoint_batches"] == 0 or b + 1 == batches:
                save(checkpoint, net, state, signature, step)
                print(
                    "epoch",
                    epoch + 1,
                    "step",
                    step,
                    stage["objective"],
                    "batch loss",
                    round(loss, 6),
                    flush=True,
                )
        if (epoch + 1 < len(stages) and stages[epoch+1][0]["objective"] != stage["objective"]
                and cfg.get("export_stages")):
            snapshot = run / f"epoch-{epoch+1}"
            if snapshot.exists():
                validate(snapshot, True)
            else:
                pending = run / "stage.tmp"
                export(pending, net, phones, lex, sentences, decoder, tree)
                validate(pending, True)
                pending.rename(snapshot)
    target = run / "model"
    if target.exists():
        validate(target, True)
    else:
        pending = run / "export.tmp"
        export(pending, net, phones, lex, sentences, decoder, tree)
        validate(pending, True)
        pending.rename(target)
    return target
