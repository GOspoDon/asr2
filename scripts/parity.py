"""Reference-only Kaldi subprocesses. No external ASR calls during replay."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from ruasr2 import Model
from ruasr2.adaptation import Online
from ruasr2.evaluate import audio
from ruasr2.nnet import eval_node


def compare(actual, expected, atol=1e-3, rtol=1e-4):
    a, b = [np.asarray(x, dtype="d") for x in (actual, expected)]
    if (
        not a.size
        or a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError(f"invalid reference or output: {a.shape}, {b.shape}")
    err = np.abs(a - b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dict(
        max_abs=float(err.max()),
        mean_abs=float(err.mean()),
        relative=float(np.linalg.norm(err) / max(np.linalg.norm(b), 1e-12)),
        rmse=float(np.sqrt(np.mean(err**2))),
        cosine=float(np.vdot(a, b) / norm) if norm else None,
        passed=bool(np.allclose(a, b, atol=atol, rtol=rtol)),
    )


def matrix(cmd, cwd):
    data = subprocess.check_output(cmd, cwd=cwd, text=True)
    return np.loadtxt(
        data.split("[", 1)[1].split("]", 1)[0].splitlines(), ndmin=2, dtype="f"
    )


def collect(m, wav, features, vector, layers):
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        base = m.directory.resolve()
        (cwd / "wav.scp").write_text(f"utt {wav.resolve()}\n", encoding="utf8")
        ref = {
            "mfcc": matrix(
                [
                    "compute-mfcc-feats",
                    "--config=" + str(base / "conf/mfcc.conf"),
                    "--dither=0",
                    "scp:wav.scp",
                    "ark,t:-",
                ],
                cwd,
            )
        }
        subprocess.run(
            ["nnet3-am-copy", "--raw=true", base / "am/final.mdl", "net.raw"],
            cwd=cwd,
            check=True,
        )
        with (cwd / "x.ark").open("w") as f:
            np.savetxt(f, features, fmt="%.9g", header="utt [", footer="]", comments="")
        opts = []
        if vector is not None:
            (cwd / "v.ark").write_text(
                "utt [ " + " ".join(map(str, vector[0])) + " ]\n"
            )
            opts = ["--ivectors=ark,t:v.ark"]
            ref["fixed_vector"] = vector
        for name in layers:
            desc = m.nodes[name]["desc"] if name == "output" else name
            (cwd / "node.conf").write_text(f"output-node name=output input={desc}\n")
            subprocess.run(
                ["nnet3-copy", "--nnet-config=node.conf", "net.raw", "tap.raw"],
                cwd=cwd,
                check=True,
            )
            ref[name] = matrix(
                [
                    "nnet3-compute",
                    "--use-gpu=no",
                    *opts,
                    "tap.raw",
                    "ark,t:x.ark",
                    "ark,t:-",
                ],
                cwd,
            )
        return ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    m = Model(args.model)
    features = m.front(audio(args.wav).astype("f"))
    vector = Online(m.extractor).update(features, finish=True) if m.extractor else None
    if len(features) <= m.left + m.right:
        parser.error("recording shorter than network context")
    if args.collect:
        layers = [
            k
            for k, n in m.nodes.items()
            if n["kind"] == "component" and "xent" not in k
        ]
        ref = collect(m, args.wav, features, vector, layers + ["output"])
        with args.fixture.open("xb") as f:
            np.savez_compressed(f, **ref)
    with np.load(args.fixture, allow_pickle=False) as ref:
        cache = {"input": features}
        if vector is not None:
            cache["ivector"] = ref["fixed_vector"]
        metrics = {"mfcc": compare(features, ref["mfcc"])}
        region = slice(m.left, len(features) - m.right)
        for key in ref.files:
            if key not in ("mfcc", "fixed_vector"):
                x = eval_node(key, m.nodes, m.comps, cache, len(features))
                metrics[key] = compare(x[region], ref[key][region])
        first = next((k for k, v in metrics.items() if not v["passed"]), None)
        print(json.dumps(dict(first_failure=first, layers=metrics), indent=2))
        if first:
            raise SystemExit(1)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
