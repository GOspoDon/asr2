import json
from pathlib import Path

PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text())


def network(p, pdfs):
    h, b, d, v = (p[k] for k in ("hidden", "bottleneck", "prefinal", "ivector"))
    if not (
        0 < b < h
        and 0 < d < h
        and pdfs > 0
        and v >= 0
        and p["strides"]
        and all(s in (0, 1, 3) for s in p["strides"])
    ):
        raise ValueError("invalid TDNN-F dimensions or strides")
    lines = [f"input dim={v} name=ivector"] if v else []
    lines.append("input dim=40 name=input")
    vector = ",ReplaceIndex(ivector,t,0)" if v else ""
    lines.extend(
        [
            f"fixed-affine-layer name=lda input=Append(-1,0,1{vector}) affine-transform-file=exp/net/configs/lda.mat",
            f"relu-batchnorm-dropout-layer name=tdnn1 dim={h} l2-regularize=0.008 "
            "dropout-proportion=0.0 dropout-per-dim=true dropout-per-dim-continuous=true",
        ]
    )
    for i, stride in enumerate(p["strides"], 2):
        lines.append(
            f"tdnnf-layer name=tdnnf{i} dim={h} bottleneck-dim={b} time-stride={stride} "
            f"l2-regularize=0.008 dropout-proportion=0.0 bypass-scale={p['bypass']}"
        )
    lines.append(
        f"linear-component name=prefinal-l dim={d} l2-regularize=0.008 orthonormal-constraint=-1.0"
    )
    for branch, name, option in (
        ("chain", "output", "include-log-softmax=false"),
        ("xent", "output-xent", "learning-rate-factor=5"),
    ):
        lines.append(
            f"prefinal-layer name=prefinal-{branch} input=prefinal-l big-dim={h} small-dim={d} l2-regularize=0.008"
        )
        lines.append(
            f"output-layer name={name} dim={pdfs} {option} l2-regularize=0.002"
        )
    return lines
