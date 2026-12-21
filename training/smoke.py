"""Exercise an actual Chain run and inspect the resulting acoustic scores."""

import json
import re
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ruasr2 import Model, Stream
from ruasr2.kaldi import read_network


def smoke(root, manifest, wav, ivector=False):
    cmd = [sys.executable, "-m", "training"]
    opts = ["--ivector"] if ivector else []
    subprocess.run(
        cmd + ["train", "--manifest", manifest, "--run", root, *opts], check=True
    )
    subprocess.run(cmd + ["package", "--run", root], check=True)
    net = root / "exp/net"
    initial = read_network(net / "0.mdl")[3]
    model = Model(root / "model")
    changed = []
    for name, component in model.comps.items():
        if "W" in component:
            before, after = initial[name]["W"], component["W"]
            if before.shape != after.shape or not np.isfinite(after).all():
                raise ValueError(f"invalid weights: {name}")
            if not np.array_equal(before, after):
                changed.append(name)
    losses = []
    for log in (net / "log").glob("train.*.log"):
        for line in log.read_text(errors="replace").splitlines():
            if "Overall average objective function" in line:
                losses.append(float(re.search(r" is (\S+)", line)[1]))
    if not losses or not np.isfinite(losses).all() or not changed:
        raise ValueError("missing finite training objectives or changed parameters")
    x, rate = sf.read(wav, always_2d=True)
    audio = np.clip(
        np.rint(resample_poly(x.mean(axis=1), 16000, rate) * 32768), -32768, 32767
    ).astype("<i2")
    scores = model.acoustic_scores(audio)
    if (
        not scores.size
        or scores.shape[1] != model.manifest["pdfs"]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid acoustic scores")
    stream = Stream(model, endpoint=False)
    stream.accept(audio)
    print(
        json.dumps(
            dict(
                text=stream.flush(),
                scores=scores.shape,
                changed=changed,
                objectives=losses,
            )
        )
    )
