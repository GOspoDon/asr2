import argparse
import hashlib
import time
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .profiles import PROFILES, network
from .corpus import prepare, write

RECIPE = Path(__file__).with_name("recipe.sh")
OUTPUT = [
    "data/train/text data/train/wav.scp dict/lexicon.txt lm.txt",
    "data/lang/G.fst data/lang/L_disambig.fst",
    "data/train/feats.scp data/hi/feats.scp data/hi/cmvn.scp",
    "exp/sat/final.mdl exp/sat/tree",
    "exp/tree/tree exp/tree/final.mdl exp/lats/lat.1.gz",
    "exp/net/final.mdl exp/net/tree exp/net/den.fst exp/net/normalization.fst",
    "exp/graph/static.fst exp/graph/words.txt",
]


def doctor():
    print(
        platform.platform(), sys.version, "free GiB", shutil.disk_usage(".").free >> 30
    )
    for name in (
        "bash",
        "wsl",
        "gcc",
        "make",
        "lmplz",
        "fstconvert",
        "tree-info",
        "nvcc",
        "nvidia-smi",
    ):
        print(name, shutil.which(name) or "missing")
    if shutil.which("nvidia-smi"):
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,driver_version",
                "--format=csv",
            ]
        )
    print("KALDI_ROOT", os.getenv("KALDI_ROOT", "missing"))


def package(root):
    from ruasr2 import Model, Stream

    dest = root / "model"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp) / "bundle"
        for src, dst in [
            ("exp/net/final.mdl", "am/final.mdl"),
            ("exp/graph/static.fst", "graph/HCLG.fst"),
            ("exp/graph/words.txt", "graph/words.txt"),
            ("conf/hi.conf", "conf/mfcc.conf"),
        ]:
            (p / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / src, p / dst)
        if json.loads((root / "profile.json").read_text())["ivector"]:
            src = root / "exp/extractor"
            out = p / "ivector"
            out.mkdir()
            for name in (
                "final.ie",
                "final.mat",
                "final.dubm",
                "global_cmvn.stats",
                "online_cmvn.conf",
            ):
                shutil.copyfile(src / name, out / name)
            write(out / "splice.conf", (src / "splice_opts").read_text().split())
        silence = (root / "data/lang/phones/silence.csl").read_text().strip()
        write(
            p / "conf/model.conf",
            [
                "--min-active=20",
                "--max-active=3000",
                "--beam=12",
                "--lattice-beam=6",
                "--acoustic-scale=1",
                "--frame-subsampling-factor=3",
                "--endpoint.silence-phones=" + silence,
                "--endpoint.rule3.min-trailing-silence=1",
            ],
        )
        stream = Stream(Model(p))
        stream.accept(bytes(32000))
        stream.flush()
        del stream
        p.rename(dest)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(root, config):
    manifest = Path(config["manifest"])
    files = [manifest, root / "run.json", root / "recipe.sh", root / "profile.json"]
    if config["extra"]:
        files.append(Path(config["extra"]))
    if config["source"]:
        files.append(Path(config["source"]) / "exp/net/final.mdl")
    h = hashlib.sha256()
    for path in files:
        h.update(digest(path).encode())
    with manifest.open(encoding="utf-8-sig") as f:
        for line in f:
            h.update(digest(manifest.parent / json.loads(line)["audio"]).encode())
    return h.hexdigest()


def validate(root, stage):
    names = OUTPUT[stage].split()
    if stage == 6:
        names.extend(
            f"exp/net/decode_{split}/lat.1.gz"
            for split in ("dev", "test")
            if (root / "data" / split).is_dir()
        )
    if stage == 2 and json.loads((root / "profile.json").read_text())["ivector"]:
        names[0] = "data/train_sp/feats.scp"
        names.extend(
            ["exp/extractor/final.ie", "exp/ivectors_train/ivector_online.scp"]
        )
    hashes = {}
    for name in names:
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"stage {stage}: missing or empty {path}")
        hashes[name] = digest(path)
    return hashes


def run(args):
    root = args.run.resolve()
    if args.command == "package":
        for stage in (0, 1, 2, 4, 5, 6):
            marker = root / f"{stage}.done"
            if json.loads(marker.read_text())["outputs"] != validate(root, stage):
                raise ValueError(f"stage {stage}: outputs changed")
        return package(root)
    state = root / "run.json"
    if args.command == "resume":
        config = json.loads(state.read_text(encoding="utf8"))
    else:
        config = dict(
            ivector=getattr(args, "ivector", False),
            manifest=str(args.manifest.resolve()),
            profile=args.profile,
            epochs=(
                args.epochs
                if args.epochs is not None
                else PROFILES[args.profile]["epochs"]
            ),
            gpu=args.gpu,
            extra=str(args.extra.resolve()) if args.extra else "",
            source=str(args.source.resolve()) if args.source else "",
        )
    profile = dict(PROFILES[config["profile"]], epochs=config["epochs"])
    if config.get("ivector") and config["profile"] != "smoke":
        raise ValueError("--ivector only overrides the smoke profile")
    if config.get("ivector"):
        profile["ivector"] = 40
    source = config["source"]
    reuse_sat = False
    if source:
        from .inspect import inspect

        report = inspect(source)
        if not report["transfer_learning_ready"]:
            raise ValueError(json.dumps(report))
        reuse_sat = report["acoustic_finetune_ready"]
        profile["ivector"] = report["ivector"]
    if config["epochs"] < 1:
        raise ValueError("epochs must be positive")
    stages = [i for i in range(len(OUTPUT)) if not (reuse_sat and i == 3)]
    if not 0 <= args.stage <= args.stop_stage < len(OUTPUT):
        raise ValueError("invalid stage range")
    stages = [i for i in stages if i <= args.stop_stage]
    if args.dry_run:
        print(profile)
        for i in stages:
            if i < args.stage:
                continue
            print(i, "prepare" if not i else f"bash recipe.sh {i}", "->", OUTPUT[i])
        return
    if args.command != "resume":
        if args.stage:
            raise ValueError("use resume for a later stage")
        root.mkdir(parents=True, exist_ok=False)
        write(root / "profile.json", [json.dumps(profile)])
        write(state, [json.dumps(config)])
        write(root / "recipe.sh", RECIPE.read_text(encoding="utf8").splitlines())
        write(root / "inputs.sha256", [inputs(root, config)])
    elif (
        json.loads((root / "profile.json").read_text()) != profile
        or inputs(root, config) != (root / "inputs.sha256").read_text().strip()
    ):
        raise ValueError("inputs or profile changed; create a new run")
    for i in stages:
        marker = root / f"{i}.done"
        if marker.exists():
            if not marker.stat().st_size:
                raise ValueError(f"legacy stage marker {marker}; start a new run")
            if json.loads(marker.read_text())["outputs"] != validate(root, i):
                raise ValueError(f"stage {i}: outputs changed")
            continue
        if i < args.stage:
            raise ValueError(f"missing prerequisite stage {i}")
        started = time.monotonic()
        if i == 0:
            prepare(
                root,
                Path(config["manifest"]),
                Path(config["extra"]) if config["extra"] else None,
            )
        else:
            if platform.system() != "Linux":
                raise RuntimeError("run training inside Linux/WSL2, with Linux paths")
            kaldi = Path(os.environ["KALDI_ROOT"]).resolve()
            for path in (root, kaldi, source):
                if path and not re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(path)):
                    raise ValueError(f"unsupported Kaldi path {path}")
            for name in ("steps", "utils"):
                target = (kaldi / "egs/wsj/s5" / name).resolve(strict=True)
                if not (root / name).exists():
                    (root / name).symlink_to(target, target_is_directory=True)
            write(
                root / "path.sh",
                [
                    f"export KALDI_ROOT={kaldi}",
                    ". $KALDI_ROOT/tools/config/common_path.sh",
                    "export PATH=$PWD/utils:$KALDI_ROOT/tools/openfst/bin:$PATH",
                    "export LC_ALL=C",
                ],
            )
            if i == 5 and not source:
                info = subprocess.check_output(
                    ["bash", "-ec", ". ./path.sh; tree-info exp/tree/tree"],
                    cwd=root,
                    text=True,
                )
                pdfs = int(re.search(r"num-pdfs\s+(\d+)", info)[1])
                write(root / "exp/net/configs/network.xconfig", network(profile, pdfs))
            with (root / f"{i}.log").open("ab") as log:
                subprocess.run(
                    ["bash", "recipe.sh", str(i)],
                    cwd=root,
                    env=dict(
                        os.environ,
                        SOURCE=source,
                        GPU=config["gpu"],
                        **{k.upper(): str(v) for k, v in profile.items()},
                    ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        record = dict(outputs=validate(root, i), seconds=time.monotonic() - started)
        write(marker.with_suffix(".tmp"), [json.dumps(record)])
        marker.with_suffix(".tmp").replace(marker)
        if args.command == "prepare":
            break


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    lm = sub.add_parser("adapt-lm")
    for key in ("model", "text", "output"):
        lm.add_argument("--" + key, type=Path, required=True)
    lm.add_argument("--lexicon", type=Path)
    lm.add_argument("--strength", type=float, default=10)
    sub.add_parser("inspect-model").add_argument("--model", type=Path, required=True)
    sub.add_parser("doctor")
    smoke_parser = sub.add_parser("smoke-test")
    for key in ("run", "manifest", "wav"):
        smoke_parser.add_argument("--" + key, type=Path, required=True)
    smoke_parser.add_argument("--ivector", action="store_true")
    for action in ("prepare", "train", "finetune", "resume", "package"):
        p = sub.add_parser(action)
        p.add_argument("--run", type=Path, required=True)
        if action != "package":
            p.add_argument("--stage", type=int, default=0)
            p.add_argument("--stop-stage", type=int, default=6)
            p.add_argument("--dry-run", action="store_true")
        if action in ("prepare", "train", "finetune"):
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--extra", type=Path)
            p.add_argument(
                "--ivector",
                action="store_true",
                help="enable 40-D adaptation for smoke",
            )
            p.add_argument("--epochs", type=int)
            p.add_argument("--profile", choices=PROFILES, default="smoke")
            p.add_argument("--gpu", choices=["yes", "no"], default="no")
            p.set_defaults(source=None)
            if action == "finetune":
                p.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "adapt-lm":
        if (args.model / "exp/net/tree").exists():
            from .rebuild import rebuild

            return rebuild(args.model, args.text, args.output, args.lexicon)
        if args.lexicon:
            parser.error("--lexicon requires a training run with the context tree")
        from .lm import adapt

        return adapt(args.model, args.text, args.output, args.strength)
    if args.command == "inspect-model":
        from .inspect import inspect

        print(json.dumps(inspect(args.model), indent=2, ensure_ascii=False))
        return
    if args.command == "smoke-test":
        from .smoke import smoke

        return smoke(args.run, args.manifest, args.wav, args.ivector)
    if args.command == "doctor":
        doctor()
    else:
        run(args)


if __name__ == "__main__":
    main()
