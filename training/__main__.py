import argparse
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
    "exp/net/final.mdl exp/net/tree",
    "exp/graph/static.fst exp/graph/words.txt",
]


def doctor():
    print(platform.platform(), sys.version, "free GiB", shutil.disk_usage(".").free >> 30)
    for name in ("bash", "wsl", "gcc", "make", "lmplz", "fstconvert", "tree-info", "nvcc", "nvidia-smi"):
        print(name, shutil.which(name) or "missing")
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free,driver_version", "--format=csv"])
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
            for name in ("final.ie", "final.mat", "final.dubm", "global_cmvn.stats", "online_cmvn.conf"):
                shutil.copyfile(src / name, out / name)
            write(out / "splice.conf", (src / "splice_opts").read_text().split())
        silence = (root / "data/lang/phones/silence.csl").read_text().strip()
        write(p / "conf/model.conf", [
            "--min-active=20", "--max-active=3000", "--beam=12", "--lattice-beam=6",
            "--acoustic-scale=1", "--frame-subsampling-factor=3",
            "--endpoint.silence-phones="+silence, "--endpoint.rule3.min-trailing-silence=1",
        ])
        stream = Stream(Model(p))
        stream.accept(bytes(32000))
        stream.flush()
        del stream
        p.rename(dest)


def validate(root, stage):
    names = OUTPUT[stage].split()
    if stage == 2 and json.loads((root / "profile.json").read_text())["ivector"]:
        names[0] = "data/train_sp/feats.scp"
        names.extend(["exp/extractor/final.ie", "exp/ivectors_train/ivector_online.scp"])
    for name in names:
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"stage {stage}: missing or empty {path}")


def run(args):
    root = args.run.resolve()
    if args.command == "package":
        return package(root)
    state = root / "run.json"
    if args.command == "resume":
        config = json.loads(state.read_text(encoding="utf8"))
    else:
        config = dict(manifest=str(args.manifest.resolve()), profile=args.profile, epochs=args.epochs if args.epochs is not None else PROFILES[args.profile]["epochs"], gpu=args.gpu,
                      extra=str(args.extra.resolve()) if args.extra else "",
                      source=str(args.source.resolve()) if args.source else "")
    profile = dict(PROFILES[config["profile"]], epochs=config["epochs"])
    source = config["source"]
    if source:
        for name in ("exp/net/final.mdl", "exp/tree/tree", "exp/tree/ali.1.gz",
                     "exp/sat/final.mdl", "data/lang/phones.txt", "conf/hi.conf"):
            if not (Path(source) / name).is_file():
                raise ValueError(f"need original training run with {name}")
    if config["epochs"] < 1:
        raise ValueError("epochs must be positive")
    stages = [i for i in range(len(OUTPUT)) if not (source and i == 3)]
    if args.dry_run:
        print(profile)
        for i in stages:
            print(i, "prepare" if not i else f"bash recipe.sh {i}", "->", OUTPUT[i])
        return
    if args.command != "resume":
        root.mkdir(parents=True, exist_ok=False)
        write(root / "profile.json", [json.dumps(profile)])
        write(state, [json.dumps(config)])
        write(root / "recipe.sh", RECIPE.read_text(encoding="utf8").splitlines())
    for i in stages:
        marker = root / f"{i}.done"
        if marker.exists():
            validate(root, i)
            continue
        if i == 0:
            prepare(root, Path(config["manifest"]), Path(config["extra"]) if config["extra"] else None)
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
            write(root / "path.sh", [f"export KALDI_ROOT={kaldi}",
                  ". $KALDI_ROOT/tools/config/common_path.sh",
                  "export PATH=$PWD/utils:$PATH", "export LC_ALL=C"])
            if i == 5 and not source:
                info = subprocess.check_output(["bash", "-ec", ". ./path.sh; tree-info exp/tree/tree"], cwd=root, text=True)
                pdfs = int(re.search(r"num-pdfs\s+(\d+)", info)[1])
                write(root / "exp/net/configs/network.xconfig", network(profile, pdfs))
            with (root / f"{i}.log").open("ab") as log:
                subprocess.run(["bash", "recipe.sh", str(i)], cwd=root,
                    env=dict(os.environ, SOURCE=source, GPU=config["gpu"], **{k.upper(): str(v) for k,v in profile.items()}),
                    stdout=log, stderr=subprocess.STDOUT, check=True)
        validate(root, i)
        marker.touch()
        if args.command == "prepare":
            break


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    for action in ("prepare", "train", "finetune", "resume", "package"):
        p = sub.add_parser(action)
        p.add_argument("--run", type=Path, required=True)
        if action != "package":
            p.add_argument("--dry-run", action="store_true")
        if action in ("prepare", "train", "finetune"):
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--extra", type=Path)
            p.add_argument("--epochs", type=int)
            p.add_argument("--profile", choices=PROFILES, default="smoke")
            p.add_argument("--gpu", choices=["yes", "no"], default="no")
            p.set_defaults(source=None)
            if action == "finetune":
                p.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "doctor":
        doctor()
    else:
        run(args)


if __name__ == "__main__":
    main()
