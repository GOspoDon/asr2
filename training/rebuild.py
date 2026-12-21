"""Recompile a static graph in a fresh directory using an ASR2 training run."""

import shutil
import subprocess
import tempfile

from ruasr2 import Model
from ruasr2.g2p import g2p_word, normalize_text
from .corpus import write
from .lm import checksum


def rebuild(run, text, dest, lexicon=None):
    run, dest = run.resolve(), dest.resolve()
    if dest.exists() or dest.is_relative_to(run):
        raise ValueError("use a new output outside the source experiment")
    bundle = run / "model"
    if checksum(bundle / "am/final.mdl") != checksum(run / "exp/net/final.mdl"):
        raise ValueError("packaged network does not match experiment")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        for name in ("utils", "steps"):
            (root / name).symlink_to(
                (run / name).resolve(strict=True), target_is_directory=True
            )
        for name in (
            "path.sh",
            "exp/net/tree",
            "exp/net/final.mdl",
            "data/chain/topo",
            "data/chain/phones.txt",
        ):
            (root / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(run / name, root / name)
        shutil.copytree(run / "dict", root / "dict")
        allowed = set((root / "dict/nonsilence_phones.txt").read_text().split())
        path = root / "dict/lexicon.txt"
        entries = set(path.read_text(encoding="utf8").splitlines())
        if lexicon:
            for line in lexicon.read_text(encoding="utf8").splitlines():
                word, *phones = line.split()
                if (
                    normalize_text(word) != [word]
                    or not phones
                    or not set(phones) <= allowed
                ):
                    raise ValueError(f"invalid pronunciation: {line}")
                entries.add(line)
        known = {line.split()[0] for line in entries}
        sentences = []
        for line in text.read_text(encoding="utf-8-sig").splitlines():
            tokens = normalize_text(line)
            if tokens:
                sentences.append(" ".join(tokens))
            for word in set(tokens) - known:
                phones = g2p_word(word)
                if not phones or not set(phones) <= allowed:
                    raise ValueError(f"provide a compatible pronunciation for {word}")
                entries.add(" ".join([word] + phones))
                known.add(word)
        if not sentences:
            raise ValueError("empty LM corpus")
        write(path, sorted(entries))
        write(root / "lm.txt", sentences)
        subprocess.run(
            [
                "bash",
                "-ec",
                """
. ./path.sh
utils/prepare_lang.sh --phone-symbol-table data/chain/phones.txt dict '<unk>' scratch lang
cmp lang/phones.txt data/chain/phones.txt
cp data/chain/topo lang/topo
lmplz -o 3 --discount_fallback --prune 0 0 1 --memory 256M < lm.txt > lm.arpa
arpa2fst --disambig-symbol='#0' --read-symbol-table=lang/words.txt lm.arpa lang/G.fst
utils/mkgraph.sh --self-loop-scale 1.0 lang exp/net graph
fstconvert --fst_type=const graph/HCLG.fst static.fst
""",
            ],
            cwd=root,
            check=True,
        )
        out = root / "result"
        for name in ("am", "conf", "ivector"):
            if (bundle / name).exists():
                shutil.copytree(bundle / name, out / name)
        (out / "graph").mkdir()
        shutil.copyfile(root / "static.fst", out / "graph/HCLG.fst")
        shutil.copyfile(root / "graph/words.txt", out / "graph/words.txt")
        shutil.copyfile(root / "lm.arpa", out / "lm.arpa")
        if checksum(out / "am/final.mdl") != checksum(bundle / "am/final.mdl"):
            raise ValueError("acoustic checksum changed")
        Model(out)
        out.rename(dest)
