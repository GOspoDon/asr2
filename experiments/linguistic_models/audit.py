"""Инвентаризация обучающих текстов. Без построения G и декодирования."""
import ast
import bz2
from collections import Counter
import hashlib
import json
import re
from .prepare import BASE, RU, OUT, CACHE, norm, sha, dump

E11 = BASE / "experiments/E11"
AUDIT = OUT.parent / "corpus_audit"
TARGETS = (100000, 500000, 1000000, 3000000, 5000000, 10000000)


def keys(text):
    seq = tuple(norm(text).replace("ё", "е").split())
    if seq:
        yield seq
    for i in range(len(seq)-4):
        yield seq[i:i+5]


def blocked():
    # Только литерал PROMPTS из локальной подготовки E10.
    tree = ast.parse((BASE/"e10/general.py").read_text(encoding="utf-8-sig"))
    prompts = next(ast.literal_eval(n.value) for n in tree.body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0],"id","")=="PROMPTS")
    texts = [t for k,t in prompts if k!="free"]
    for folder in ("dev","dev_small","dev_mic","dev_general","test","golos_full/test"):
        path = BASE/"data"/folder/"text"
        if path.exists():
            texts.extend(line.split(maxsplit=1)[1] for line in
                         path.read_text(encoding="utf-8-sig").splitlines())
    pilot = BASE/"experiments/E09/pilot.txt"
    if pilot.exists():
        texts.extend(pilot.read_text(encoding="utf8").splitlines())
    return {k for t in texts for s in re.split(r"[.!?…]+",t)+[t] for k in keys(s)}


def phrases(path):
    if path.suffix==".bz2":
        with bz2.open(path,"rt",encoding="utf8") as f:
            for line in f:
                _,lang,t,author,*_ = line.rstrip("\n").split("\t")
                yield t if lang=="rus" and author and author!=r"\N" else None
    else:
        with path.open(encoding="utf8") as f:
            for line in f:
                if path.suffix==".conllu":
                    if line.startswith("# text = "):
                        yield line[9:].strip()
                else:
                    yield line.split(maxsplit=1)[1].strip()


def scan():
    checks = json.loads((OUT/"validation.json").read_text(encoding="utf8"))
    refs = json.loads((CACHE/"refs.json").read_text(encoding="utf8"))
    test = set(refs.values())
    assert len(refs)==150 and len(test)==checks["test_unique"]
    assert sha(RU/"manifest.json")==checks["model_hash"]["models/russian/manifest.json"]
    assert sha(RU/"words.txt")==json.loads((RU/"manifest.json").read_text())["files"]["words.txt"]["sha256"]
    ids = {w:int(i) for w,i in (r.split() for r in (RU/"words.txt").read_text(encoding="utf8").splitlines())
           if w not in {"<eps>","!SIL","[unk]","#0","</s>"}}
    assert len(ids)==checks["vocab"]
    exclude = blocked()
    invalid = re.compile("[0-9A-Za-z@#]|[!?…] +[А-ЯЁ]|[.] +[А-ЯЁ]")
    valid = re.compile("[а-яё]+")
    seen, lengths, stats = set(), Counter(), {}
    AUDIT.mkdir(exist_ok=True)
    sources = checks["source_files"]
    paths = [(k,E11/k) for k in sources]
    paths.extend((k,BASE/"data"/k/"text") for k in ("golos_full/train","E12/train","train"))
    with (CACHE/"audit.ids").open("w",encoding="ascii") as output:
        for name,path in paths:
            digest = sha(path)
            if name in sources:
                assert digest==sources[name]["sha256"]
            c = Counter()
            for t in phrases(path):
                c["raw"] += 1
                if not t or invalid.search(t):
                    continue
                text = norm(t)
                words = text.split()
                if not 3<=len(words)<=24 or not all(map(valid.fullmatch,words)):
                    continue
                if any(k in exclude for k in keys(text)):
                    c["blocked_e11"] += 1
                    continue
                key = hashlib.sha256(text.replace("ё","е").encode()).digest()
                if key in seen:
                    c["duplicate"] += 1
                    continue
                seen.add(key)
                c["eligible"] += 1
                c["eligible_tokens"] += len(words)
                if text in test:
                    c["pilot_match"] += 1
                    continue
                if not all(w in ids for w in words):
                    c["oov_sentences"] += 1
                    continue
                c["accepted"] += 1
                c["tokens"] += len(words)
                lengths[len(words)] += 1
                print(*(ids[w] for w in words),file=output)
            stats[name] = dict(c,sha256=digest)
            print(name,c,flush=True)
            if name in sources:
                assert c["eligible"]==sources[name]["eligible"]
    dump(AUDIT/"inventory.json",dict(sources=stats,lengths=lengths,targets=TARGETS,
                                    vocab=len(ids),unique_test=len(test)))


if __name__=="__main__":
    scan()
