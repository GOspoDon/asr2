"""Независимая сверка пилотных эталонов и достижимости постоянных долей."""
import csv
import json
import random
from .audit import AUDIT, TARGETS
from .prepare import BASE, RU, CACHE, OUT, norm, sha, table, csvout


def main():
    inv = json.loads((AUDIT/"inventory.json").read_text())
    checks = json.loads((OUT/"validation.json").read_text())
    refs = json.loads((CACHE/"refs.json").read_text())
    rng = random.Random(42)
    original = []
    for folder,n in (("dev",50),("test",60),("E12/dev",20),("E12/test",20)):
        path = BASE/"data"/folder/"text"
        assert sha(path)==checks["ref_files"][folder]
        texts = table(path)
        original.extend(norm(texts[k]) for k in rng.sample(sorted(texts),n))
    assert original==[refs[f"u{i:03}"] for i in range(1,151)]
    ids = {w:i for w,i in (r.split() for r in (RU/"words.txt").read_text(encoding="utf8").splitlines())
           if w not in {"<eps>","!SIL","[unk]","#0","</s>"}}
    allowed = set(ids.values())
    test = {" ".join(ids.get(w,"OOV") for w in t.split()) for t in original}
    lengths = {"tatoeba":[],"taiga":[],"golos":[]}
    with (CACHE/"audit.ids").open(encoding="ascii") as f:
        for name,c in inv["sources"].items():
            dest = ("tatoeba" if name=="rus.bz2" else "taiga" if name.endswith(".conllu")
                    else "golos" if name=="golos_full/train" else None)
            tokens = 0
            for _ in range(c.get("accepted",0)):
                line = next(f).strip()
                assert line not in test
                seq = line.split()
                assert allowed.issuperset(seq)
                tokens += len(seq)
                if dest:
                    lengths[dest].append(len(seq))
            assert tokens==c.get("tokens",0)
        assert not f.readline()
    rows = [dict(tokens=t) for t in TARGETS]
    for name,share in (("tatoeba",610),("taiga",48),("golos",342)):
        pool = lengths[name]
        rng.shuffle(pool)
        count = taken = 0
        for row in rows:
            goal = row["tokens"]*share//1000
            aside = []
            while taken<goal:
                n = pool.pop()
                if goal-taken-n in (1,2) or n>goal-taken:
                    aside.append(n)
                else:
                    taken += n
                    count += 1
            pool.extend(aside)
            row[name] = taken
            row[name+"_sentences"] = count
    for row in rows:
        assert sum(row[k] for k in lengths)==row["tokens"]
    csvout(AUDIT/"fixed_mix.csv",rows)


if __name__=="__main__":
    main()
