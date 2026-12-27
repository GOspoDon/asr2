"""Вложенные корпуса и последовательный запуск с контрольными точками."""
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from threadpoolctl import threadpool_limits

from .audit import AUDIT, TARGETS
from .prepare import BASE, RU, CACHE, OUT, norm, sha, table, dump
from .report import read
from .run import worker

LOCAL = CACHE/"size"
RESULTS = OUT.parent/"02_corpus_size"
JOBS = [(0,0)] + [(n,k) for n in TARGETS for k in (1,2,3)]
SHARES = {"tatoeba":610,"taiga":48,"golos":342}


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    dump(tmp,data)
    tmp.replace(path)


def prepare():
    LOCAL.mkdir(exist_ok=True)
    rng = random.Random(42)
    checks = read(OUT/"validation.json")
    for filename,digest in checks["model_hash"].items():
        assert sha(Path(filename))==digest
    assert sha(RU/"words.txt")==read(RU/"manifest.json")["files"]["words.txt"]["sha256"]
    refs = read(CACHE/"refs.json")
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
    assert len(allowed)==249998
    test = {" ".join(ids.get(w,"OOV") for w in t.split()) for t in original}
    pools = {k:[] for k in SHARES}
    with (CACHE/"audit.ids").open(encoding="ascii") as f:
        for name,c in read(AUDIT/"inventory.json")["sources"].items():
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
                    pools[dest].append(line.encode("ascii")+b"\n")
            assert tokens==c.get("tokens",0)
        assert not f.readline()
    with (AUDIT/"fixed_mix.csv").open() as f:
        quotas = list(csv.DictReader(f))
    assert [int(r["tokens"]) for r in quotas]==list(TARGETS)
    chunks = {n:[] for n in TARGETS}
    for name,share in SHARES.items():
        pool = pools[name]
        rng.shuffle(pool)
        count = taken = 0
        for n,q in zip(TARGETS,quotas):
            goal = n*share//1000
            aside = []
            while taken<goal:
                line = pool.pop()
                length = line.count(b" ")+1
                if goal-taken-length in (1,2) or length>goal-taken:
                    aside.append(line)
                else:
                    taken += length
                    count += 1
                    chunks[n].append(line)
            pool.extend(aside)
            assert taken==int(q[name]) and count==int(q[name+"_sentences"])
    data = b""
    hashes = {}
    for n in (0,*TARGETS):
        data += b"".join(chunks.get(n,[]))
        assert data.count(b" ")+data.count(b"\n")==n
        path = LOCAL/f"{n}.ids"
        path.write_bytes(data)
        hashes[str(n)] = sha(path)
    atomic(LOCAL/"mix.json",hashes)


def signature(n,k):
    here = Path(__file__).parent
    files = [here/p for p in ("size_run.py","run.py","language.py")]
    files += [Path("ruasr2/decoder.py"),Path("ruasr2/openfst.py"),OUT/"config.json",
              OUT/"dataset_manifest.csv",CACHE/"refs.json",LOCAL/f"{n}.ids"]
    assert sha(files[-1])==read(LOCAL/"mix.json")[str(n)]
    return hashlib.sha256((str(k)+"".join(map(sha,files))).encode()).hexdigest()


def checkpoint(n,k):
    return LOCAL/f"job-{n}-{k}.json"


def valid(n,k):
    path = checkpoint(n,k)
    if not path.exists():
        return False
    data = read(path)
    return (data["signature"]==signature(n,k) and len(data["rows"])==150
            and all(r["model"]==str(k) for r in data["rows"]))


def execute(n,k):
    sig = signature(n,k)
    args = SimpleNamespace(beam=10.,lm_scale=1.,word_cost=0.,smoke=False)
    with threadpool_limits(1):
        data = worker(str(k),args,training_path=LOCAL/f"{n}.ids")
    data.update(signature=sig,tokens=n)
    atomic(checkpoint(n,k),data)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Нужны активные проверки assert")
    if len(sys.argv)>1:
        if sys.argv[1]=="prepare":
            prepare()
        else:
            execute(*map(int,sys.argv[1:]))
    else:
        def launch(*args):
            subprocess.run([sys.executable,"-X","utf8","-m",__spec__.name,*map(str,args)],check=True)
        launch("prepare")
        for n,k in JOBS:
            if valid(n,k):
                print("skip",n,k,flush=True)
                continue
            print(time.strftime("%H:%M:%S"),"start",n,k,flush=True)
            launch(n,k)
            assert valid(n,k)
            print(time.strftime("%H:%M:%S"),"done",n,k,flush=True)
