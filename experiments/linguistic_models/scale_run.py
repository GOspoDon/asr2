"""Влияние lm_scale при фиксированном HCLr и одних и тех же PDF."""
import csv
import hashlib
import itertools
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ruasr2 import Model
from ruasr2.decoder import Decoder
from ruasr2.evaluate import edits
from .language import build, attach, vocabulary
from .prepare import OUT, CACHE, SMALL, sha, norm
from .report import read
from .size_run import LOCAL, RESULTS as PREV, atomic, checkpoint as previous

DEST = OUT.parent/"03_lm_scale"
WORK = CACHE/"scale"
TRAIN = LOCAL/"10000000.ids"
GRID = (*range(13),14,16,18,20,25,30)  # десятые доли
WORKERS = 4


def table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def inputs():
    assert sha(TRAIN)==table(PREV/"training_sets.csv")[-1]["sha256"]
    checks = read(PREV/"validation.json")
    for path,expected in checks["model_hash"].items():
        assert sha(Path(path))==expected
    manifest = OUT/"dataset_manifest.csv"
    assert sha(manifest)==checks["pilot_manifest_sha256"]
    for row in table(manifest):
        assert sha(CACHE/(row["uid"]+".npy"))==row["scores_sha256"]
    files = [TRAIN,manifest,CACHE/"refs.json",Path(__file__),Path(__file__).with_name("language.py"),
             Path("ruasr2/decoder.py"),Path("ruasr2/openfst.py")]
    return digest("".join(map(sha,files)))


def prepare(order,signature):
    model = Model(SMALL)
    vocab = vocabulary(model)
    by_label = {str(i):i for i in vocab}
    assert len(vocab)==249998
    with TRAIN.open(encoding="ascii") as f:
        train = [[by_label[w] for w in line.split()] for line in f]
    assert sum(map(len,train))==10000000
    start,lm = build(vocab,train,order,alpha=10.)
    del train
    old = read(previous(10000000,order))
    assert sum(a.nbytes for a in lm)==old["lm_bytes"]
    path = WORK/f"g{order}.npz"
    tmp = WORK/f"g{order}.tmp.npz"
    np.savez(tmp,*lm,start=start)
    tmp.replace(path)
    atomic(WORK/f"g{order}.json",dict(signature=signature,sha256=sha(path)))


def init():
    global model, vocab, refs, current, raw, start_g, threads
    threads = threadpool_limits(1)
    model = Model(SMALL)
    vocab = vocabulary(model)
    refs = read(CACHE/"refs.json")
    current = raw = start_g = None


def decode(dec,scores):
    dec.reset()
    active = maximum = capped = 0
    for row in scores:
        dec.step(row)
        active += dec.n
        maximum = max(maximum,dec.n)
        capped += int(dec.n==3000)
    complete = bool(np.isfinite(dec.final_costs()).any())
    return dec.best(True)[0],active,maximum,capped,complete


def batch(key,items):
    global current, raw, start_g, decoder
    order,scale,beam = key
    if current!=key:
        if current is None or current[0]!=order:
            with np.load(WORK/f"g{order}.npz") as pack:
                raw = tuple(pack[f"arr_{i}"] for i in range(8))
                start_g = int(pack["start"])
        model.cfg.update({"beam":beam,"min-active":200,"max-active":3000,"acoustic-scale":1.})
        attach(model,start_g,raw,vocab,scale/10,0.)
        if scale==0:
            assert not any(np.any(a) for a in (model.lm[4][1:],model.lm[5],model.lm[-1]))
            assert np.array_equal(model.search_weights,model.weights)
            assert np.array_equal(model.search_final,model.final)
            assert all(model.lm[i] is raw[i] for i in (0,1,2,3,6))
        decoder = Decoder(model)
        decode(decoder,np.load(CACHE/"u001.npy"))
        current = key
    rows = []
    for item in items:
        uid = item["uid"]
        path = CACHE/(uid+".npy")
        assert sha(path)==item["scores_sha256"]
        scores = np.load(path)
        tic = time.perf_counter()
        hyp,active,maximum,capped,complete = decode(decoder,scores)
        elapsed = time.perf_counter()-tic
        ref = refs[uid].split()
        pred = norm(hyp).split()
        err,s,d,i = edits(ref,pred)
        chars = "".join(ref)
        ce = edits(chars,"".join(pred))[0]
        assert len(ref)==int(item["words"]) and len(pred)==len(ref)-d+i
        rows.append(dict(uid=uid,corpus=item["corpus"],seconds=float(item["seconds"]),
            words=len(ref),chars=len(chars),S=s,D=d,I=i,CE=ce,exact=int(err==0),
            empty=int(not pred),hyp_words=len(pred),decode_s=elapsed,active=active,
            frames=len(scores),max_active=maximum,capped=capped,complete=int(complete),
            fingerprint=digest(" ".join(pred))))
    return rows


def path_for(k,s,b):
    return WORK/f"beam{b}-g{k}-s{s}.json"


def verify(order,rows):
    old = read(previous(10000000,order))
    assert old["fingerprints"]==[r["fingerprint"] for r in rows]
    published = [r for r in table(PREV/"utterance_metrics.csv")
                 if r["tokens"]=="10000000" and int(r["model"])==order]
    for a,b in zip(rows,published,strict=True):
        assert a["uid"]==b["uid"]
        assert all(a[t]==int(b[t]) for t in ("S","D","I","CE","active","frames","exact","complete"))
    assert errors(rows)=={2:353,3:350}[order]


def errors(rows):
    return sum(r[t] for r in rows for t in "SDI")


def controls(main,order):
    selected = {10}
    for metric in (errors,lambda rows:sum(r["CE"] for r in rows)):
        values = {s:metric(main[order,s]) for s in GRID}
        selected.update(s for s in GRID if values[s]==min(values.values()))
    return sorted(selected)


def run():
    WORK.mkdir(exist_ok=True)
    signature = inputs()
    for k in (2,3):
        data = WORK/f"g{k}.json"
        path = WORK/f"g{k}.npz"
        if not (data.exists() and path.exists() and read(data)["signature"]==signature
                and read(data)["sha256"]==sha(path)):
            print("build",k,flush=True)
            subprocess.run([sys.executable,"-X","utf8","-m",__spec__.name,str(k),signature],check=True)
    manifest = table(OUT/"dataset_manifest.csv")
    assert len(manifest)==150
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=init) as pool:
        def measure(k,s,b):
            key = (k,s,b)
            dest = path_for(*key)
            if dest.exists() and read(dest)["signature"]==signature:
                rows = read(dest)["rows"]
                status = "skip"
            else:
                print(time.strftime("%H:%M:%S"),"start",key,flush=True)
                chunks = [manifest[j:j+5] for j in range(0,len(manifest),5)]
                rows = list(itertools.chain.from_iterable(pool.map(batch,itertools.repeat(key),chunks)))
                status = "done"
            assert [r["uid"] for r in rows]==[r["uid"] for r in manifest]
            if s==10 and b==10:
                verify(k,rows)
            if status=="done":
                atomic(dest,dict(signature=signature,rows=rows))
            print(time.strftime("%H:%M:%S"),status,key,errors(rows),sum(r["complete"] for r in rows),flush=True)
            return rows

        main = {(k,10):measure(k,10,10) for k in (2,3)}
        for s in GRID:
            if s!=10:
                for k in (2,3):
                    main[k,s] = measure(k,s,10)
        for k in (2,3):
            for s in controls(main,k):
                measure(k,s,20)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Нужны активные проверки")
    if len(sys.argv)==3:
        prepare(int(sys.argv[1]),sys.argv[2])
    else:
        run()
