"""Исследование ширины луча с локальными контрольными точками по записям."""
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from ruasr2.decoder import Decoder
from ruasr2.evaluate import edits
from . import scale_run as prior
from .language import attach
from .prepare import OUT, CACHE, norm, sha
from .report import read
from .size_run import atomic

DEST = OUT.parent/"04_beam_width"
LOCAL = CACHE/"beam"
BEAMS = (2,4,6,8,10,12,14,16,18,20,25,30)
LANGUAGES = ((2,6),(2,10),(3,8),(3,10))
MAIN = [(k,s,b,3000) for b in BEAMS for k,s in LANGUAGES]
EXTRA = [(3,8,b,limit) for b in (10,15,20,25,30) for limit in (3000,6000,12000)]
JOBS = list(dict.fromkeys([j for j in MAIN if j[2] in (10,20)] + MAIN + EXTRA))
assert len(JOBS)==59


def location(key):
    return LOCAL/("job-"+"-".join(map(str,key))+".json")


def signature():
    base = prior.inputs()
    assert base==read(prior.DEST/"validation.json")["signature"]
    for k in (2,3):
        meta = read(prior.WORK/f"g{k}.json")
        assert meta["signature"]==base and sha(prior.WORK/f"g{k}.npz")==meta["sha256"]
    return prior.digest(base+sha(Path(__file__)))


def init():
    global current, raw, start
    prior.init()
    current = raw = start = None


def decode(dec,scores):
    dec.reset()
    active = maximum = capped = 0
    for frame in scores:
        dec.step(frame)
        active += dec.n
        maximum = max(maximum,dec.n)
        capped += int(dec.n==dec.limit)
    complete = bool(np.isfinite(dec.final_costs()).any())
    return dec.best(True)[0],active,maximum,capped,complete


def batch(key,items):
    global current, raw, start, decoder
    k,s,b,limit = key
    m = prior.model
    if key!=current:
        if current is None or k!=current[0]:
            with np.load(prior.WORK/f"g{k}.npz") as pack:
                raw = tuple(pack[f"arr_{i}"] for i in range(8))
                start = int(pack["start"])
        m.cfg.update({"beam":b,"min-active":200,"max-active":limit,"acoustic-scale":1.})
        attach(m,start,raw,prior.vocab,s/10,0.)
        decoder = Decoder(m)
        assert decoder.params==(b,limit,200)
        decode(decoder,np.load(CACHE/"u001.npy"))
        current = key
    result = []
    for item in items:
        uid = item["uid"]
        path = CACHE/(uid+".npy")
        assert sha(path)==item["scores_sha256"]
        scores = np.load(path)
        tic = time.perf_counter()
        hyp,active,maximum,capped,complete = decode(decoder,scores)
        elapsed = time.perf_counter()-tic
        ref = prior.refs[uid].split()
        pred = norm(hyp).split()
        err,sub,dele,ins = edits(ref,pred)
        chars = "".join(ref)
        ce = edits(chars,"".join(pred))[0]
        assert len(ref)==int(item["words"]) and len(pred)==len(ref)-dele+ins
        result.append(dict(uid=uid,corpus=item["corpus"],seconds=float(item["seconds"]),
            words=len(ref),chars=len(chars),S=sub,D=dele,I=ins,CE=ce,exact=int(err==0),
            empty=int(not pred),hyp_words=len(pred),decode_s=elapsed,active=active,
            frames=len(scores),max_active=maximum,capped=capped,complete=int(complete),
            fingerprint=prior.digest(" ".join(pred))))
    return result


def compare(key,rows):
    k,s,b,limit = key
    if b not in (10,20) or limit!=3000:
        return
    old = read(prior.path_for(k,s,b))["rows"]
    for x,y in zip(rows,old,strict=True):
        assert all(x[t]==y[t] for t in x if t!="decode_s"), (key,x["uid"])


def run():
    LOCAL.mkdir(exist_ok=True)
    sig = signature()
    manifest = prior.table(OUT/"dataset_manifest.csv")
    assert len(manifest)==150
    with ProcessPoolExecutor(max_workers=prior.WORKERS,initializer=init) as pool:
        for key in JOBS:
            dest = location(key)
            state = read(dest) if dest.exists() else {}
            valid = state.get("signature")==sig
            saved = {r["uid"]:r for r in state["rows"]} if valid else {}
            pending = [m for m in manifest if m["uid"] not in saved]
            if pending:
                print(time.strftime("%H:%M:%S"),"start",key,len(pending),flush=True)
                tasks = [pool.submit(batch,key,pending[i:i+5]) for i in range(0,len(pending),5)]
                for task in as_completed(tasks):
                    for row in task.result():
                        saved[row["uid"]] = row
                    rows = [saved[m["uid"]] for m in manifest if m["uid"] in saved]
                    atomic(dest,dict(signature=sig,key=key,rows=rows))
            rows = [saved[m["uid"]] for m in manifest]
            compare(key,rows)
            print(time.strftime("%H:%M:%S"),"done" if pending else "skip",key,
                  prior.errors(rows),sum(r["complete"] for r in rows),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Нужны активные проверки")
    run()
