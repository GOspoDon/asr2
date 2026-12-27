"""Агрегаты исследования 04 и независимая сверка с опубликованными строками 03."""
import os
import platform
from importlib.metadata import version

from . import scale_run as prior
from .beam_run import (MAIN, EXTRA, JOBS, BEAMS, LANGUAGES, DEST, location,
                       compare, signature)
from .prepare import OUT, csvout, dump, sha
from .report import read
from .scale_report import GROUPS, COUNTS


def calculate(r):
    r.update(errors=r["S"]+r["D"]+r["I"],unfinished=r["n"]-r["complete"],
             CER=r["CE"]/r["chars"],accuracy=r["exact"]/r["n"],
             RTF=r["decode_s"]/r["seconds"],active_mean=r["active"]/r["frames"],
             cap_fraction=r["capped"]/r["frames"])
    r["WER"] = r["errors"]/r["words"]
    assert 0<=r["active_mean"]<=r["max_active"]<=r["limit"]
    assert 0<=r["capped"]<=r["frames"]
    assert (r["max_active"]==r["limit"])==bool(r["capped"])
    assert r["hyp_words"]==r["words"]+r["I"]-r["D"]
    return r


def aggregate(params,part,corpus):
    r = dict(**params,corpus=corpus,n=len(part))
    for k in (*COUNTS,"seconds","decode_s"):
        r[k] = sum(a[k] for a in part)
    r["max_active"] = max(a["max_active"] for a in part)
    return calculate(r)


def pareto(r,series):
    return not any(x["WER"]<=r["WER"] and x["RTF"]<=r["RTF"] and
                   (x["WER"]<r["WER"] or x["RTF"]<r["RTF"]) for x in series)


def output(folder,keys,jobs):
    folder.mkdir(exist_ok=True,parents=True)
    total,parts,detail = [],[],[]
    for key in keys:
        k,s,b,limit = key
        params = dict(order=k,lm_scale=s/10,beam=b,limit=limit)
        records = jobs[key]
        for r in records:
            detail.append(calculate(dict(**params,n=1,**{a:v for a,v in r.items() if a!="fingerprint"})))
        for corpus in GROUPS:
            part = [r for r in records if corpus=="all" or r["corpus"]==corpus]
            r = aggregate(params,part,corpus)
            base = jobs[k,s,b,3000]
            r["changed_vs_3000"] = sum(x["fingerprint"]!=y["fingerprint"]
                 for x,y in zip(records,base,strict=True) if corpus=="all" or x["corpus"]==corpus)
            r["changed_vs_beam20"] = sum(x["fingerprint"]!=y["fingerprint"]
                 for x,y in zip(records,jobs[k,s,20,limit],strict=True)
                 if corpus=="all" or x["corpus"]==corpus)
            (total if corpus=="all" else parts).append(r)
    for r in total:
        r["pareto"] = int(pareto(r,total))
    for name,rows in [("summary",total),("by_corpus",parts),("utterance_metrics",detail)]:
        csvout(folder/(name+".csv"),rows)
    return total


def main():
    sig = signature()
    manifest = prior.table(OUT/"dataset_manifest.csv")
    published = {}
    for beam,folder in [(10,prior.DEST),(20,prior.DEST/"beam20")]:
        for row in prior.table(folder/"utterance_metrics.csv"):
            if int(row["beam"])==beam:
                published[int(row["order"]),round(10*float(row["lm_scale"])),beam,row["uid"]] = row
    jobs,comparisons = {},[]
    for key in JOBS:
        data = read(location(key))
        assert data["signature"]==sig and tuple(data["key"])==key
        records = jobs[key] = data["rows"]
        k,s,b,limit = key
        compare(key,records)
        check = b in (10,20) and limit==3000
        for r,m in zip(records,manifest,strict=True):
            assert all(str(r[t])==m[t] for t in ("uid","words","corpus"))
            assert r["seconds"]==float(m["seconds"]) and r["decode_s"]>0
            if check:
                prev = published[k,s,b,r["uid"]]
                assert all(int(prev[t])==r[t] for t in (*COUNTS,"max_active"))
        if check:
            comparisons.append(dict(order=k,lm_scale=s/10,beam=b,
                                    identical_hypotheses=len(records),identical_counts=len(records)))
    assert len(comparisons)==8 and len(jobs)==59
    main_rows = output(DEST,MAIN,jobs)
    extra_rows = output(DEST/"max_active",EXTRA,jobs)
    best = min(r["WER"] for r in main_rows)
    choice = min((r for r in main_rows if r["WER"]<=best+.01),key=lambda r:r["RTF"])
    findings = []
    for k,s in LANGUAGES:
        curve = [r for r in main_rows if (r["order"],r["lm_scale"])==(k,s/10)]
        low = min(r["WER"] for r in curve)
        findings.append(dict(order=k,lm_scale=s/10,min_WER=low,
            best_beams=[r["beam"] for r in curve if r["WER"]==low],
            first_within_05pp=min(r["beam"] for r in curve if r["WER"]<=low+.005)))
    dump(DEST/"validation.json",dict(signature=sig,comparisons_03=comparisons,
         pilot_manifest_sha256=sha(OUT/"dataset_manifest.csv"),training_sha256=sha(prior.TRAIN),
         lm_sha256={k:sha(prior.WORK/f"g{k}.npz") for k in (2,3)},
         main_rows=sum(r["n"] for r in main_rows),extra_rows=sum(r["n"] for r in extra_rows),
         shared_configurations=len(set(MAIN)&set(EXTRA)),unique_runs=len(jobs),
         checked_score_hashes=sum(map(len,jobs.values())),
         unfinished=sum(1-r["complete"] for a in jobs.values() for r in a),
         curves=findings,fastest_within_1pp=choice))
    dump(DEST/"config.json",dict(beam=BEAMS,languages=[dict(order=k,lm_scale=s/10) for k,s in LANGUAGES],
         max_active=3000,min_active=200,extra=dict(order=3,lm_scale=.8,beam=[10,15,20,25,30],
         max_active=[3000,6000,12000]),alpha=10,word_cost=0,acoustic_scale=1,endpoint=False,
         tokens=10000000,vocab=249998,graph="vosk-model-small-ru-0.22",acoustic="russian",
         workers=prior.WORKERS,threads_blas=1,batch_size=5))
    dump(DEST/"environment.json",dict(base="64000da9fb83cdb9bdde1de5d218a2c5bb987525",
         os=platform.system(),release=platform.release(),cpu=platform.processor(),
         logical_cpu=os.cpu_count(),python=platform.python_version(),
         versions={p:version(p) for p in ["numpy","scipy","numba","soundfile","threadpoolctl"]}))


if __name__=="__main__":
    main()
