"""Сверка контрольных точек и обезличенные метрики исследования объёма."""
import csv
import math
import os
import platform
from importlib.metadata import version
from .prepare import CACHE, OUT, csvout, dump, sha
from .report import read, aggregate
from .size_run import LOCAL, RESULTS, JOBS, TARGETS, SHARES, AUDIT, checkpoint, valid


def rows(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize():
    RESULTS.mkdir(exist_ok=True)
    manifest = rows(OUT/"dataset_manifest.csv")
    previous = {r["uid"]:r for r in rows(OUT/"utterance_metrics.csv") if r["model"]=="0"}
    assert len(previous)==len(manifest)==150
    for m in manifest:
        assert sha(CACHE/(m["uid"]+".npy"))==m["scores_sha256"]
    mix = rows(AUDIT/"fixed_mix.csv")
    hashes = read(LOCAL/"mix.json")
    prefix = b""
    for r in mix:
        path = LOCAL/(r["tokens"]+".ids")
        data = path.read_bytes()
        assert data.startswith(prefix)
        assert data.count(b"\n")==sum(int(r[k+"_sentences"]) for k in SHARES)
        assert data.count(b"\n")+data.count(b" ")==int(r["tokens"])
        r["sha256"] = sha(path)
        assert hashes[r["tokens"]]==r["sha256"]
        prefix = data
    csvout(RESULTS/"training_sets.csv",mix)
    summary,parts,detail = [],[],[]
    for n,k in JOBS:
        assert valid(n,k), (n,k)
        meta = read(checkpoint(n,k))
        assert meta["tokens"]==n and meta["beam"]==10 and meta["word_cost"]==0 and meta["lm_scale"]==1
        records = meta["rows"]
        for m,r in zip(manifest,records,strict=True):
            assert all(str(r[key])==m[key] for key in ("uid","words","corpus","seconds"))
            base = previous[r["uid"]]
            for key in ("frames","oov","chars","events"):
                assert r[key]==int(base[key])
            if not k:
                for key in ("S","D","I","CE","active","hits","eligible","complete","exact"):
                    assert r[key]==int(base[key])
                assert math.isclose(r["nll"],float(base["nll"]),abs_tol=1e-6)
            assert 0<=r["hits"]<=r["eligible"] and math.isfinite(r["nll"])
            assert r["active"]<=3000*r["frames"]
            detail.append(dict(tokens=n,**r,
                 WER=sum(r[key] for key in "SDI")/r["words"],CER=r["CE"]/r["chars"],
                 RTF=r["decode_s"]/float(r["seconds"]),active_mean=r["active"]/r["frames"],
                 PPL=math.exp(r["nll"]/r["events"]) if r["events"] else "",
                 coverage=r["hits"]/r["eligible"] if r["eligible"] else ""))
        for corpus in ("all","golos_dev","golos_test","voxforge"):
            subset = [r for r in records if corpus=="all" or r["corpus"]==corpus]
            a = dict(tokens=n,**aggregate(subset,meta,corpus))
            for key in ("frames","active","hits","eligible"):
                a[key] = sum(r[key] for r in subset)
            (summary if corpus=="all" else parts).append(a)
    for k in (1,2,3):
        curve = [a for a in summary if a["model"]==str(k)]
        assert [a["tokens"] for a in curve]==list(TARGETS)
        assert len({a["eligible"] for a in curve})==1
        assert [a["hits"] for a in curve]==sorted(a["hits"] for a in curve)
    assert all(a["events"]==710 and a["words"]==1124 and a["ppl_sentences"]==101 for a in summary)
    for filename,table in (("summary",summary),("by_corpus",parts),("utterance_metrics",detail)):
        csvout(RESULTS/(filename+".csv"),table)
    dump(RESULTS/"config.json",dict(**read(OUT/"config.json"),targets=TARGETS,
          shares_per_thousand=SHARES,control_runs=1,execution="sequential"))
    dump(RESULTS/"environment.json",dict(base="c7171023892a3824f8ac3f3473c1b863ec87c275",
          os=platform.system(),release=platform.release(),cpu=platform.processor(),
          logical_cpu=os.cpu_count(),python=platform.python_version(),
          versions={p:version(p) for p in ["numpy","scipy","numba","soundfile","threadpoolctl"]}))
    dump(RESULTS/"validation.json",dict(configurations=len(summary),records=len(detail),
          corpus_rows=len(parts),completed_paths=sum(r["complete"] for r in detail),
          checked_score_hashes=len(detail),pilot_control_equal=True,
          nested_bytes=True,quotas_equal=True,reference_matches_in_training=0,
          pilot_manifest_sha256=sha(OUT/"dataset_manifest.csv"),
          audit_inventory_sha256=sha(AUDIT/"inventory.json"),
          model_hash=read(OUT/"validation.json")["model_hash"]))


if __name__=="__main__":
    summarize()
