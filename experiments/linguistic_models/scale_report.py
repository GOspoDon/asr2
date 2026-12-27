"""Агрегирование результатов и сравнение с единичным весом."""
import os
import platform
from importlib.metadata import version
from .scale_run import (WORKERS, DEST, GRID, OUT, PREV, TRAIN, inputs, path_for, verify,
                        controls, table, read, sha)
from .prepare import csvout, dump
from .test_scale import check

GROUPS = ("all","golos_dev","golos_test","voxforge")
COUNTS = ("words","chars","S","D","I","CE","exact","empty","hyp_words",
          "frames","active","capped","complete")


def measures(r):
    r.update(errors=r["S"]+r["D"]+r["I"],CER=r["CE"]/r["chars"],
             length_ratio=r["hyp_words"]/r["words"],RTF=r["decode_s"]/r["seconds"],
             active_mean=r["active"]/r["frames"],cap_fraction=r["capped"]/r["frames"])
    r["WER"] = r["errors"]/r["words"]
    assert r["hyp_words"]==r["words"]+r["I"]-r["D"]
    assert 0<=r["active_mean"]<=r["max_active"]<=3000
    return r


def aggregate(rows,corpus):
    part = [r for r in rows if corpus=="all" or r["corpus"]==corpus]
    r = dict(corpus=corpus,n=len(part))
    for key in (*COUNTS,"seconds","decode_s"):
        r[key] = sum(a[key] for a in part)
    r.update(max_active=max(a["max_active"] for a in part),
             mean_hyp_words=r["hyp_words"]/len(part),accuracy=r["exact"]/len(part))
    return measures(r)


def stability(rows):
    low = min(r["WER"] for r in rows)
    # Непрерывные блоки по соседним точкам заданной сетки.
    blocks = []
    current = []
    for r in rows:
        if r["WER"]<=low+.01:
            current.append(r)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return [[r["lm_scale"] for r in block] for block in blocks
            if any(r["WER"]==low for r in block)]


def report():
    signature = inputs()
    manifest = table(OUT/"dataset_manifest.csv")
    DEST.mkdir(exist_ok=True)
    main = {}
    checks = dict(signature=signature,training_sha256=sha(TRAIN),
                  manifest_sha256=sha(OUT/"dataset_manifest.csv"),
                  synthetic_max_error=check(),matching_unit_hypotheses={},stable={})
    assert checks["synthetic_max_error"]<2e-6
    for beam in (10,20):
        output = DEST if beam==10 else DEST/"beam20"
        output.mkdir(exist_ok=True)
        summary,parts,detail = [],[],[]
        for k in (2,3):
            series = {}
            for s in GRID if beam==10 else controls(main,k):
                data = read(path_for(k,s,beam))
                assert data["signature"]==signature
                rows = data["rows"]
                for r,m in zip(rows,manifest,strict=True):
                    assert r["uid"]==m["uid"] and r["corpus"]==m["corpus"]
                    assert r["words"]==int(m["words"]) and r["seconds"]==float(m["seconds"])
                    assert 0<=r["capped"]<=r["frames"] and (r["max_active"]==3000)==bool(r["capped"])
                if beam==10:
                    main[k,s] = rows
                    if s==10:
                        verify(k,rows)
                        checks["matching_unit_hypotheses"][k] = len(rows)
                series[s] = rows
            for s,rows in series.items():
                basic = dict(order=k,lm_scale=s/10,beam=beam)
                for r in rows:
                    detail.append(measures(dict(**basic,**{a:b for a,b in r.items() if a!="fingerprint"})))
                for corpus in GROUPS:
                    r = dict(**basic,**aggregate(rows,corpus))
                    base = aggregate(series[10],corpus)["WER"]
                    r.update(delta_wer_pp=100*(r["WER"]-base),
                             relative_wer_pct=100*(r["WER"]/base-1) if base else "")
                    if beam==20:
                        r["beam_delta_pp"] = 100*(r["WER"]-aggregate(main[k,s],corpus)["WER"])
                        r["changed_hypotheses"] = sum(
                            a["fingerprint"]!=b["fingerprint"]
                            for a,b in zip(rows,main[k,s],strict=True)
                            if corpus=="all" or a["corpus"]==corpus)
                    (summary if corpus=="all" else parts).append(r)
            if beam==10:
                checks["stable"][k] = stability([r for r in summary if r["order"]==k])
        for file,items in (("summary",summary),("by_corpus",parts),("utterance_metrics",detail)):
            csvout(output/(file+".csv"),items)
        checks[f"beam{beam}"] = dict(configurations=len(summary),records=len(detail),
            completed=sum(r["complete"] for r in detail),checked_scores=len(detail))
    for s in (0,10):
        checks[f"equal_hypotheses_scale_{s/10}"] = sum(
            a["fingerprint"]==b["fingerprint"] for a,b in zip(main[2,s],main[3,s],strict=True))
    checks["zero_different_uids"] = [a["uid"] for a,b in zip(main[2,0],main[3,0],strict=True)
                                    if a["fingerprint"]!=b["fingerprint"]]
    checks["zero_weights_and_topology_verified"] = True
    dump(DEST/"validation.json",checks)
    settings = read(PREV/"config.json")
    settings.update(targets=[10000000],orders=[2,3],lm_scale=[s/10 for s in GRID],
                    execution="parallel_records",workers=WORKERS,control_beam=20,
                    control_scales={k:[s/10 for s in controls(main,k)] for k in (2,3)})
    settings.pop("control_runs")
    dump(DEST/"config.json",settings)
    dump(DEST/"environment.json",dict(base="ca29317d2843193216c92840f2ba34a6bd2de228",
         os=platform.system(),release=platform.release(),cpu=platform.processor(),
         logical_cpu=os.cpu_count(),python=platform.python_version(),
         versions={p:version(p) for p in ["numpy","scipy","numba","soundfile","threadpoolctl"]}))


if __name__=="__main__":
    report()
