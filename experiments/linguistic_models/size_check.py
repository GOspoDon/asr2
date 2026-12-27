"""Пересчёт PPL и покрытия по счётчикам для сверки с match после эксперимента."""
import math
from collections import Counter
from .prepare import CACHE, RU, dump
from .report import read
from .size_run import LOCAL, RESULTS, TARGETS, checkpoint


def main():
    ids = {w:int(i) for w,i in (r.split() for r in (RU/"words.txt").read_text(encoding="utf8").splitlines())
           if w not in {"<eps>","!SIL","[unk]","#0","</s>"}}
    refs = {uid:[ids[w] for w in t.split()] for uid,t in read(CACHE/"refs.json").items()
            if all(w in ids for w in t.split())}
    assert len(refs)==101
    # Для верификации нужны только ключи из оценочных фраз. В счётчики
    # добавляются исключительно события из локального обучающего файла.
    def grams(words):
        seq = [0,*words,-1]
        for j in range(1,len(seq)):
            for k in range(min(3,j+1)):
                yield tuple(seq[j-k:j]),seq[j]

    relevant = {g for words in refs.values() for g in grams(words)}
    histories = {h for h,w in relevant}
    totals,counts = Counter(),Counter()
    max_diff = 0.
    done = 0
    with (LOCAL/f"{TARGETS[-1]}.ids").open(encoding="ascii") as f:
        for n in TARGETS:
            while done<n:
                words = list(map(int,next(f).split()))
                done += len(words)
                for g in grams(words):
                    if g[0] in histories:
                        totals[g[0]] += 1
                        if g in relevant:
                            counts[g] += 1
            assert done==n
            for k in (1,2,3):
                for row in read(checkpoint(n,k))["rows"]:
                    if row["uid"] not in refs:
                        assert row["events"]==row["eligible"]==0
                        continue
                    words = refs[row["uid"]]
                    seq = [0,*words,-1]
                    nll = hits = 0
                    for j in range(1,len(seq)):
                        p = 1/(len(ids)+1)
                        for depth in range(min(k,j+1)):
                            h = tuple(seq[j-depth:j])
                            c = counts[h,seq[j]]
                            p = (c+10*p)/(totals[h]+10)
                        if k<=j<len(seq)-1 and c:
                            hits += 1
                        nll -= math.log(p)
                    assert row["hits"]==hits and row["eligible"]==max(0,len(words)-k+1)
                    max_diff = max(max_diff,abs(row["nll"]-nll))
        assert not f.readline()
    assert max_diff<.0001
    checks = read(RESULTS/"validation.json")
    checks.update(independent_nll_max_abs_error=max_diff,coverage_count_check=True,
                  independently_checked_sentences=len(refs)*18)
    dump(RESULTS/"validation.json",checks)
    print(max_diff)


if __name__=="__main__":
    main()
