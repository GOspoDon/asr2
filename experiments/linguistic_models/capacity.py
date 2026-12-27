"""Подсчёт различных ключей и оценка памяти, без вероятностей и обучения."""
from collections import Counter
import csv
import json
from .audit import AUDIT, TARGETS
from .prepare import CACHE, OUT, RU, csvout, sha


class Counts:
    def __init__(self):
        self.words, self.pairs, self.triples = set(), set(), set()
        self.n = self.lines = 0

    def add(self, seq):
        self.n += len(seq)
        self.lines += 1
        self.words.update(seq)
        pair = 0
        for w in seq:
            if pair:
                self.triples.add((pair << 18) | w)
            pair = ((pair & 262143) << 18) | w
            self.pairs.add(pair)

    def report(self, vocab):
        histories = 2 + len(self.words) + len(self.pairs)
        outputs = vocab + len(self.pairs) + len(self.triples)
        return dict(tokens=self.n, sentences=self.lines, histories=histories,
                    labels=outputs, table_bytes=36*histories+16+8*outputs)


def proxy(r):
    # Приближённые относительные затраты счётчиков, выходов и входных списков.
    return 640*r["histories"] + 70*r["labels"] + 16*r["tokens"]


def main():
    inv = json.loads((AUDIT/"inventory.json").read_text())
    vocab = inv["vocab"]
    ids = {w:int(i) for w,i in (r.split() for r in (RU/"words.txt").read_text(encoding="utf8").splitlines())}
    assert max(ids.values()) < 2**18
    check = json.loads((OUT/"validation.json").read_text())
    assert sha(CACHE/"train.txt")==check["filtered_sha256"]
    counts = Counts()
    with (CACHE/"train.txt").open(encoding="utf8") as f:
        for line in f:
            counts.add([ids[w] for w in line.split()])
    pilot = counts.report(vocab)
    with (OUT/"summary.csv").open(encoding="utf8") as f:
        measured = {r["model"]:r for r in csv.DictReader(f)}
    assert pilot["table_bytes"]==int(measured["3"]["lm_bytes"])
    base = float(measured["1"]["peak_mib"])
    delta = float(measured["3"]["peak_mib"])-base
    counts = Counts()
    stats = []
    carry = []
    totals = Counter()
    sources = iter(inv["sources"].items())
    with (CACHE/"audit.ids").open() as f:
        def records():
            for source,meta in sources:
                for _ in range(meta.get("accepted",0)):
                    yield source,list(map(int,next(f).split()))
        data = records()
        for target in TARGETS:
            for source,seq in carry:
                counts.add(seq)
                totals[source] += len(seq)
            carry = []
            for source,seq in data:
                gap = target-counts.n-len(seq)
                if gap<0 or gap in (1,2):
                    carry.append((source,seq))
                    continue
                counts.add(seq)
                totals[source] += len(seq)
                if gap==0:
                    break
            if counts.n!=target:
                raise ValueError(f"Недостаточно данных для {target}")
            row = counts.report(vocab)
            estimate = base + delta*proxy(row)/proxy(pilot)
            row.update(tatoeba=totals["rus.bz2"],taiga=sum(v for k,v in totals.items()
                       if k.endswith(".conllu")),golos=totals["golos_full/train"],
                       estimated_peak_mib=round(estimate),
                       linear_peak_mib=round(base+delta*target/pilot["tokens"]))
            assert row["tatoeba"]+row["taiga"]+row["golos"]==target
            stats.append(row)
            print(row,flush=True)
    csvout(AUDIT/"capacity.csv",stats)


if __name__=="__main__":
    main()
