"""Подготовка обезличенной выборки и локального кэша."""
import csv
import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
from ruasr2 import Model
from ruasr2.evaluate import table
from ruasr2.g2p import normalize_text
from .language import validate, vocabulary

BASE = Path(os.getenv("ASR_DATA_ROOT", "../asr"))
SMALL = Path("models/vosk-model-small-ru-0.22")
RU = Path("models/russian")
OUT = Path("docs/results/linguistic_models/01_ngram_order")
CACHE = Path("experiments/linguistic_models/cache")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def csvout(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def norm(text):
    return ' '.join(normalize_text(text))


def prepare():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    checks = validate()
    m = Model(RU)
    small = Model(SMALL)
    np.testing.assert_array_equal(m.pdf,small.pdf)
    np.testing.assert_array_equal(m.phone,small.phone)
    assert m.words == small.words
    v = vocabulary(small)
    assert v == list(small.lm[3][:small.lm[1][1]])
    ids = {m.words[i]:i for i in v}
    rng = random.Random(42)
    rows, refs, hashes = [], {}, {}
    for folder, name, size in [('dev','golos_dev',50),('test','golos_test',60),
                               ('E12/dev','voxforge',20),('E12/test','voxforge',20)]:
        root = BASE/'data'/folder
        text,paths = table(root/'text'),table(root/'wav.scp')
        hashes[folder] = sha(root/'text')
        for key in rng.sample(sorted(text),size):
            path = root/paths[key]
            uid = f'u{len(rows)+1:03}'
            ref = norm(text[key])
            refs[uid] = ref
            x,sr = sf.read(path)
            if x.ndim == 2:
                x = x.mean(axis=1)
            pcm = np.clip(np.rint(resample_poly(x,16000,sr)*32768),-32768,32767).astype('i2')
            dest = CACHE/(uid+'.npy')
            digest = sha(path)
            stamp = digest + sha(RU/'manifest.json')
            tag = dest.with_suffix('.key')
            if not dest.exists() or not tag.exists() or tag.read_text()!=stamp:
                np.save(dest, m.acoustic_scores(pcm))
                tag.write_text(stamp)
            rows.append(dict(uid=uid,corpus=name,split=folder,seconds=len(pcm)/16000,
                             words=len(ref.split()),audio_sha256=digest,scores_sha256=sha(dest)))
    assert len(set(r['audio_sha256'] for r in rows)) == len(rows)
    csvout(OUT/'dataset_manifest.csv',rows)
    dump(CACHE/'refs.json',refs)
    src = BASE/'experiments/E11/train.txt'
    test = set(refs.values())
    lines = [norm(t) for t in src.read_text(encoding='utf8').splitlines()]
    words = [w for t in lines for w in t.split()]
    train = [t for t in lines if t and t not in test and all(w in ids for w in t.split())]
    assert not test.intersection(train)
    target = CACHE/'train.txt'
    target.write_bytes(('\n'.join(train)+'\n').encode())
    tokens = [t.split() for t in train]
    grams = [len({tuple(t[i:i+k]) for t in tokens for i in range(len(t)-k+1)})
             for k in range(1,4)]
    checks.update(training_sha256=sha(src),filtered_sha256=sha(target),ref_files=hashes,
                  raw_sentences=len(lines),raw_tokens=len(words),raw_types=len(set(words)),
                  oov_tokens=sum(w not in ids for w in words),matched=sum(t in test for t in lines),
                  overlap_after=0,train_sentences=len(train),train_tokens=sum(map(len,tokens)),
                  unique_ngrams=grams,vocab=len(v),test_unique=len(test),same_transitions=True,
                  same_word_ids=True,source_files={k:d for k,d in json.loads(
                      src.with_name('sources.json').read_text(encoding='utf8')).items()
                      if isinstance(d,dict) and 'url' in d},
                  model_hash={p.as_posix():sha(p) for p in [RU/'manifest.json',
                      SMALL/'graph/HCLr.fst',SMALL/'graph/Gr.fst',SMALL/'graph/disambig_tid.int']})
    dump(OUT/'validation.json',checks)
    print(len(train), grams)


if __name__ == '__main__':
    with threadpool_limits(1):
        prepare()
