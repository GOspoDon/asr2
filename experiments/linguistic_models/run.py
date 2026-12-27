"""Один процесс на конфигурацию. В цикле таймера нет работы с файлами."""
import argparse
import csv
import ctypes
import gc
import hashlib
import json
import subprocess
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from ruasr2 import Model
from ruasr2.decoder import Decoder
from ruasr2.evaluate import edits
from ruasr2.openfst import match, lookup
from .language import build, attach, vocabulary
from .prepare import RU, SMALL, OUT, CACHE, norm, sha, dump

NAMES = ['russian','stock','0','1','2','3']


def peak():
    if sys.platform == 'win32':
        data = (ctypes.c_size_t*12)()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1),ctypes.byref(data),ctypes.sizeof(data)):
            raise ctypes.WinError()
        return data[8//ctypes.sizeof(ctypes.c_size_t)]/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)


def decode(d, scores):
    d.reset()
    active = 0
    for row in scores:
        d.step(row)
        active += d.n
    complete = bool(np.isfinite(d.final_costs()).any())
    return d.best(True)[0], active, complete


def worker(name, args, *, training_path=None):
    rows = list(csv.DictReader((OUT/'dataset_manifest.csv').open(encoding='utf8')))
    if args.smoke:
        rows = [rows[i] for i in [0,50,110]]
    refs = json.loads((CACHE/'refs.json').read_text(encoding='utf8'))
    m = Model(RU if name=='russian' else SMALL)
    m.cfg.update({'beam':args.beam,'max-active':3000,'min-active':200,'acoustic-scale':1.})
    duration = ''
    lm = getattr(m,'lm',None)
    start = m.start//len(m.final)
    ids = {w:i for i,w in m.words.items() if w not in {'<eps>','!SIL','[unk]','#0','</s>'}}
    seen = set()
    if name.isdigit():
        vocab = vocabulary(m)
        assert set(vocab)==set(ids.values())
        if training_path is None:
            train = [[ids[w] for w in line.split()] for line in
                     (CACHE/'train.txt').read_text(encoding='utf8').splitlines()]
        else:
            # Share the vocabulary's integer objects between all occurrences.
            by_label = {str(i): i for i in vocab}
            with training_path.open(encoding='ascii') as f:
                train = [[by_label[w] for w in line.split()] for line in f]
        seen = {w for line in train for w in line}
        begin = time.perf_counter()
        start,lm = build(vocab,train,int(name))
        duration = time.perf_counter()-begin
        del train
        attach(m,start,lm,vocab,args.lm_scale,args.word_cost)
    gc.collect()
    size = sum(a.nbytes for a in lm) if lm else ''
    d = Decoder(m)
    result, fingerprints = [], []
    for i,r in enumerate(rows):
        uid = r['uid']
        path = CACHE/(uid+'.npy')
        assert sha(path)==r['scores_sha256']
        scores = np.load(path)
        if i==0:
            decode(d,scores)
        begin = time.perf_counter()
        hyp,active,complete = decode(d,scores)
        elapsed = time.perf_counter()-begin
        ref = refs[uid].split()
        pred = norm(hyp).split()
        fingerprints.append(hashlib.sha256(' '.join(pred).encode()).hexdigest())
        err,s,dele,ins = edits(ref,pred)
        chars = ''.join(ref)
        ce = edits(chars,''.join(pred))[0]
        words = [ids.get(w) for w in ref]
        oov = words.count(None)
        nll = events = hits = eligible = 0
        if lm and not oov:
            state = start
            for j,w in enumerate(words):
                if name in ('0','1'):
                    eligible += 1
                    hits += int(name=='0' or w in seen)
                elif name=='stock' or j>=int(name)-1:
                    eligible += 1
                    depth = 0
                    h = state
                    while h:
                        depth += 1
                        h = lm[6][h]
                    hits += int((name=='stock' or depth==int(name)-1)
                                and lookup(lm[3],lm[1],state,w)>=0)
                state,cost = match(lm,state,w)
                assert state>=0
                nll += cost
            nll += float(lm[-1][state])
            events = len(words)+1
        result.append(dict(model=name,uid=uid,corpus=r['corpus'],seconds=r['seconds'],
                           words=len(ref),chars=len(chars),S=s,D=dele,I=ins,CE=ce,
                           exact=int(err==0),complete=int(complete),decode_s=elapsed,
                           frames=len(scores),active=active,oov=oov,nll=nll,events=events,
                           hits=hits,eligible=eligible))
        if args.smoke:
            print(name,uid,err,complete,flush=True)
        if (i+1)%25==0:
            print(name,i+1,flush=True)
    tag = ('smoke_' if args.smoke else '')+name
    data = dict(rows=result,fingerprints=fingerprints,
                peak_mib=peak(),lm_bytes=size,build_s=duration,
                beam=args.beam,lm_scale=args.lm_scale,word_cost=args.word_cost)
    if training_path is not None:
        return data
    dump(CACHE/(tag+'.json'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model',choices=NAMES)
    p.add_argument('--beam',type=float,default=10.)
    p.add_argument('--lm-scale',type=float,default=1.)
    p.add_argument('--word-cost',type=float,default=0.)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    if args.model:
        with threadpool_limits(1):
            worker(args.model,args)
    else:
        for name in NAMES:
            subprocess.run([sys.executable,'-m',__spec__.name,'--model',name,*sys.argv[1:]],check=True)
