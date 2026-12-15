"""Run sequentially with python -m scripts.e17_bench --oracle <python-with-vosk>."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import psutil
from threadpoolctl import threadpool_limits

from ruasr2 import Model
from ruasr2.evaluate import evaluate, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--oracle',help='optional separate interpreter with Vosk installed')
    args = parser.parse_args()
    root = Path('experiments/E17')
    root.mkdir(parents=True, exist_ok=True)
    if args.oracle:
        with subprocess.Popen([args.oracle,'scripts/e17_reference.py',
                               'models/vosk-model-small-ru-0.22',root]) as child:
            proc = psutil.Process(child.pid)
            peak = 0
            while child.poll() is None:
                try:
                    peak = max(peak,proc.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                time.sleep(.2)
            if child.wait():
                raise RuntimeError('reference failed')
            print('oracle peak',peak,flush=True)
    model = Model('models/russian')
    for ds in ('dev_small','dev_mic','dev_general'):
        print(ds,flush=True)
        dst = root/(ds+'.ours')
        evaluate(model,'data/'+ds,dst)
        ref = root/(ds+'.vosk')
        if ref.exists():
            a,b = [json.loads(p.read_text(encoding='utf8')) for p in (dst,ref)]
            if [(r['key'],r['ref'],r['seconds']) for r in a] != [
                    (r['key'],r['ref'],r['seconds']) for r in b]:
                raise ValueError('stale oracle results')
            summary(b)
            print('identical',sum(x['hyp']==y['hyp'] for x,y in zip(a,b)),flush=True)
    print('peak',psutil.Process().memory_info().rss)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
