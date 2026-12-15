"""Run with python -m scripts.e17_check after import. No Vosk dependency."""
from pathlib import Path
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from ruasr2 import Model, Stream
from ruasr2.evaluate import dataset
from ruasr2.nnet import eval_node
from ruasr2.decoder import Decoder


def main():
    m = Model('models/russian')
    stream = Stream(m,False)
    clips = [x for _,_,x in dataset('data/dev_small')]
    root = Path('experiments/E17')
    if (root/'scores').exists():
        for key in ('mfcc','mid','scores'):
            raw = (root/key).read_bytes()
            if not raw.startswith(b'utt \x00B'):
                raise ValueError('expected Kaldi binary utt matrix')
            ref = np.frombuffer(raw, dtype='<f4', offset=19).reshape(int.from_bytes(raw[10:14], 'little'), int.from_bytes(raw[15:19], 'little'))
            if key=='mfcc':
                x = m.front(clips[1].astype('f'))
                actual = x
                padded = np.pad(ref,((26,14),(0,0)),mode='edge')
            elif key=='mid':
                cache = {'input':padded,'ivector':np.zeros_like(padded)}
                actual = eval_node('tdnnf4.noop',m.nodes,m.comps,cache,len(padded))[26:-14:3]
            else:
                actual = m.forward(np.pad(x,((26,14),(0,0)),mode='edge'))[26:-14:3]
            diff = abs(actual-ref)
            print(key,diff.shape,diff.mean(),diff.max())
            assert diff.max()<.001

    def decode(x, stride):
        result = []
        for i in range(0,len(x),stride):
            result.extend(stream.accept(x[i:i+stride]))
        last = stream.flush()
        if last:
            result.append(last)
        return result

    for x in clips[:5]:
        base = decode(x,len(x))
        feats = m.front(x.astype('f'))
        decoder = Decoder(m)
        for row in m.forward(np.pad(feats,((26,14),(0,0)),mode='edge'))[26:-14:3]:
            decoder.step(row)
        assert decoder.best(True)[0]==' '.join(base)
        for stride in (1,317,1600,4096):
            if stride==1 and x is not clips[0]:
                continue
            assert decode(x,stride)==base
    print('chunk parity OK')
    stream.endpoint = True
    assert decode(np.zeros(30*16000,np.int16),1600)==[]
    print('silence OK')
    chunk = np.concatenate((clips[1],np.zeros(2*16000,np.int16)))
    expected = decode(chunk,1600)
    print('single',expected)
    result = []
    start = time.perf_counter()
    for i in range(60):
        for j in range(0,len(chunk),1600):
            result.extend(stream.accept(chunk[j:j+1600]))
        if i in (0,29,59):
            print(i,psutil.Process().memory_info().rss,len(stream.feats),len(stream.pcm))
    last = stream.flush()
    if last:
        result.append(last)
    print('duration',60*len(chunk)/16000,'seconds elapsed',time.perf_counter()-start,
          'segments',len(result),'exact',sum(t==expected[0] for t in result),
          'peak',psutil.Process().memory_info().rss)
    assert result==expected*60


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
