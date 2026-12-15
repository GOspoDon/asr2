"""Generate independent numerical references in experiments/E17 with Kaldi on PATH."""
from pathlib import Path
import re
import subprocess

import numpy as np
import soundfile as sf

from ruasr2.evaluate import dataset


def run(*args):
    subprocess.run(args,check=True)


def main():
    root = Path('experiments/E17')
    root.mkdir(exist_ok=True,parents=True)
    src = Path('models/vosk-model-small-ru-0.22')
    am = src/'am/final.mdl'
    x = list(dataset('data/dev_small'))[1][2]
    sf.write(root/'test.wav',x,16000,subtype='PCM_16')
    def file(name, text):
        (root/name).write_text(text,encoding='ascii',newline='\n')
    file('wav.scp',f'utt {root.as_posix()}/test.wav\n')
    file('iv','utt [ '+'0 '*40+']\n')
    file('ph',''.join(f'ph{i} {i}\n' for i in range(203)))
    tr = subprocess.check_output(['show-transitions',root/'ph',am]).decode('ascii')
    pairs = re.findall(r'forward-pdf = (\d+) self-loop-pdf = (\d+)',tr)
    pdf = np.load('models/russian/transition.npz')['pdf']
    np.testing.assert_array_equal(pdf[1:],np.asarray(pairs,dtype=int)[:,::-1].ravel())
    print('verified',len(pdf)-1,'transition IDs')
    run('compute-mfcc-feats',f'--config={src}/conf/mfcc.conf','--dither=0',
        f'scp:{root}/wav.scp',f'ark:{root}/mfcc')
    run('nnet3-am-copy','--raw=true',am,root/'net')
    file('layer.conf','output-node name=output input=tdnnf4.noop objective=linear\n')
    run('nnet3-copy',f'--nnet-config={root}/layer.conf',root/'net',root/'midnet')
    for model,dst in [('net','scores'),('midnet','mid')]:
        run('nnet3-compute','--use-gpu=no','--frame-subsampling-factor=3','--frames-per-chunk=51',
            f'--ivectors=ark:{root}/iv',root/model,f'ark:{root}/mfcc',f'ark:{root}/{dst}')


if __name__ == '__main__':
    main()
