"""Separate Vosk oracle only. Read PCM from a private staging directory."""
import json
from pathlib import Path
import sys
import time
import vosk

vosk.SetLogLevel(-1)
model = vosk.Model(sys.argv[1])
root = Path(sys.argv[2])
for path in root.glob('*.items'):
    rows = json.loads(path.read_text(encoding='utf8'))
    for row in rows:
        pcm = (root/row.pop('pcm')).read_bytes()
        rec = vosk.KaldiRecognizer(model,16000)
        first = None
        start = time.perf_counter()
        for i in range(0,len(pcm),3200):
            rec.AcceptWaveform(pcm[i:i+3200])
            if first is None and json.loads(rec.PartialResult())['partial']:
                first = min(i+3200,len(pcm))/32000
        hyp = json.loads(rec.FinalResult())['text']
        row.update(hyp=hyp,partial=first,elapsed=time.perf_counter()-start)
    path.with_suffix('.vosk').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
