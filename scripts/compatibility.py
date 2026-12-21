"""Run one engine per process, with identical PCM and no endpoint cuts."""

import argparse
import json
import time
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits


def peak_mib():
    if sys.platform == "win32":
        import ctypes as c

        counters = (c.c_size_t * 10)()
        if not c.windll.psapi.GetProcessMemoryInfo(
            c.c_void_p(-1), c.byref(counters), c.sizeof(counters)
        ):
            raise OSError("GetProcessMemoryInfo")
        return counters[1] / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1] / len(a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("audio")
    parser.add_argument("text")
    parser.add_argument("--engine", choices=["asr2", "vosk", "rescore"], default="asr2")
    args = parser.parse_args()
    x, sr = sf.read(args.audio, dtype="int16")
    if x.ndim != 1:
        raise ValueError("mono audio required")
    pcm = (
        resample_poly(x.astype("f"), 16000, sr)
        .round()
        .clip(-32768, 32767)
        .astype("<i2")
        .tobytes()
    )
    if args.engine == "vosk":
        import vosk

        model = vosk.Model(args.model)

        def run():
            stream = vosk.KaldiRecognizer(model, 16000)
            stream.AcceptWaveform(pcm)
            return json.loads(stream.FinalResult())["text"]

    else:
        from ruasr2 import Model, Stream

        model = Model(args.model)

        def run():
            stream = Stream(model, endpoint=False, rescore=args.engine == "rescore")
            stream.accept(pcm)
            return stream.flush()

    with threadpool_limits(1):
        for trial in range(2):
            start = time.perf_counter()
            hyp = run()
            elapsed = time.perf_counter() - start
            print(
                json.dumps(
                    dict(
                        engine=args.engine,
                        trial=trial,
                        text=hyp,
                        wer=distance(args.text.split(), hyp.split()),
                        cer=distance(args.text, hyp),
                        rtf=elapsed * 32000 / len(pcm),
                        peak_mib=peak_mib(),
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
