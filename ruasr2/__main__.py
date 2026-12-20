import argparse
import sys
import time

from threadpoolctl import threadpool_limits

from . import Model, Stream
from .evaluate import audio, evaluate


def blocks(args):
    if args.cmd == "live":
        import queue

        import sounddevice as sd

        pending = queue.Queue(maxsize=30)

        def capture(data, frames, timing, status):
            if status.input_overflow:
                print("input overflow", file=sys.stderr)
            try:
                pending.put_nowait(bytes(data))
            except queue.Full:
                print("audio queue full, block lost", file=sys.stderr)

        with sd.RawInputStream(
            samplerate=16000,
            channels=1,
            dtype="int16",
            blocksize=1600,
            device=args.device,
            callback=capture,
        ) as mic:
            print("READY", file=sys.stderr, flush=True)
            while mic.active:
                try:
                    yield pending.get(timeout=0.2)
                except queue.Empty:
                    continue
    elif args.wav == "-":
        while data := sys.stdin.buffer.read(3200):
            yield data
    else:
        samples = audio(args.wav).tobytes()
        for i in range(0, len(samples), 3200):
            yield samples[i : i + 3200]


def run():
    parser = argparse.ArgumentParser(prog="python -m ruasr2")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser(
        "repack-graph",
        help="rebuild lexicon, bigram LM and WFST for an existing TDNN-F bundle",
    )
    p.add_argument("--model", required=True, help="source model bundle directory")
    p.add_argument("--out", required=True, help="target model bundle directory")
    p.add_argument("--lm-text", required=True, help="plain text corpus (one sentence per line)")
    p.add_argument("--lexicon", default=None, help="optional pronunciation lexicon file")
    p.add_argument("--max-vocab", type=int, default=75000)
    p.add_argument("--min-bigram-count", type=int, default=2)
    p.add_argument("--discount", type=float, default=0.75)
    p.add_argument("--lm-scale", type=float, default=None)
    p.add_argument("--word-cost", type=float, default=None)
    p.add_argument("--beam", type=float, default=None)
    p.add_argument("--max-active", type=int, default=None)
    p.add_argument("--max-variants", type=int, default=2)
    for cmd in ("recognize", "live", "evaluate", "inspect"):
        p = sub.add_parser(cmd)
        p.add_argument(
            "--model",
            default="models/russian",
            help="model bundle (default: models/russian)",
        )
        if cmd == "inspect":
            continue
        if cmd == "evaluate":
            p.add_argument("--data", required=True)
            p.add_argument("--out")
            modes = p.add_mutually_exclusive_group()
            modes.add_argument(
                "--phone-loop",
                action="store_true",
                help="independent phone decoding with the native model topology",
            )
            modes.add_argument(
                "--context-loop",
                action="store_true",
                help="use the same lexical context restrictions for mono and tied models",
            )
            modes.add_argument(
                "--align", action="store_true", help="forced alignment statistics only"
            )
            continue
        p.add_argument("--rtf", action="store_true")
        p.add_argument(
            "--partial", action=argparse.BooleanOptionalAction, default=cmd == "live"
        )
        p.add_argument(
            "--endpoint", action=argparse.BooleanOptionalAction, default=cmd == "live"
        )
        if cmd == "live":
            p.add_argument("--device", type=int)
        else:
            p.add_argument("wav", help="mono 16 kHz WAV or - for raw s16le")
    args = parser.parse_args()
    if args.cmd == "train":
        from .train import train

        train(args.config, args.resume)
        return
    if args.cmd == "repack-graph":
        from .graph import repack_graph

        decoder_override = {}
        if args.lm_scale is not None:
            decoder_override["lm_scale"] = args.lm_scale
        if args.word_cost is not None:
            decoder_override["word_cost"] = args.word_cost
        if args.beam is not None:
            decoder_override["beam"] = args.beam
        if args.max_active is not None:
            decoder_override["max_active"] = args.max_active
        stats = repack_graph(
            model_dir=args.model,
            out_dir=args.out,
            lm_text=args.lm_text,
            lexicon_path=args.lexicon,
            max_vocab=args.max_vocab,
            min_bigram_count=args.min_bigram_count,
            discount=args.discount,
            decoder=decoder_override or None,
            max_variants=args.max_variants,
        )
        print(
            "repacked",
            stats["family"],
            "words",
            stats["words"],
            "sentences",
            stats["sentences"],
            "states",
            stats["states"],
            "arcs",
            stats["arcs"],
        )
        return
    if args.cmd == "inspect":
        m = Model(args.model)
        info = m.manifest
        print(
            "format",
            info["version"],
            info["family"],
            "PDF",
            info["pdfs"],
            "states",
            len(m.final),
            "arcs",
            len(m.arcs),
            "words",
            len(m.words),
        )
        return
    model = Model(args.model)
    if args.cmd == "evaluate":
        if args.align:
            from .evaluate import alignment_stats

            return alignment_stats(model, args.data, args.out)
        return evaluate(model, args.data, args.out, "context" if args.context_loop else args.phone_loop)
    stream = Stream(model, args.endpoint)
    if args.cmd == "live":
        # Fault in graph pages and warm the JIT before starting PortAudio.
        model.arcs[::128, 0].sum()
        stream.accept(bytes(32000))
        stream.flush()
    samples = elapsed = 0
    prev = ""
    try:
        for data in blocks(args):
            start = time.perf_counter()
            samples += len(data) // 2
            for line in stream.accept(data):
                print(line, flush=True)
                prev = ""
            if args.partial:
                text = stream.partial()
                if text and text != prev:
                    print("partial", text, file=sys.stderr, flush=True)
                prev = text
            elapsed += time.perf_counter() - start
    except KeyboardInterrupt:
        pass
    start = time.perf_counter()
    last = stream.flush()
    elapsed += time.perf_counter() - start
    if last:
        print(last, flush=True)
    if args.rtf and samples:
        print(f"RTF {elapsed * 16000 / samples:.3f}", file=sys.stderr)


def main():
    with threadpool_limits(limits=1):
        run()


if __name__ == "__main__":
    main()
