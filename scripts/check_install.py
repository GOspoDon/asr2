"""Run with python -I outside the checkout against an installed wheel."""

import argparse
from importlib.metadata import distributions
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
from ruasr2 import Model, Stream
from ruasr2.evaluate import audio
from threadpoolctl import threadpool_limits
from web.adapters import ModelRegistry, Ruasr2Adapter
from web.server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    packages = [
        d.name
        for d in distributions()
        if d.name.lower().startswith(
            (
                "torch",
                "vosk",
                "libvosk",
                "kaldi",
                "pykaldi",
                "nvidia",
                "cuda",
                "whisper",
                "sherpa",
            )
        )
    ]
    if packages or shutil.which("nnet3-compute"):
        raise RuntimeError(f"unisolated environment: {packages}")
    pcm = audio(args.wav).tobytes()
    model = Model(args.model)
    hypotheses = []
    for stride in (len(pcm), 634, 3200):
        stream = Stream(model, endpoint=False)
        for i in range(0, len(pcm), stride):
            stream.accept(pcm[i : i + stride])
        hypotheses.append(stream.flush())
    if not hypotheses[0] or len(set(hypotheses)) != 1:
        raise ValueError(hypotheses)
    root = Path.cwd()
    registry = ModelRegistry(
        repo_root=root, search_roots=[args.model], adapters=[Ruasr2Adapter(root)]
    )
    with TestClient(create_app(registry)) as client:
        for path in ("/", "/static/app.js", "/api/health"):
            client.get(path).raise_for_status()
        info = client.get("/api/models").json()["models"][0]
        with client.websocket_connect("/ws/dictation") as ws:
            ws.receive_json()
            ws.send_json(dict(type="start", model_id=info["id"]))
            for state in ("loading", "recording"):
                msg = ws.receive_json()
                if msg.get("state") != state:
                    raise RuntimeError(msg)
            for i in range(0, len(pcm), 3200):
                ws.send_bytes(pcm[i : i + 3200])
            ws.send_json(dict(type="stop"))
            finals = []
            while True:
                msg = ws.receive_json()
                if msg["type"] == "error":
                    raise RuntimeError(msg)
                if msg["type"] == "final":
                    finals.append(msg["text"])
                if msg.get("state") == "ready":
                    break
            if not " ".join(finals).strip():
                raise RuntimeError("empty WebSocket transcript")
            print(hypotheses[0], finals)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
