"""Тесты реестра моделей, адаптеров и FastAPI WebSocket-сервера (web/)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Optional, Tuple

from web.adapters import (
    EngineAdapter,
    ModelInfo,
    ModelRegistry,
    Ruasr2Adapter,
    StreamingSession,
)

try:
    from fastapi.testclient import TestClient
    from web.server import create_app

    HAS_FASTAPI = True
except (ImportError, RuntimeError):
    HAS_FASTAPI = False


class _FakeSession(StreamingSession):
    def __init__(self) -> None:
        self.chunks = 0

    def accept_pcm16(self, pcm_bytes: bytes) -> Tuple[List[str], str]:
        self.chunks += 1
        if self.chunks == 1:
            return [], "привет"
        if self.chunks == 2:
            return ["привет мир"], ""
        return [], "тест"

    def flush(self) -> str:
        return "финал"

    def reset(self) -> None:
        self.chunks = 0


class _FakeAdapter(EngineAdapter):
    engine_name = "fake"

    def detect(self, directory: Path, display_name: str) -> Optional[ModelInfo]:
        if (directory / "fake.model").is_file():
            return ModelInfo(
                id="fake:test",
                name=display_name,
                path=str(directory.resolve()),
                engine=self.engine_name,
                family="Fake ASR",
            )
        return None

    def load_model(self, model_path: Path, **options: Any) -> Any:
        return {"loaded": str(model_path)}

    def create_session(self, loaded_model: Any, **options: Any) -> StreamingSession:
        return _FakeSession()


class TestModelRegistry(unittest.TestCase):
    def test_original_graph_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = Ruasr2Adapter(root)
            for name in ("am/final.mdl", "conf/model.conf", "conf/mfcc.conf",
                         "graph/HCLr.fst"):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            self.assertIsNone(adapter.detect(root, "incomplete"))
            (root / "graph/Gr.fst").touch()
            self.assertEqual(adapter.detect(root, "split").engine, "ruasr2")
            (root / "graph/Gr.fst").unlink()
            (root / "graph/HCLG.fst").touch()
            (root / "graph/words.txt").touch()
            self.assertEqual(adapter.detect(root, "static").engine, "ruasr2")

    def test_detects_ruasr2_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. ruasr2 модель
            m_v2 = root / "models" / "russian"
            m_v2.mkdir(parents=True)
            (m_v2 / "manifest.json").write_text(
                json.dumps({"family": "chain-context"}), encoding="utf-8"
            )
            (m_v2 / "model.json").write_text("{}", encoding="utf-8")
            (m_v2 / "weights.npz").write_bytes(b"")

            registry = ModelRegistry(
                repo_root=root,
                adapters=[Ruasr2Adapter(root)],
            )
            models = registry.list_models()
            engines = {m.engine: m for m in models}

            self.assertEqual(len(models), 1)
            self.assertIn("ruasr2", engines)
            self.assertIn("chain-context", engines["ruasr2"].family)

    def test_register_custom_path_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            valid_dir = root / "custom_model"
            valid_dir.mkdir()
            (valid_dir / "fake.model").write_text("ok", encoding="utf-8")

            registry = ModelRegistry(
                repo_root=root,
                search_roots=[],
                adapters=[_FakeAdapter()],
            )
            self.assertEqual(registry.list_models(), [])

            with self.assertRaises(FileNotFoundError):
                registry.register_path(str(root / "does_not_exist"))

            with self.assertRaises(ValueError):
                registry.register_path(str(empty_dir))

            added = registry.register_path(str(valid_dir))
            self.assertEqual(len(added), 1)
            self.assertEqual(added[0].id, "fake:test")

    def test_persists_saved_dirs_between_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "external_models"
            ext_dir.mkdir()
            (ext_dir / "fake.model").write_text("ok", encoding="utf-8")
            state_file = root / ".saved_dirs.json"

            reg1 = ModelRegistry(
                repo_root=root,
                search_roots=[],
                adapters=[_FakeAdapter()],
                state_file=state_file,
            )
            reg1.register_path(str(ext_dir))

            reg2 = ModelRegistry(
                repo_root=root,
                search_roots=[],
                adapters=[_FakeAdapter()],
                state_file=state_file,
            )
            self.assertEqual([m.id for m in reg2.list_models()], ["fake:test"])


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx не установлены в текущем окружении")
class TestWebServer(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ASR2_SMALL") and os.getenv("ASR2_WAV"),
                         "set ASR2_SMALL and ASR2_WAV for real speech")
    def test_original_speech(self):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        model = Path(os.environ["ASR2_SMALL"]).resolve()
        samples, rate = sf.read(os.environ["ASR2_WAV"], always_2d=True)
        pcm = np.clip(np.rint(resample_poly(samples.mean(axis=1), 16000, rate)
                              * 32768), -32768, 32767).astype("<i2").tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = ModelRegistry(repo_root=root, search_roots=[model],
                                     adapters=[Ruasr2Adapter(root)])
            client = TestClient(create_app(registry))
            info = client.get("/api/models").json()["models"][0]
            with client.websocket_connect("/ws/dictation") as ws:
                ws.receive_json()
                ws.send_json({"type": "start", "model_id": info["id"]})
                self.assertEqual(ws.receive_json()["state"], "loading")
                self.assertEqual(ws.receive_json()["state"], "recording")
                for i in range(0, len(pcm), 3200):
                    ws.send_bytes(pcm[i:i+3200])
                ws.send_json({"type": "stop"})
                finals = []
                while True:
                    msg = ws.receive_json()
                    self.assertNotEqual(msg["type"], "error", msg)
                    if msg["type"] == "final":
                        finals.append(msg["text"])
                    if msg.get("state") == "ready":
                        break
                self.assertTrue(" ".join(finals).strip())

    def test_http_and_websocket_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models" / "demo"
            model_dir.mkdir(parents=True)
            (model_dir / "fake.model").write_text("ok", encoding="utf-8")

            registry = ModelRegistry(
                repo_root=root,
                search_roots=[root / "models"],
                adapters=[_FakeAdapter()],
            )
            client = TestClient(create_app(registry))

            # Главная страница и health
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})

            # Список моделей
            models_resp = client.get("/api/models").json()
            self.assertEqual(len(models_resp["models"]), 1)
            model_id = models_resp["models"][0]["id"]

            # WebSocket сессия диктовки
            with client.websocket_connect("/ws/dictation") as ws:
                init_msg = json.loads(ws.receive_text())
                self.assertEqual(init_msg["type"], "state")

                ws.send_text(json.dumps({"type": "start", "model_id": model_id}))
                loading_msg = json.loads(ws.receive_text())
                self.assertEqual(loading_msg["state"], "loading")
                rec_msg = json.loads(ws.receive_text())
                self.assertEqual(rec_msg["state"], "recording")

                # Чанк 1 -> partial
                ws.send_bytes(b"\x00\x00" * 1600)
                m1 = json.loads(ws.receive_text())
                self.assertEqual(m1, {"type": "partial", "text": "привет"})

                # Чанк 2 -> final
                ws.send_bytes(b"\x00\x00" * 1600)
                m2 = json.loads(ws.receive_text())
                self.assertEqual(m2, {"type": "final", "text": "привет мир"})

                # Стоп -> flush -> final + очистка partial + ready
                ws.send_text(json.dumps({"type": "stop"}))
                stopping = json.loads(ws.receive_text())
                self.assertEqual(stopping["state"], "stopping")
                tail = json.loads(ws.receive_text())
                self.assertEqual(tail, {"type": "final", "text": "финал"})
                clear_partial = json.loads(ws.receive_text())
                self.assertEqual(clear_partial, {"type": "partial", "text": ""})
                ready = json.loads(ws.receive_text())
                self.assertEqual(ready["state"], "ready")


if __name__ == "__main__":
    unittest.main()
