"""FastAPI WebSocket-сервер для минималистичного веб-интерфейса диктовки."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .adapters import ModelRegistry, StreamingSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RegisterPathRequest(BaseModel):
    path: str


def _pick_directory_dialog(initial_dir: str) -> Optional[str]:
    """Открывает системный диалог выбора папки поверх окна браузера."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.update()
        selected = filedialog.askdirectory(
            parent=root,
            title="Выберите папку с моделями распознавания",
            initialdir=initial_dir,
            mustexist=True,
        )
        root.destroy()
        return selected or None
    except Exception:
        if sys.platform == "win32":
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$d.Description = 'Выберите папку с моделями распознавания'; "
                f"$d.SelectedPath = '{initial_dir.replace(chr(39), chr(39) * 2)}'; "
                "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
                "Write-Output $d.SelectedPath }"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                check=False,
            )
            out = (res.stdout or "").strip()
            return out or None
        raise RuntimeError("Системный диалог выбора папки недоступен в этом окружении")


def create_app(
    registry: ModelRegistry,
    folder_picker: Optional[Callable[[str], Optional[str]]] = None,
) -> FastAPI:
    app = FastAPI(title="Russian Live ASR", docs_url=None, redoc_url=None)
    app.state.registry = registry
    pick_dir = folder_picker or _pick_directory_dialog

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/models")
    async def list_models() -> Dict[str, Any]:
        models = [m.to_dict() for m in registry.list_models()]
        return {
            "models": models,
            "search_roots": registry.search_roots,
        }

    @app.post("/api/models/scan")
    async def scan_models() -> Dict[str, Any]:
        models = [m.to_dict() for m in registry.scan()]
        return {
            "models": models,
            "search_roots": registry.search_roots,
        }

    @app.post("/api/models/register")
    async def register_model_path(req: RegisterPathRequest) -> Dict[str, Any]:
        try:
            added = registry.register_path(req.path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "added": [m.to_dict() for m in added],
            "models": [m.to_dict() for m in registry.list_models()],
        }

    @app.post("/api/models/browse")
    async def browse_models_folder() -> Dict[str, Any]:
        initial = str(registry.repo_root)
        try:
            selected = await asyncio.to_thread(pick_dir, initial)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        if not selected:
            return {"cancelled": True, "models": [m.to_dict() for m in registry.list_models()]}
        try:
            added = registry.register_path(selected)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "cancelled": False,
            "path": selected,
            "added": [m.to_dict() for m in added],
            "models": [m.to_dict() for m in registry.list_models()],
        }

    @app.websocket("/ws/dictation")
    async def ws_dictation(websocket: WebSocket) -> None:
        await websocket.accept()
        session: Optional[StreamingSession] = None
        active_model_id: Optional[str] = None
        last_partial: str = ""

        async def send_json(payload: Dict[str, Any]) -> None:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

        await send_json({"type": "state", "state": "idle", "message": ""})

        try:
            while True:
                message = await websocket.receive()
                msg_type = message.get("type")

                if msg_type == "websocket.disconnect":
                    break

                # Бинарный кадр — сырые сэмплы PCM16 LE 16 кГц mono
                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    if session is None:
                        continue
                    try:
                        finals, partial = await asyncio.to_thread(session.accept_pcm16, raw_bytes)
                    except Exception as exc:
                        await send_json({"type": "error", "message": f"Ошибка распознавания: {exc}"})
                        continue

                    for text in finals:
                        await send_json({"type": "final", "text": text})
                        last_partial = ""

                    if partial != last_partial:
                        last_partial = partial
                        await send_json({"type": "partial", "text": partial})
                    continue

                # Текстовый кадр — JSON-команды управления
                raw_text = message.get("text")
                if not raw_text:
                    continue
                try:
                    cmd = json.loads(raw_text)
                except json.JSONDecodeError:
                    await send_json({"type": "error", "message": "Некорректный JSON-запрос"})
                    continue

                action = cmd.get("type")

                if action == "load":
                    model_id = cmd.get("model_id")
                    if not model_id:
                        await send_json({"type": "error", "message": "Не указан model_id"})
                        continue
                    await send_json({"type": "state", "state": "loading", "message": "Загрузка модели…"})
                    try:
                        info, _, _ = await asyncio.to_thread(registry.ensure_loaded, model_id)
                        active_model_id = info.id
                        await send_json(
                            {
                                "type": "state",
                                "state": "ready",
                                "model_id": info.id,
                                "message": f"Модель готова: {info.name}",
                            }
                        )
                    except Exception as exc:
                        await send_json({"type": "error", "message": f"Ошибка загрузки модели: {exc}"})
                        await send_json({"type": "state", "state": "idle", "message": "Ошибка загрузки"})

                elif action == "start":
                    model_id = cmd.get("model_id") or active_model_id
                    if not model_id:
                        await send_json({"type": "error", "message": "Выберите модель перед началом диктовки"})
                        continue
                    await send_json({"type": "state", "state": "loading", "message": "Подготовка модели…"})
                    try:
                        info, new_session = await asyncio.to_thread(registry.create_session, model_id)
                        session = new_session
                        active_model_id = info.id
                        last_partial = ""
                        await send_json(
                            {
                                "type": "state",
                                "state": "recording",
                                "model_id": info.id,
                                "message": f"Идёт диктовка ({info.name})",
                            }
                        )
                    except Exception as exc:
                        session = None
                        await send_json({"type": "error", "message": f"Не удалось запустить диктовку: {exc}"})
                        await send_json({"type": "state", "state": "idle", "message": "Ошибка запуска"})

                elif action == "stop":
                    if session is not None:
                        await send_json({"type": "state", "state": "stopping", "message": "Завершение фразы…"})
                        try:
                            tail = await asyncio.to_thread(session.flush)
                            if tail:
                                await send_json({"type": "final", "text": tail})
                        except Exception as exc:
                            await send_json({"type": "error", "message": f"Ошибка завершения: {exc}"})
                        finally:
                            session = None
                            last_partial = ""
                            await send_json({"type": "partial", "text": ""})
                    await send_json(
                        {
                            "type": "state",
                            "state": "ready" if active_model_id else "idle",
                            "message": "Диктовка остановлена",
                        }
                    )

                elif action == "ping":
                    await send_json({"type": "pong"})

                else:
                    await send_json({"type": "error", "message": f"Неизвестная команда: {action}"})

        except WebSocketDisconnect:
            pass
        finally:
            if session is not None:
                try:
                    session.reset()
                except Exception:
                    pass

    return app
