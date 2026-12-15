"""Точка входа: python -m web."""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path
from typing import List, Optional

import uvicorn

from .adapters import ModelRegistry
from .server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m web",
        description="Запуск локального веб-интерфейса для живой диктовки (ruasr2).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Хост сервера (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервера (по умолчанию 8000)")
    parser.add_argument(
        "--models-dir",
        action="append",
        dest="models_dirs",
        default=None,
        help="Каталог с моделями (можно указать несколько раз)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не открывать браузер автоматически при старте",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    search_roots = [Path(p) for p in args.models_dirs] if args.models_dirs else None

    registry = ModelRegistry(
        repo_root=repo_root,
        search_roots=search_roots,
        state_file=Path(__file__).resolve().parent / ".saved_dirs.json",
    )
    app = create_app(registry)

    url = f"http://{args.host}:{args.port}"
    models = registry.list_models()
    print(f"ASR Web UI: {url}")
    print(f"Найдено моделей: {len(models)}")
    for m in models:
        print(f"  - [{m.engine}] {m.name} ({m.family})")
    if not models:
        print("  (Модели не найдены — положите модель в models/ или укажите путь прямо в веб-интерфейсе)")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
