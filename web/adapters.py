"""Адаптеры потоковых движков распознавания (ruasr2).

Единый контракт StreamingSession позволяет подключать один и тот же веб-интерфейс
к разным бэкендам без изменения фронтенда и WebSocket-протокола.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SAMPLE_RATE = 16000
_SKIP_DIRS = {
    ".git",
    ".github",
    ".venv",
    ".venv-train",
    "venv",
    "__pycache__",
    "node_modules",
    "data",
    "features",
    "docs",
    "tests",
    "scripts",
    "tools",
    "configs",
    "web",
    ".pytest_cache",
}


@dataclass(frozen=True)
class ModelInfo:
    """Описание обнаруженной локальной модели распознавания."""

    id: str
    name: str
    path: str
    engine: str
    family: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


class StreamingSession(ABC):
    """Потоковая сессия диктовки: вход — mono PCM16 LE 16 кГц."""

    @abstractmethod
    def accept_pcm16(self, pcm_bytes: bytes) -> Tuple[List[str], str]:
        """Обработать чанк PCM16 и вернуть (список финальных фраз, текущая partial-гипотеза)."""

    @abstractmethod
    def flush(self) -> str:
        """Завершить текущую фразу и сбросить состояние."""

    @abstractmethod
    def reset(self) -> None:
        """Сбросить внутреннее состояние без выдачи текста."""


class EngineAdapter(ABC):
    """Базовый адаптер движка ASR."""

    engine_name: str = ""

    @abstractmethod
    def detect(self, directory: Path, display_name: str) -> Optional[ModelInfo]:
        """Определить, является ли каталог моделью данного движка."""

    @abstractmethod
    def load_model(self, model_path: Path, **options: Any) -> Any:
        """Загрузить модель в память (вызывается с кэшированием в ModelRegistry)."""

    @abstractmethod
    def create_session(self, loaded_model: Any, **options: Any) -> StreamingSession:
        """Создать потоковую сессию поверх уже загруженной модели."""


def _make_model_id(engine: str, path: Path) -> str:
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{engine}:{digest}"


def _threadpool_ctx():
    try:
        from threadpoolctl import threadpool_limits  # type: ignore

        return threadpool_limits(limits=1)
    except ImportError:
        return nullcontext()


# ---------------------------------------------------------------------------
# Адаптер ruasr2 (TDNN-F / HMM)
# ---------------------------------------------------------------------------


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class _IdlePreRollVad:
    """Мягкий VAD-гейт простоя с кольцевым pre-roll 300 мс (4800 сэмплов).

    В режиме простоя (когда декодер молчит) накапливает немодифицированный
    кольцевой буфер pre-roll и открывает подачу в Stream при превышении
    адаптивного порога энергии (+10 дБ над фоном). Сам речевой сигнал
    никогда не фильтруется и не искажается.
    """

    def __init__(
        self,
        pre_roll_samples: int = 4800,
        trigger_db: float = 10.0,
        min_speech_db: float = -55.0,
        noise_alpha: float = 0.05,
        hangover_silent_samples: int = 16000,
    ) -> None:
        self.pre_roll_bytes = int(pre_roll_samples) * 2
        self.trigger_db = float(trigger_db)
        self.min_speech_db = float(min_speech_db)
        self.noise_alpha = float(noise_alpha)
        self.hangover_silent_samples = int(hangover_silent_samples)
        self._preroll = bytearray()
        self._noise_db: Optional[float] = None
        self._last_rms_db: float = -70.0
        self._gate_open = False
        self._silent_samples = 0

    @property
    def is_open(self) -> bool:
        return self._gate_open

    @staticmethod
    def _chunk_rms_db(pcm_bytes: bytes) -> float:
        import numpy as np

        samples = np.frombuffer(pcm_bytes, dtype="<i2")
        if samples.size == 0:
            return -120.0
        x = samples.astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(x * x)))
        return 20.0 * math.log10(max(rms, 1e-12))

    def process_idle(self, pcm_bytes: bytes) -> Optional[bytes]:
        """Обрабатывает чанк: возвращает немодифицированный PCM для Stream или None при простое."""
        rms_db = self._chunk_rms_db(pcm_bytes)
        clamped_db = max(rms_db, -70.0)
        self._last_rms_db = clamped_db

        if self._noise_db is None:
            # Первый чанк инициализирует оценку фона (не выше -35 dBFS, чтобы не пропустить речь с 1-го кадра).
            self._noise_db = min(clamped_db, -35.0)

        threshold_db = max(self._noise_db + self.trigger_db, self.min_speech_db)

        if not self._gate_open:
            if rms_db >= threshold_db:
                self._gate_open = True
                self._silent_samples = 0
                payload = bytes(self._preroll) + pcm_bytes
                self._preroll.clear()
                return payload
            # Режим простоя: обновляем фон и держим последние 300 мс в кольцевом pre-roll.
            self._noise_db = (1.0 - self.noise_alpha) * self._noise_db + self.noise_alpha * clamped_db
            self._preroll.extend(pcm_bytes)
            if len(self._preroll) > self.pre_roll_bytes:
                del self._preroll[: len(self._preroll) - self.pre_roll_bytes]
            return None

        # Гейт открыт: пропускаем чанк без изменений и отслеживаем длинную тишину.
        if rms_db < threshold_db:
            self._silent_samples += len(pcm_bytes) // 2
        else:
            self._silent_samples = 0
        return pcm_bytes

    def notify_decoder_state(
        self, finals: List[str], partial: str, stream_frames: int
    ) -> bool:
        """Закрывает гейт обратно в простой; возвращает True, если нужно сбросить Stream."""
        if not self._gate_open:
            return False
        if finals and not partial and stream_frames == 0:
            self._gate_open = False
            self._silent_samples = 0
            return False
        if not partial:
            # При отсутствии текста медленно подтягиваем оценку фона, чтобы
            # громкий стационарный шум (>= -25 dBFS) не держал гейт открытым бесконечно.
            if self._noise_db is not None and self._last_rms_db > self._noise_db:
                self._noise_db += 0.02 * (self._last_rms_db - self._noise_db)
            if self._silent_samples >= self.hangover_silent_samples:
                self._gate_open = False
                self._silent_samples = 0
                return stream_frames > 0
        return False

    def reset(self) -> None:
        self._preroll.clear()
        self._noise_db = None
        self._last_rms_db = -70.0
        self._gate_open = False
        self._silent_samples = 0


class _Ruasr2Session(StreamingSession):
    def __init__(self, stream: Any, idle_vad: Optional[bool] = None) -> None:
        self._stream = stream
        use_vad = _env_flag("ASR_IDLE_VAD", False) if idle_vad is None else bool(idle_vad)
        self._vad: Optional[_IdlePreRollVad] = _IdlePreRollVad() if use_vad else None

    def accept_pcm16(self, pcm_bytes: bytes) -> Tuple[List[str], str]:
        if not pcm_bytes:
            return [], self._stream.partial()
        # Обрезаем нечётный хвост, если прилетел некратный 2 байтам чанк.
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return [], self._stream.partial()
        chunk = pcm_bytes[:usable]
        if self._vad is not None:
            payload = self._vad.process_idle(chunk)
            if payload is None:
                return [], ""
            chunk = payload
        with _threadpool_ctx():
            finals = [text.strip() for text in self._stream.accept(chunk) if text and text.strip()]
            partial = (self._stream.partial() or "").strip()
        if self._vad is not None:
            should_reset = self._vad.notify_decoder_state(
                finals, partial, int(getattr(self._stream, "frames", 0))
            )
            if should_reset:
                self._stream.reset()
        return finals, partial

    def flush(self) -> str:
        with _threadpool_ctx():
            text = (self._stream.flush() or "").strip()
        if self._vad is not None:
            self._vad.reset()
        return text

    def reset(self) -> None:
        self._stream.reset()
        if self._vad is not None:
            self._vad.reset()


class Ruasr2Adapter(EngineAdapter):
    """Адаптер для движка ruasr2 (TDNN-F/HMM, каталог ruasr2/)."""

    engine_name = "ruasr2"

    def __init__(self, repo_root: Path) -> None:
        self._repo_root = repo_root

    def detect(self, directory: Path, display_name: str) -> Optional[ModelInfo]:
        manifest_file = directory / "manifest.json"
        if not (
            manifest_file.is_file()
            and (directory / "model.json").is_file()
            and (directory / "weights.npz").is_file()
        ):
            return None
        family = "TDNN-F"
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            raw_family = manifest.get("family")
            if raw_family:
                family = f"TDNN-F ({raw_family})"
        except (OSError, json.JSONDecodeError):
            pass
        return ModelInfo(
            id=_make_model_id(self.engine_name, directory),
            name=display_name,
            path=str(directory.resolve()),
            engine=self.engine_name,
            family=family,
        )

    def _import_ruasr2(self):
        try:
            from ruasr2.runtime import Model, Stream  # type: ignore

            return Model, Stream
        except ImportError as exc:
            raise RuntimeError(
                f"Не удалось импортировать ruasr2 ({exc}). "
                "Установите зависимости из requirements.txt (numpy, scipy, numba)."
            ) from exc

    def load_model(self, model_path: Path, **options: Any) -> Any:
        import numpy as np

        Model, Stream = self._import_ruasr2()
        with _threadpool_ctx():
            model = Model(str(model_path))
            # Прогрев графа и JIT-компиляции Numba до старта диктовки.
            warmup = Stream(model, endpoint=True)
            warmup.accept(np.zeros(1600, dtype="<i2"))
            warmup.reset()
        return model

    def create_session(self, loaded_model: Any, **options: Any) -> StreamingSession:
        _, Stream = self._import_ruasr2()
        idle_vad = options.get("idle_vad", None)
        return _Ruasr2Session(Stream(loaded_model, endpoint=True), idle_vad=idle_vad)


# ---------------------------------------------------------------------------
# Реестр моделей и кэш загруженных движков
# ---------------------------------------------------------------------------


class ModelRegistry:
    """Поиск локальных моделей, сопоставление с адаптером и потокобезопасное кэширование."""

    def __init__(
        self,
        repo_root: Path,
        search_roots: Optional[Sequence[Path]] = None,
        adapters: Optional[Sequence[EngineAdapter]] = None,
        state_file: Optional[Path] = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self._state_file = state_file
        if adapters is None:
            self._adapters: List[EngineAdapter] = [
                Ruasr2Adapter(self.repo_root),
            ]
        else:
            self._adapters = list(adapters)

        self._adapter_by_name: Dict[str, EngineAdapter] = {a.engine_name: a for a in self._adapters}
        self._search_roots: List[Path] = list(search_roots) if search_roots is not None else self._default_roots()
        self._load_saved_roots()
        self._models: Dict[str, ModelInfo] = {}
        self._loaded_cache: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.scan()

    def _default_roots(self) -> List[Path]:
        # Сканируем весь корень проекта (служебные папки отсекаются в _SKIP_DIRS),
        # чтобы находить модели независимо от того, в какую подпапку их положили.
        candidates = [self.repo_root]
        env_dirs = os.environ.get("ASR_MODELS_DIR", "").strip()
        if env_dirs:
            for item in env_dirs.split(os.pathsep):
                if item.strip():
                    p = Path(item.strip()).expanduser().resolve()
                    if p not in candidates:
                        candidates.append(p)
        return candidates

    def _load_saved_roots(self) -> None:
        if not self._state_file or not self._state_file.is_file():
            return
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            for raw in data.get("saved_dirs", []):
                p = Path(raw).expanduser().resolve()
                if p.is_dir() and p not in self._search_roots:
                    self._search_roots.append(p)
        except (OSError, json.JSONDecodeError):
            pass

    def _save_root(self, path: Path) -> None:
        if not self._state_file:
            return
        try:
            existing: List[str] = []
            if self._state_file.is_file():
                existing = json.loads(self._state_file.read_text(encoding="utf-8")).get("saved_dirs", [])
            resolved = str(path.resolve())
            if resolved not in existing:
                existing.append(resolved)
                self._state_file.write_text(
                    json.dumps({"saved_dirs": existing}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except OSError:
            pass

    @property
    def search_roots(self) -> List[str]:
        return [str(p) for p in self._search_roots]

    def _display_name(self, directory: Path) -> str:
        resolved = directory.resolve()
        try:
            rel = resolved.relative_to(self.repo_root)
            return rel.as_posix()
        except ValueError:
            return resolved.name

    def _detect_dir(self, directory: Path) -> Optional[ModelInfo]:
        display_name = self._display_name(directory)
        for adapter in self._adapters:
            info = adapter.detect(directory, display_name)
            if info is not None:
                return info
        return None

    def _walk(self, root: Path, max_depth: int = 4) -> List[ModelInfo]:
        found: List[ModelInfo] = []
        if not root.is_dir():
            return found

        root_resolved = root.resolve()
        info = self._detect_dir(root_resolved)
        if info is not None:
            return [info]

        def _visit(current: Path, depth: int) -> None:
            if depth > max_depth:
                return
            try:
                entries = sorted(current.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                return
            for entry in entries:
                if not entry.is_dir() or entry.name in _SKIP_DIRS or entry.name.startswith("."):
                    continue
                detected = self._detect_dir(entry)
                if detected is not None:
                    found.append(detected)
                else:
                    _visit(entry, depth + 1)

        _visit(root_resolved, 1)
        return found

    def scan(self) -> List[ModelInfo]:
        discovered: Dict[str, ModelInfo] = {}
        for root in self._search_roots:
            for info in self._walk(root):
                discovered[info.id] = info
        with self._lock:
            # Сохраняем ранее добавленные вручную пути, если они ещё существуют.
            for mid, info in self._models.items():
                if mid not in discovered and Path(info.path).is_dir():
                    discovered[mid] = info
            self._models = discovered
        return self.list_models()

    def register_path(self, raw_path: str) -> List[ModelInfo]:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = (self.repo_root / path).resolve()
        else:
            path = path.resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Каталог не найден: {path}")

        added = self._walk(path)
        if not added:
            raise ValueError(
                f"В каталоге {path} не найдено ни одной поддерживаемой модели "
                "(ожидается папка ruasr2 с manifest.json)."
            )
        with self._lock:
            if path not in self._search_roots:
                self._search_roots.append(path)
            for info in added:
                self._models[info.id] = info
        self._save_root(path)
        return added

    def list_models(self) -> List[ModelInfo]:
        with self._lock:
            return sorted(self._models.values(), key=lambda m: (m.engine != "ruasr2", m.name.lower()))

    def get_model(self, model_id: str) -> ModelInfo:
        with self._lock:
            info = self._models.get(model_id)
        if info is None:
            raise KeyError(f"Модель не найдена: {model_id}")
        return info

    def ensure_loaded(self, model_id: str) -> Tuple[ModelInfo, EngineAdapter, Any]:
        info = self.get_model(model_id)
        adapter = self._adapter_by_name[info.engine]
        with self._lock:
            if model_id in self._loaded_cache:
                return info, adapter, self._loaded_cache[model_id]
        # Загружаем вне короткого лока, но под тем же замком кэша, чтобы не грузить дубликат.
        with self._lock:
            if model_id not in self._loaded_cache:
                self._loaded_cache[model_id] = adapter.load_model(
                    Path(info.path)
                )
            return info, adapter, self._loaded_cache[model_id]

    def create_session(self, model_id: str) -> Tuple[ModelInfo, StreamingSession]:
        info, adapter, loaded = self.ensure_loaded(model_id)
        session = adapter.create_session(loaded)
        return info, session
