"""Идентификаторы акустического фронтенда и допустимые размерности MFCC."""

from __future__ import annotations

import re

LEGACY_FRONTEND = "pcm16-16000-mfcc40-25ms-10ms-povey-v1"
ALLOWED_CEPS = (13, 26, 40)
ALLOWED_DELTAS = (0, 1, 2)
N_MELS = 40

_FRONTEND_RE = re.compile(
    r"^pcm16-16000-mfcc(13|26|40)-d([012])-25ms-10ms-povey-v1$"
)


def validate_frontend_dims(num_ceps: int, delta_order: int) -> tuple[int, int]:
    num_ceps = int(num_ceps)
    delta_order = int(delta_order)
    if num_ceps not in ALLOWED_CEPS:
        raise ValueError(f"num_ceps must be one of {ALLOWED_CEPS}, got {num_ceps}")
    if delta_order not in ALLOWED_DELTAS:
        raise ValueError(f"delta_order must be one of {ALLOWED_DELTAS}, got {delta_order}")
    return num_ceps, delta_order


def input_dim(num_ceps: int = 40, delta_order: int = 2) -> int:
    num_ceps, delta_order = validate_frontend_dims(num_ceps, delta_order)
    return num_ceps * (1 + delta_order)


def frontend_id(num_ceps: int = 40, delta_order: int = 2) -> str:
    num_ceps, delta_order = validate_frontend_dims(num_ceps, delta_order)
    if num_ceps == 40 and delta_order == 2:
        return LEGACY_FRONTEND
    return f"pcm16-16000-mfcc{num_ceps}-d{delta_order}-25ms-10ms-povey-v1"


def parse_frontend(name: str) -> tuple[int, int]:
    if name == LEGACY_FRONTEND:
        return 40, 2
    match = _FRONTEND_RE.fullmatch(str(name))
    if not match:
        raise ValueError(f"unsupported frontend {name!r}")
    return int(match.group(1)), int(match.group(2))


def is_supported_frontend(name: str) -> bool:
    try:
        parse_frontend(name)
        return True
    except ValueError:
        return False


def delta_desc(delta_order: int = 2) -> str:
    _, delta_order = validate_frontend_dims(40, delta_order)
    if delta_order == 0:
        return "input"
    delta1 = "Sum(Offset(Scale(-1, input), -1), Offset(input, 1))"
    if delta_order == 1:
        return f"Append(input, {delta1})"
    delta2 = "Sum(Offset(input, -2), Sum(Offset(input, 2), Scale(-2, input)))"
    return f"Append(input, {delta1}, {delta2})"
