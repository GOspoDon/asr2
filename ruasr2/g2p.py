from __future__ import annotations

import re

# ----------------------------------------------------------------------------- нормализация
_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_RU_WORD = re.compile(r"^[а-яё]+$")


def normalize_text(text: str) -> list[str]:
    """Нижний регистр, удаление пунктуации -> список токенов. Дефис разделяет слова."""
    t = text.lower().replace("-", " ").replace("—", " ").replace("–", " ")
    t = _PUNCT.sub(" ", t)
    return t.split()


def is_russian_word(tok: str) -> bool:
    return bool(_RU_WORD.match(tok))


_PAIRED = {
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "з": "z",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "ф": "f",
    "х": "h",
}
_ALWAYS_HARD = {"ж": "zh", "ш": "sh", "ц": "ts"}
_ALWAYS_SOFT = {"ч": "ch", "щ": "sch", "й": "j"}
_VOWEL_LETTERS = set("аоуэыяюеёи")
_HARD_VOWEL = {"а": "a", "о": "o", "у": "u", "э": "e", "ы": "y"}
_IOT_VOWEL = {"я": "a", "ю": "u", "е": "e", "ё": "o"}

_VOICED_TO_VL = {"b": "p", "v": "f", "g": "k", "d": "t", "zh": "sh", "z": "s"}
_VL_TO_VOICED = {v: k for k, v in _VOICED_TO_VL.items()}
_VOICED_TRIGGER = {"b", "g", "d", "zh", "z"}  # «в» и сонорные не озвончают
_VOICELESS_TRIGGER = {"p", "f", "k", "t", "sh", "s", "ts", "ch", "h", "sch"}

SIL = "sil"


_SPECIAL = {
    "что": "што",
    "чтобы": "штобы",
    "чего": "чево",
    "кого": "ково",
    "того": "тово",
    "его": "ево",
    "этого": "этово",
    "всего": "всево",
    "него": "нево",
    "конечно": "конешно",
    "скучно": "скушно",
    "сегодня": "севодня",
    "здравствуйте": "здраствуйте",
    "здравствуй": "здраствуй",
    "солнце": "сонце",
    "сердце": "сэрце",
}
_G_EXCEPTIONS = {"много", "немного", "строго", "дорого", "убого", "лого", "недорого"}
_CLUSTER_RULES = [
    ("стн", "сн"),
    ("здн", "зн"),
    ("стл", "сл"),
    ("вств", "ств"),
    ("сч", "щ"),
    ("зч", "щ"),
]


def _respell(word: str) -> str:
    if word in _SPECIAL:
        return _SPECIAL[word]
    w = word
    if w.endswith("ться"):
        w = w[:-4] + "ца"
    elif w.endswith("тся"):
        w = w[:-3] + "ца"
    if len(w) >= 5 and w.endswith(("ого", "его")) and w not in _G_EXCEPTIONS:
        w = w[:-2] + "во"
    for a, b in _CLUSTER_RULES:
        w = w.replace(a, b)
    return w


def g2p_word(word: str) -> list[str] | None:
    """Слово (нижний регистр, кириллица) -> список фонем. None, если есть неподдерживаемые символы."""
    if not is_russian_word(word):
        return None
    w = _respell(word)
    items: list[list] = []  # [kind('C'|'V'), base, soft]
    prev = ""
    for ch in w:
        if ch in _HARD_VOWEL:
            items.append(["V", _HARD_VOWEL[ch], False])
        elif ch in _IOT_VOWEL:
            if prev == "" or prev in _VOWEL_LETTERS or prev in "ъь":
                items.append(["C", "j", True])  # йотация
            elif prev in _PAIRED:
                items[-1][2] = True  # смягчаем предыдущий согласный
            items.append(["V", _IOT_VOWEL[ch], False])
        elif ch == "и":
            if prev in ("ж", "ш", "ц"):
                items.append(["V", "y", False])
            else:
                if prev in _PAIRED:
                    items[-1][2] = True
                items.append(["V", "i", False])
        elif ch == "ь":
            if prev in _PAIRED:
                items[-1][2] = True
        elif ch == "ъ":
            pass
        elif ch in _PAIRED:
            items.append(["C", _PAIRED[ch], False])
        elif ch in _ALWAYS_HARD:
            items.append(["C", _ALWAYS_HARD[ch], False])
        elif ch in _ALWAYS_SOFT:
            items.append(["C", _ALWAYS_SOFT[ch], True])
        else:
            return None
        prev = ch

    # ассимиляция по глухости/звонкости справа налево + оглушение на конце слова
    for i in range(len(items) - 1, -1, -1):
        kind, base, soft = items[i]
        if kind != "C":
            continue
        nxt = items[i + 1] if i + 1 < len(items) else None
        if base in _VOICED_TO_VL and (
            nxt is None or (nxt[0] == "C" and nxt[1] in _VOICELESS_TRIGGER)
        ):
            items[i][1] = _VOICED_TO_VL[base]
        elif (
            base in _VL_TO_VOICED
            and nxt is not None
            and nxt[0] == "C"
            and nxt[1] in _VOICED_TRIGGER
        ):
            items[i][1] = _VL_TO_VOICED[base]

    out: list[str] = []
    paired_bases = set(_PAIRED.values())
    for kind, base, soft in items:
        out.append(
            base + "j" if (kind == "C" and soft and base in paired_bases) else base
        )
    return out
