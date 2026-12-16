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


def _g2p_items(word: str) -> list[list] | None:
    """Внутреннее представление фонем слова: [kind('C'|'V'), base, soft, source_char]."""
    if not is_russian_word(word):
        return None
    w = _respell(word)
    items: list[list] = []  # [kind('C'|'V'), base, soft, ch]
    prev = ""
    for ch in w:
        if ch in _HARD_VOWEL:
            items.append(["V", _HARD_VOWEL[ch], False, ch])
        elif ch in _IOT_VOWEL:
            if prev == "" or prev in _VOWEL_LETTERS or prev in "ъь":
                items.append(["C", "j", True, ch])  # йотация
            elif prev in _PAIRED:
                items[-1][2] = True  # смягчаем предыдущий согласный
            items.append(["V", _IOT_VOWEL[ch], False, ch])
        elif ch == "и":
            if prev in ("ж", "ш", "ц"):
                items.append(["V", "y", False, ch])
            else:
                if prev in _PAIRED:
                    items[-1][2] = True
                items.append(["V", "i", False, ch])
        elif ch == "ь":
            if prev in _PAIRED:
                items[-1][2] = True
        elif ch == "ъ":
            pass
        elif ch in _PAIRED:
            items.append(["C", _PAIRED[ch], False, ch])
        elif ch in _ALWAYS_HARD:
            items.append(["C", _ALWAYS_HARD[ch], False, ch])
        elif ch in _ALWAYS_SOFT:
            items.append(["C", _ALWAYS_SOFT[ch], True, ch])
        else:
            return None
        prev = ch

    # ассимиляция по глухости/звонкости справа налево + оглушение на конце слова
    for i in range(len(items) - 1, -1, -1):
        kind, base, soft, _ = items[i]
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

    return items


def _items_to_phones(items: list[list]) -> list[str]:
    out: list[str] = []
    paired_bases = set(_PAIRED.values())
    for kind, base, soft, _ in items:
        out.append(
            base + "j" if (kind == "C" and soft and base in paired_bases) else base
        )
    return out


def g2p_word(word: str) -> list[str] | None:
    """Слово (нижний регистр, кириллица) -> список фонем. None, если есть неподдерживаемые символы."""
    items = _g2p_items(word)
    if items is None:
        return None
    return _items_to_phones(items)


def g2p_variants(
    word: str,
    stress_vowel_idx: int | None = None,
    max_variants: int = 2,
) -> list[list[str]]:
    """Генерирует варианты произношения слова в рамках тех же 43 фонем.

    При известном ударении (передан ``stress_vowel_idx`` или в слове есть буква «ё»)
    строит редуцированный вариант (безударное ``о -> a``, безударное ``е`` после
    мягкого согласного -> ``i``) и канонический вариант. При неизвестном ударении
    для слов с 2+ гласными и буквой «о» допускает второй вариант с аканьем.
    """
    if max_variants < 1:
        return []
    items = _g2p_items(word)
    if items is None:
        return []

    canonical = _items_to_phones(items)
    if not canonical:
        return []
    if max_variants == 1 and stress_vowel_idx is None and "ё" not in word:
        return [canonical]

    vowel_positions = [idx for idx, it in enumerate(items) if it[0] == "V"]
    if not vowel_positions:
        return [canonical]

    # Определяем позицию ударной гласной: явный индекс имеет приоритет, иначе последняя «ё».
    resolved_stress: int | None = None
    if stress_vowel_idx is not None and 0 <= stress_vowel_idx < len(vowel_positions):
        resolved_stress = stress_vowel_idx
    else:
        for v_idx, item_idx in enumerate(vowel_positions):
            if items[item_idx][3] == "ё":
                resolved_stress = v_idx

    if resolved_stress is not None:
        reduced_items = [list(it) for it in items]
        for v_idx, item_idx in enumerate(vowel_positions):
            if v_idx == resolved_stress:
                continue
            _, base, _, ch = reduced_items[item_idx]
            if ch == "о" and base == "o":
                reduced_items[item_idx][1] = "a"
            elif ch == "е" and base == "e" and item_idx > 0:
                prev_item = reduced_items[item_idx - 1]
                if prev_item[0] == "C" and prev_item[2]:
                    reduced_items[item_idx][1] = "i"
        reduced = _items_to_phones(reduced_items)
        variants = [reduced]
        if canonical != reduced:
            variants.append(canonical)
        return variants[:max_variants]

    # Неизвестное ударение: допускаем второй вариант с аканьем для слов с «о» и 2+ гласными.
    variants = [canonical]
    if len(vowel_positions) >= 2:
        o_v_positions = [
            item_idx for item_idx in vowel_positions if items[item_idx][1] == "o"
        ]
        if o_v_positions:
            reduced_items = [list(it) for it in items]
            all_o = len(o_v_positions) == len(vowel_positions)
            # Если все гласные в слове — «о», последнюю «о» оставляем ударной,
            # иначе редуцируем все «о» в «a».
            to_reduce = o_v_positions[:-1] if all_o else o_v_positions
            for item_idx in to_reduce:
                reduced_items[item_idx][1] = "a"
            reduced = _items_to_phones(reduced_items)
            if reduced != canonical:
                variants.append(reduced)

    return variants[:max_variants]
