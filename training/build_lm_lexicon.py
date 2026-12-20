"""Сборщик текстового корпуса, словаря произношений (75k) и биграммной LM (Этап 2).

Пример запуска:
    python -m training.build_lm_lexicon --train-kaldi-text D:\\asr_data\\corpus_250h\\train\\text --out-dir D:\\asr_data\\lm_ru_75k
"""

from __future__ import annotations

import argparse
import bz2
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

from ruasr2.g2p import g2p_variants, is_russian_word, normalize_text
from ruasr2.graph import bigram

TATOEBA_RU_URL = (
    "https://downloads.tatoeba.org/exports/per_language/rus/rus_sentences.tsv.bz2"
)
UD_TAIGA_URLS = (
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-train-a.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-train-b.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-train-c.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-train-d.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-train-e.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-dev.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/ru_taiga-ud-test.conllu",
)

_FORBIDDEN_CHARS = re.compile(r"[0-9A-Za-z]")
_VOWELS = set("аоуэыяюеёи")


def clean_sentence(raw: str) -> list[str] | None:
    """Очищает строку текста: только кириллица, без цифр и латиницы."""
    if not raw or _FORBIDDEN_CHARS.search(raw):
        return None
    tokens = normalize_text(raw)
    if not tokens:
        return None
    if not all(is_russian_word(tok) for tok in tokens):
        return None
    return tokens


def parse_stress_dict(path: Path | None) -> dict[str, int]:
    """Читает опциональный словарь ударений.

    Поддерживаемые форматы строк:
      1. ``слово 2`` — 0-based индекс ударной гласной;
      2. ``слово молок+о`` / ``слово молок'о`` / ``слово молоко\\u0301`` — маркер ударения.
    """
    if path is None:
        return {}
    stress: dict[str, int] = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0].lower()
        spec = parts[1].lower()
        if not is_russian_word(word):
            continue
        if spec.isdigit():
            stress[word] = int(spec)
            continue
        # Разбор маркеров '+', "'", combining acute '\u0301' до или после гласной.
        v_idx = -1
        found = None
        chars = list(spec)
        for i, ch in enumerate(chars):
            if ch in _VOWELS:
                v_idx += 1
                if i > 0 and chars[i - 1] in ("+", "'"):
                    found = v_idx
                    break
                if i + 1 < len(chars) and chars[i + 1] in ("+", "'", "\u0301"):
                    found = v_idx
                    break
        if found is not None:
            stress[word] = found
    return stress


def _download_cached(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[cache] Использую {dst}")
        return dst
    tmp = dst.with_name(dst.name + ".part")
    print(f"[download] {url} -> {dst}")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dst)
    return dst


def iter_tatoeba_sentences(cache_dir: Path):
    bz_path = _download_cached(TATOEBA_RU_URL, cache_dir / "rus_sentences.tsv.bz2")
    with bz2.open(bz_path, mode="rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                sent = clean_sentence(parts[2])
                if sent:
                    yield sent


def iter_ud_taiga_sentences(cache_dir: Path):
    for url in UD_TAIGA_URLS:
        fname = url.rsplit("/", 1)[-1]
        conllu = _download_cached(url, cache_dir / fname)
        with conllu.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("# text = "):
                    sent = clean_sentence(line[len("# text = ") :].strip())
                    if sent:
                        yield sent


def iter_kaldi_text(path: Path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                continue
            sent = clean_sentence(parts[1])
            if sent:
                yield sent


def iter_plain_text(path: Path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            sent = clean_sentence(line)
            if sent:
                yield sent


def build_lm_and_lexicon(args: argparse.Namespace) -> dict:
    if args.max_vocab < 1:
        raise ValueError("max_vocab must be >= 1")
    if args.max_variants < 1:
        raise ValueError("max_variants must be >= 1")
    if args.acoustic_text_repeat < 1:
        raise ValueError("acoustic_text_repeat must be >= 1")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "downloads"

    stress_map = parse_stress_dict(Path(args.stress_dict) if args.stress_dict else None)

    all_sentences: list[list[str]] = []
    source_stats: dict[str, int] = {}

    if args.train_kaldi_text:
        kaldi_sents = list(iter_kaldi_text(Path(args.train_kaldi_text)))
        source_stats["train_kaldi_unique"] = len(kaldi_sents)
        for _ in range(args.acoustic_text_repeat):
            all_sentences.extend(kaldi_sents)
        source_stats["train_kaldi_weighted"] = len(kaldi_sents) * args.acoustic_text_repeat

    for extra_path in args.extra_text or ():
        extra_sents = list(iter_plain_text(Path(extra_path)))
        source_stats[f"extra:{Path(extra_path).name}"] = len(extra_sents)
        all_sentences.extend(extra_sents)

    if not args.no_download:
        allowed_sources = {"tatoeba", "taiga"}
        sources = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
        unknown = sources - allowed_sources
        if unknown:
            raise ValueError(
                f"unknown LM sources: {sorted(unknown)}; expected subset of {sorted(allowed_sources)}"
            )
        if "tatoeba" in sources:
            tatoeba_sents = list(iter_tatoeba_sentences(cache_dir))
            source_stats["tatoeba"] = len(tatoeba_sents)
            all_sentences.extend(tatoeba_sents)
        if "taiga" in sources:
            taiga_sents = list(iter_ud_taiga_sentences(cache_dir))
            source_stats["ud_taiga"] = len(taiga_sents)
            all_sentences.extend(taiga_sents)

    if not all_sentences:
        raise ValueError("no valid Russian sentences collected from any source")

    word_freq: Counter = Counter()
    for sent in all_sentences:
        word_freq.update(sent)

    # Выбираем топ-max_vocab слов с валидными G2P-вариантами.
    sorted_words = sorted(word_freq, key=lambda w: (-word_freq[w], w))
    vocab_prons: dict[str, list[list[str]]] = {}
    for w in sorted_words:
        if len(vocab_prons) >= args.max_vocab:
            break
        variants = [
            seq
            for seq in g2p_variants(
                w, stress_vowel_idx=stress_map.get(w), max_variants=args.max_variants
            )
            if seq
        ]
        if variants:
            vocab_prons[w] = variants

    vocab_set = set(vocab_prons)
    kept_sentences = [s for s in all_sentences if all(w in vocab_set for w in s)]
    if not kept_sentences:
        kept_sentences = [[w for w in s if w in vocab_set] for s in all_sentences]
        kept_sentences = [s for s in kept_sentences if s]
    if not kept_sentences:
        raise ValueError("no in-vocabulary sentences remained after max_vocab filtering")

    # Оставляем в словаре только фактически используемые слова корпуса (без висячих записей).
    used_words = sorted({w for s in kept_sentences for w in s})

    lex_tmp = out_dir / "lexicon_variants.txt.tmp"
    total_variants = 0
    with lex_tmp.open("w", encoding="utf8", newline="\n") as f:
        for w in used_words:
            for seq in vocab_prons[w]:
                f.write(w + " " + " ".join(seq) + "\n")
                total_variants += 1
    os.replace(lex_tmp, out_dir / "lexicon_variants.txt")

    corpus_tmp = out_dir / "lm_corpus.txt.tmp"
    with corpus_tmp.open("w", encoding="utf8", newline="\n") as f:
        for s in kept_sentences:
            f.write(" ".join(s) + "\n")
    os.replace(corpus_tmp, out_dir / "lm_corpus.txt")

    arpa_tmp = out_dir / "lm.arpa.tmp"
    unigrams, explicit, _ = bigram(
        kept_sentences,
        arpa_tmp,
        min_bigram_count=args.min_bigram_count,
        discount=args.discount,
    )
    os.replace(arpa_tmp, out_dir / "lm.arpa")

    summary = {
        "sources": source_stats,
        "vocab_size": len(used_words),
        "lexicon_variants": total_variants,
        "sentences": len(kept_sentences),
        "unigrams": len(unigrams),
        "bigrams": sum(len(row) for row in explicit.values()),
        "min_bigram_count": args.min_bigram_count,
        "discount": args.discount,
        "stress_entries_loaded": len(stress_map),
    }
    sum_tmp = out_dir / "lm_summary.json.tmp"
    sum_tmp.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    os.replace(sum_tmp, out_dir / "lm_summary.json")
    print("Готово:", json.dumps(summary, ensure_ascii=False))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Сборка словаря с вариантами произношения и биграммной LM (Этап 2)"
    )
    p.add_argument(
        "--train-kaldi-text",
        default=None,
        help="Путь к файлу train/text в формате Kaldi (utt_id text)",
    )
    p.add_argument(
        "--acoustic-text-repeat",
        type=int,
        default=5,
        help="Кратность повтора транскрипций train в корпусе LM (по умолчанию 5)",
    )
    p.add_argument(
        "--extra-text",
        nargs="*",
        default=[],
        help="Дополнительные текстовые файлы (по одной фразе на строку)",
    )
    p.add_argument(
        "--stress-dict",
        default=None,
        help="Опциональный словарь ударений (формат 'слово индекс' или 'слово молок+о')",
    )
    p.add_argument("--out-dir", required=True, help="Выходной каталог LM и словаря")
    p.add_argument("--max-vocab", type=int, default=75000)
    p.add_argument("--max-variants", type=int, default=2)
    p.add_argument("--min-bigram-count", type=int, default=2)
    p.add_argument("--discount", type=float, default=0.75)
    p.add_argument(
        "--sources",
        default="tatoeba,taiga",
        help="Онлайн-источники через запятую (tatoeba,taiga)",
    )
    p.add_argument(
        "--no-download",
        action="store_true",
        help="Не скачивать онлайн-источники (собрать только из локальных файлов)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    build_lm_and_lexicon(parse_args(argv))


if __name__ == "__main__":
    main()
