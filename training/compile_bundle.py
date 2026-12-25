"""Сборка финального комплекта модели ruasr2 (Этап 6).

Объединяет чекпоинт Этапа 5 (``context_final.pt`` или ``mono_final.pt``),
дерево трифонов ``tree.json`` Этапа 4 и текстовый корпус / словарь Этапа 2
в боевую папку ``models/<name>``, проходящую ``ruasr2.package.validate(dir, full=True)``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from ruasr2.context import pdf_parents
from ruasr2.g2p import SIL, g2p_variants, is_russian_word, normalize_text
from ruasr2.graph import compile_word_graph
from ruasr2.package import seal, validate
from training.torch_tdnnf import ChainTdnnfNet, export_to_ruasr2
from training.train_pipeline import load_checkpoint


def _atomic_swap_dir(stage_dir: Path, dst: Path) -> None:
    """Атомарно заменяет каталог dst готовым staging-каталогом без мусорных файлов."""
    if not dst.exists():
        os.replace(stage_dir, dst)
        return
    backup = Path(
        tempfile.mkdtemp(dir=dst.parent, prefix=f".{dst.name}_bak_")
    )
    # Освобождаем имя backup, чтобы переименовать в него dst.
    backup.rmdir()
    os.replace(dst, backup)
    try:
        os.replace(stage_dir, dst)
    except Exception:
        if not dst.exists() and backup.exists():
            os.replace(backup, dst)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def compile_bundle(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    lm_dir: str | Path | None = None,
    tree_path: str | Path | None = None,
    lm_text_path: str | Path | None = None,
    lexicon_path: str | Path | None = None,
    max_vocab: int = 75000,
    min_bigram_count: int = 2,
    discount: float = 0.75,
    max_variants: int = 2,
    decoder: dict | None = None,
) -> dict:
    """Атомарно собирает боевой комплект ruasr2 и проверяет validate(full=True)."""
    ckpt = load_checkpoint(Path(checkpoint_path), map_location="cpu")
    phones: list[str] = ckpt["phones"]
    num_pdfs = int(ckpt["num_pdfs"])
    phone_to_id = {p: i for i, p in enumerate(phones)}

    tree = None
    family = "monophone-tdnnf"
    if tree_path is not None:
        tree = json.loads(Path(tree_path).read_text(encoding="utf8"))
        parents = pdf_parents(tree)
        if len(parents) != num_pdfs:
            raise ValueError(
                f"tree pdf_count ({len(parents)}) != checkpoint num_pdfs ({num_pdfs})"
            )
        family = "context-tdnnf"
    else:
        if len(phones) != num_pdfs:
            raise ValueError(
                f"monophone count ({len(phones)}) != checkpoint num_pdfs ({num_pdfs}); "
                "specify --tree for context-tdnnf models"
            )

    if lm_dir is not None:
        lm_root = Path(lm_dir)
        if lm_text_path is None:
            lm_text_path = lm_root / "lm_corpus.txt"
        if lexicon_path is None and (lm_root / "lexicon_variants.txt").is_file():
            lexicon_path = lm_root / "lexicon_variants.txt"
    if lm_text_path is None:
        raise ValueError("either --lm-dir or --lm-text must be provided")
    if max_vocab < 1:
        raise ValueError("max_vocab must be >= 1")

    dec = {
        "beam": float((decoder or {}).get("beam", 12.0)),
        "max_active": int((decoder or {}).get("max_active", 3500)),
        "lm_scale": float((decoder or {}).get("lm_scale", 1.2)),
        "word_cost": float((decoder or {}).get("word_cost", 0.5)),
        "min_trailing_silence": float((decoder or {}).get("min_trailing_silence", 1.0)),
    }
    if not (
        math.isfinite(dec["beam"])
        and dec["beam"] > 0
        and dec["max_active"] > 0
        and math.isfinite(dec["lm_scale"])
        and dec["lm_scale"] > 0
        and math.isfinite(dec["word_cost"])
        and math.isfinite(dec["min_trailing_silence"])
        and dec["min_trailing_silence"] >= 0
    ):
        raise ValueError("invalid decoder parameters")

    custom: dict[str, list[list[str]]] = defaultdict(list)
    if lexicon_path is not None and Path(lexicon_path).is_file():
        for line in Path(lexicon_path).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            word, *ph = line.lower().split()
            if not ph or SIL in ph:
                continue
            if all(p in phone_to_id for p in ph) and ph not in custom[word]:
                custom[word].append(ph)

    word_prons: dict[str, list[list[str]]] = {}

    def _resolve_prons(w: str) -> list[list[str]]:
        if w in word_prons:
            return word_prons[w]
        prons = custom.get(w)
        if not prons and is_russian_word(w):
            prons = [
                seq
                for seq in g2p_variants(w, max_variants=max_variants)
                if seq and all(p in phone_to_id for p in seq)
            ]
        word_prons[w] = prons or []
        return word_prons[w]

    raw_sentences: list[list[str]] = []
    word_counts: Counter = Counter()
    with Path(lm_text_path).open(encoding="utf-8-sig") as f:
        for line in f:
            toks = normalize_text(line)
            if not toks:
                continue
            raw_sentences.append(toks)
            for w in toks:
                if _resolve_prons(w):
                    word_counts[w] += 1

    if not word_counts:
        raise ValueError(f"no valid in-alphabet Russian words found in {lm_text_path}")

    sorted_words = sorted(word_counts, key=lambda w: (-word_counts[w], w))
    vocab = set(sorted_words[:max_vocab])
    sentences = [s for s in raw_sentences if all(w in vocab for w in s)]
    if not sentences:
        sentences = [[w for w in s if w in vocab] for s in raw_sentences]
        sentences = [s for s in sentences if s]
    if not sentences:
        raise ValueError("no sentences left after vocab filtering")

    used_words = sorted({w for s in sentences for w in s})
    lex_ids = {
        w: [[phone_to_id[p] for p in seq] for seq in word_prons[w]]
        for w in used_words
    }

    model = ChainTdnnfNet(num_pdfs, profile=ckpt["profile"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dst = Path(out_dir).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(dir=dst.parent, prefix=".bundle_stage_"))
    try:
        export_to_ruasr2(model, stage_dir, decoder=dec)
        graph_stats = compile_word_graph(
            stage_dir,
            phones,
            lex_ids,
            sentences,
            dec,
            tree=tree,
            min_bigram_count=min_bigram_count,
            discount=discount,
        )
        extras = ("lexicon.txt", "lm.arpa")
        if tree is not None:
            (stage_dir / "tree.json").write_text(json.dumps(tree), encoding="utf8")
            extras += ("tree.json",)
        from ruasr2.frontend import frontend_id

        profile = ckpt.get("profile") or {}
        seal(
            stage_dir,
            family,
            ["<eps>"] + phones,
            extras,
            frontend=frontend_id(
                profile.get("num_ceps", 40), profile.get("delta_order", 2)
            ),
        )
        validate(stage_dir, full=True)
        _atomic_swap_dir(stage_dir, dst)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    manifest = validate(dst, full=True)
    result = {
        "out_dir": str(dst),
        "family": manifest["family"],
        "pdfs": manifest["pdfs"],
        "params": model.export_param_count(),
        "sentences": len(sentences),
        **graph_stats,
    }
    print("Готово:", json.dumps(result, ensure_ascii=False))
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Сборка финального комплекта модели ruasr2 (Этап 6)"
    )
    p.add_argument("--checkpoint", required=True, help="Путь к .pt чекпоинту Этапа 5")
    p.add_argument("--tree", default=None, help="Путь к tree.json Этапа 4 (для context-tdnnf)")
    p.add_argument("--lm-dir", default=None, help="Каталог LM Этапа 2 (lm_corpus.txt + lexicon_variants.txt)")
    p.add_argument("--lm-text", default=None, help="Явный путь к lm_corpus.txt (перекрывает --lm-dir)")
    p.add_argument("--lexicon", default=None, help="Явный путь к lexicon_variants.txt")
    p.add_argument("--out", required=True, help="Целевая папка модели (например, models/ruasr2_custom_250h)")
    p.add_argument("--max-vocab", type=int, default=75000)
    p.add_argument("--min-bigram-count", type=int, default=2)
    p.add_argument("--discount", type=float, default=0.75)
    p.add_argument("--max-variants", type=int, default=2)
    p.add_argument("--beam", type=float, default=12.0)
    p.add_argument("--max-active", type=int, default=3500)
    p.add_argument("--lm-scale", type=float, default=1.2)
    p.add_argument("--word-cost", type=float, default=0.5)
    p.add_argument("--min-trailing-silence", type=float, default=1.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    compile_bundle(
        checkpoint_path=args.checkpoint,
        out_dir=args.out,
        lm_dir=args.lm_dir,
        tree_path=args.tree,
        lm_text_path=args.lm_text,
        lexicon_path=args.lexicon,
        max_vocab=args.max_vocab,
        min_bigram_count=args.min_bigram_count,
        discount=args.discount,
        max_variants=args.max_variants,
        decoder={
            "beam": args.beam,
            "max_active": args.max_active,
            "lm_scale": args.lm_scale,
            "word_cost": args.word_cost,
            "min_trailing_silence": args.min_trailing_silence,
        },
    )


if __name__ == "__main__":
    main()
