"""Запись контрольного микрофонного dev-набора и тюнинг параметров декодера (Этап 7).

Подкоманды:
  1. ``record-dev-mic`` — интерактивная запись 30–40 контрольных фраз в ``data/dev_my_mic``;
  2. ``tune`` — перебор сетки ``lm_scale``, ``word_cost``, ``beam``, ``min_trailing_silence``
     на ``dev_*`` каталогах с сохранением лучшей конфигурации в ``model.json`` и пересчётом ``manifest.json``.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ruasr2 import Model
from ruasr2.decoder import Decoder
from ruasr2.evaluate import audio, corpus, edits
from ruasr2.g2p import is_russian_word, normalize_text
from ruasr2.graph import repack_graph
from ruasr2.package import FILES as BUNDLE_FILES, seal, validate

DEFAULT_MIC_PROMPTS: list[str] = [
    "привет проверь пожалуйста качество распознавания речи",
    "сегодня отличная погода для долгой прогулки по парку",
    "нужно подготовить подробный отчёт к завтрашнему совещанию",
    "открой новый документ и запиши основные тезисы проекта",
    "позвони коллеге и уточни время встречи после обеда",
    "программа работает локально на процессоре без облачных серверов",
    "молоко хлеб масло сыр и свежие яблоки на ужин",
    "на улице идёт сильный дождь и дует холодный ветер",
    "проверка тихих глухих согласных шумит шалаш щит и щётка",
    "расскажи коротко о главных результатах нашего эксперимента",
    "пожалуйста сохрани изменения и отправь ссылку команде",
    "вчера вечером мы обсуждали новую архитектуру системы",
    "скорость потокового вывода должна оставаться минимальной",
    "этот микрофон записывает голос без встроенного шумоподавления",
    "машина остановилась на светофоре возле старого вокзала",
    "следующий шаг включает проверку точности на контрольной выборке",
    "тишина в комнате помогает отличить слабые окончания слов",
    "запиши напоминание купить билеты на поезд в пятницу",
    "большой словарь позволяет уверенно диктовать редкие термины",
    "книга лежала на верхней полке рядом с настольной лампой",
    "берёза и сосна растут у самого берега тихого озера",
    "мы переключили ветку и запустили полный набор автотестов",
    "доброе утро надеюсь сегодня всё пройдёт спокойно и быстро",
    "попробуй произнести эту длинную фразу в обычном разговорном темпе",
    "не забудь выключить свет перед выходом из квартиры",
    "система автоматически разделяет фразы после короткой паузы",
    "чёрный кофе без сахара и стакан холодной воды",
    "переход на новую модель заметно снизил количество ошибок",
    "давайте сверим итоговые метрики по всем тестовым наборам",
    "спасибо за внимание на этом запись контрольных фраз завершена",
]


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"empty float grid: {raw!r}")
    return vals


def _release_model(model: Model | None) -> None:
    """Явно закрывает mmap-файлы (arcs/offsets/final), чтобы на Windows не было PermissionError."""
    if model is None:
        return
    if hasattr(model, "weights"):
        model.weights = None
    for attr in ("arcs", "offsets", "final"):
        arr = getattr(model, attr, None)
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if hasattr(model, attr):
            setattr(model, attr, None)
    gc.collect()


def record_dev_mic(
    out_dir: str | Path,
    prompts_path: str | Path | None = None,
    device: int | None = None,
    samplerate: int = 16000,
) -> Path:
    """Интерактивная запись контрольных фраз с микрофона в Kaldi-формат (16 кГц mono WAV)."""
    import sounddevice as sd

    if prompts_path is not None:
        prompts = [
            " ".join(normalize_text(line))
            for line in Path(prompts_path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        prompts = [p for p in prompts if p and all(is_russian_word(w) for w in p.split())]
    else:
        prompts = list(DEFAULT_MIC_PROMPTS)

    if not prompts:
        raise ValueError("empty prompts list")

    dst = Path(out_dir)
    wav_dir = dst / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    recorded: list[tuple[str, str, str]] = []
    print(f"Запись {len(prompts)} фраз в {dst} (16 кГц mono PCM16).")
    print("Нажмите Enter для старта записи, затем Enter для остановки; 's' — пропустить, 'q' — завершить.\n")

    for idx, text in enumerate(prompts, start=1):
        while True:
            cmd = input(f"[{idx}/{len(prompts)}] Фраза: «{text}»\n  Enter=запись, s=пропуск, q=выход > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                break

            chunks: list[np.ndarray] = []

            def _cb(indata, frames, timing, status):
                chunks.append(indata.copy())

            print("  ● Запись... (нажмите Enter для остановки)")
            with sd.InputStream(
                samplerate=samplerate,
                channels=1,
                dtype="int16",
                device=device,
                callback=_cb,
            ):
                input()

            if not chunks:
                print("  Пустая запись, попробуйте ещё раз.")
                continue
            pcm = np.concatenate(chunks, axis=0).reshape(-1)
            dur = len(pcm) / samplerate
            rms = float(np.sqrt(np.mean((pcm.astype(np.float64) / 32768.0) ** 2)))
            rms_db = 20.0 * np.log10(max(rms, 1e-12))
            print(f"  Записано {dur:.2f} с, RMS={rms_db:.1f} dBFS.")
            retry = input("  Сохранить? [Enter=да / r=перезаписать / s=пропустить] > ").strip().lower()
            if retry == "r":
                continue
            if retry == "s":
                break

            uid = f"my_mic_{idx:04d}"
            rel = f"wav/{uid}.wav"
            sf.write(dst / rel, pcm, samplerate, subtype="PCM_16")
            recorded.append((uid, text, rel))
            break
        if cmd == "q":
            break

    if not recorded:
        raise RuntimeError("ни одной фразы не записано")

    wav_tmp = dst / "wav.scp.tmp"
    txt_tmp = dst / "text.tmp"
    with (
        wav_tmp.open("w", encoding="utf8", newline="\n") as fw,
        txt_tmp.open("w", encoding="utf8", newline="\n") as ft,
    ):
        for uid, text, rel in recorded:
            fw.write(f"{uid} {rel}\n")
            ft.write(f"{uid} {text}\n")
    os.replace(wav_tmp, dst / "wav.scp")
    os.replace(txt_tmp, dst / "text")
    print(f"Сохранено {len(recorded)} записей в {dst}")
    return dst


def _decode_precomputed(
    model: Model,
    scores_list: list[tuple[str, str, np.ndarray, float]],
    acoustic_scale: float,
    beam: float,
    min_trailing_silence: float,
) -> dict:
    """Декодирует предвычисленные акустические логиты с заданными параметрами декодера."""
    orig_beam = model.cfg["beam"]
    model.cfg["beam"] = str(beam)
    factor = int(model.cfg["frame-subsampling-factor"])
    decoder = Decoder(model, False)

    total_words = 0
    total_chars = 0
    word_err = 0
    char_err = 0
    total_audio_sec = 0.0
    total_dec_sec = 0.0

    try:
        for _, ref, scores, dur in scores_list:
            t0 = time.perf_counter()
            decoder.reset()
            frames = 0
            done_parts: list[str] = []
            for row in scores * acoustic_scale:
                decoder.step(row)
                frames += 1
                if decoder.n:
                    best_i = decoder.scores[: decoder.n].argmin()
                    if (
                        min_trailing_silence > 0
                        and decoder.tails[best_i] * factor * 0.01 >= min_trailing_silence
                    ):
                        part = decoder.best(True)[0]
                        if part:
                            done_parts.append(part)
                        decoder.reset()
                        frames = 0
            tail = decoder.best(True)[0] if frames else ""
            if tail:
                done_parts.append(tail)
            hyp = " ".join(done_parts)
            total_dec_sec += time.perf_counter() - t0
            total_audio_sec += dur

            a = " ".join(ref.lower().replace("ё", "е").split())
            b = " ".join(hyp.lower().replace("ё", "е").split())
            word_err += edits(a.split(), b.split())[0]
            char_err += edits(a, b)[0]
            total_words += max(1, len(a.split()))
            total_chars += max(1, len(a))
    finally:
        model.cfg["beam"] = orig_beam

    return {
        "n": len(scores_list),
        "wer": round(100.0 * word_err / max(1, total_words), 3),
        "cer": round(100.0 * char_err / max(1, total_chars), 3),
        "decode_rtf": round(total_dec_sec / max(1e-6, total_audio_sec), 4),
    }


def _save_model_config_and_seal(model_dir: Path, updates: dict[str, str]) -> None:
    """Обновляет model.json и пересчитывает контрольные суммы в manifest.json."""
    manifest = validate(model_dir, full=True)
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf8"))
    meta["config"].update(updates)
    tmp = model_dir / "model.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf8")
    os.replace(tmp, model_dir / "model.json")

    extras = tuple(name for name in manifest["files"] if name not in BUNDLE_FILES)
    seal(model_dir, manifest["family"], manifest["phones"], extras)
    validate(model_dir, full=True)


def _unique_dev_key(path: Path, existing: dict) -> str:
    key = path.name
    if key not in existing:
        return key
    key = f"{path.parent.name}/{path.name}"
    if key not in existing:
        return key
    return str(path.resolve())


def tune_decoder(
    model_dir: str | Path,
    dev_dirs: list[str | Path],
    lm_scales: list[float],
    word_costs: list[float],
    beams: list[float],
    silences: list[float],
    lm_dir: str | Path | None = None,
    lm_text: str | Path | None = None,
    lexicon_path: str | Path | None = None,
    max_vocab: int = 75000,
    min_bigram_count: int = 2,
    apply_best: bool = True,
    out_report: str | Path | None = None,
) -> dict:
    """Подбирает лучшие гиперпараметры декодера на одном или нескольких dev-каталогах."""
    src_dir = Path(model_dir)
    if lm_dir is not None:
        lm_root = Path(lm_dir)
        if lm_text is None and (lm_root / "lm_corpus.txt").is_file():
            lm_text = lm_root / "lm_corpus.txt"
        if lexicon_path is None and (lm_root / "lexicon_variants.txt").is_file():
            lexicon_path = lm_root / "lexicon_variants.txt"

    base_model: Model | None = Model(src_dir)
    family = base_model.manifest["family"]

    # 1. Один раз предвычисляем акустические логиты по всем dev-наборам.
    dev_scores: dict[str, list[tuple[str, str, np.ndarray, float]]] = {}
    for d in dev_dirs:
        dp = Path(d)
        dev_key = _unique_dev_key(dp, dev_scores)
        entries = []
        skipped_short = 0
        for uid, ref, wav_path in corpus(dp):
            pcm = audio(wav_path)
            if len(pcm) < 400:
                skipped_short += 1
                continue
            sc = base_model.acoustic_scores(pcm)
            entries.append((uid, ref, sc, len(pcm) / 16000.0))
        if not entries:
            _release_model(base_model)
            raise ValueError(f"no valid audio >= 400 samples in {dp}")
        dev_scores[dev_key] = entries
        msg = f"[tune] Предвычислено {len(entries)} записей для {dev_key}"
        if skipped_short:
            msg += f" (пропущено коротких: {skipped_short})"
        print(msg)

    use_repack = (
        lm_text is not None
        and family in ("monophone-tdnnf", "context-tdnnf")
    )
    if use_repack:
        # Освобождаем mmap базовой модели сразу, чтобы на Windows не блокировать repack.
        _release_model(base_model)
        base_model = None
        effective_word_costs = list(word_costs)
    else:
        if any(abs(wc) > 1e-9 for wc in word_costs):
            print(
                "[tune] ВНИМАНИЕ: --lm-text/--lm-dir не задан (или модель chain-context); "
                "подбирается только acoustic-scale = 1/lm_scale поверх текущего WFST."
            )
        effective_word_costs = [0.0]

    trials: list[dict] = []
    best_trial: dict | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="ruasr2_tune_") as tmp_root:
            tmp_dir = Path(tmp_root)
            for lm_scale, word_cost in itertools.product(lm_scales, effective_word_costs):
                eval_model: Model | None = None
                try:
                    if use_repack:
                        cand_dir = tmp_dir / f"lm_{lm_scale}_wc_{word_cost}"
                        repack_graph(
                            model_dir=src_dir,
                            out_dir=cand_dir,
                            lm_text=lm_text,
                            lexicon_path=lexicon_path,
                            max_vocab=max_vocab,
                            min_bigram_count=min_bigram_count,
                            decoder={
                                "lm_scale": lm_scale,
                                "word_cost": word_cost,
                                "beam": max(beams),
                            },
                        )
                        eval_model = Model(cand_dir)
                        ac_scale = 1.0
                    else:
                        eval_model = base_model
                        ac_scale = 1.0 / max(lm_scale, 1e-6)

                    assert eval_model is not None
                    for beam, silence in itertools.product(beams, silences):
                        per_dev = {}
                        weighted_wer = 0.0
                        total_n = 0
                        for name, sc_list in dev_scores.items():
                            m = _decode_precomputed(
                                eval_model,
                                sc_list,
                                acoustic_scale=ac_scale,
                                beam=beam,
                                min_trailing_silence=silence,
                            )
                            per_dev[name] = m
                            weighted_wer += m["wer"] * m["n"]
                            total_n += m["n"]
                        mean_wer = round(weighted_wer / max(1, total_n), 3)
                        trial = {
                            "lm_scale": lm_scale,
                            "word_cost": word_cost,
                            "acoustic_scale": round(ac_scale, 5),
                            "beam": beam,
                            "min_trailing_silence": silence,
                            "mean_wer": mean_wer,
                            "per_dev": per_dev,
                        }
                        trials.append(trial)
                        print(
                            f"  lm_scale={lm_scale} word_cost={word_cost} beam={beam} "
                            f"silence={silence} -> mean_wer={mean_wer:.3f}%"
                        )
                        if best_trial is None or mean_wer < best_trial["mean_wer"]:
                            best_trial = trial
                finally:
                    if use_repack and eval_model is not None:
                        _release_model(eval_model)
                        eval_model = None
    finally:
        # Обязательно закрываем mmap до применения изменений в src_dir (Windows).
        _release_model(base_model)
        base_model = None

    assert best_trial is not None
    print(f"[tune] Лучшая конфигурация: {json.dumps(best_trial, ensure_ascii=False)}")

    if apply_best:
        if use_repack:
            repack_graph(
                model_dir=src_dir,
                out_dir=src_dir,
                lm_text=lm_text,
                lexicon_path=lexicon_path,
                max_vocab=max_vocab,
                min_bigram_count=min_bigram_count,
                decoder={
                    "lm_scale": best_trial["lm_scale"],
                    "word_cost": best_trial["word_cost"],
                    "beam": best_trial["beam"],
                    "min_trailing_silence": best_trial["min_trailing_silence"],
                },
            )
        else:
            _save_model_config_and_seal(
                src_dir,
                {
                    "acoustic-scale": str(best_trial["acoustic_scale"]),
                    "beam": str(best_trial["beam"]),
                    "endpoint.rule3.min-trailing-silence": str(
                        best_trial["min_trailing_silence"]
                    ),
                },
            )
        print(f"[tune] Лучшие параметры применены к {src_dir} и manifest.json пересчитан.")

    report = {
        "model": str(src_dir),
        "applied": apply_best,
        "used_repack": use_repack,
        "best": best_trial,
        "trials": trials,
    }
    if out_report is not None:
        rp = Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_name(rp.name + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(tmp, rp)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Запись dev_my_mic и тюнинг декодера ruasr2 (Этап 7)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record-dev-mic", help="Записать 30–40 контрольных фраз с микрофона")
    rec.add_argument("--out-dir", default="data/dev_my_mic")
    rec.add_argument("--prompts", default=None, help="Файл с фразами (по одной на строку)")
    rec.add_argument("--device", type=int, default=None, help="ID аудиоустройства sounddevice")

    t = sub.add_parser("tune", help="Подобрать параметры декодера на dev-выборках")
    t.add_argument("--model", required=True, help="Путь к комплекту модели ruasr2")
    t.add_argument("--dev-dirs", nargs="+", required=True, help="Один или несколько Kaldi dev-каталогов")
    t.add_argument("--lm-scales", default="0.8,1.2,1.6,2.0")
    t.add_argument("--word-costs", default="0.0,0.5,1.0,1.5")
    t.add_argument("--beams", default="10,12,14")
    t.add_argument("--silences", default="0.8,1.0,1.2")
    t.add_argument("--lm-dir", default=None, help="Каталог LM Этапа 2 (lm_corpus.txt + lexicon_variants.txt)")
    t.add_argument("--lm-text", default=None, help="Явный путь к lm_corpus.txt для точной переупаковки WFST")
    t.add_argument("--lexicon", default=None, help="Явный путь к lexicon_variants.txt")
    t.add_argument("--max-vocab", type=int, default=75000)
    t.add_argument("--min-bigram-count", type=int, default=2)
    t.add_argument("--dry-run", action="store_true", help="Только оценка без обновления model.json")
    t.add_argument("--out-report", default=None, help="Сохранить JSON-отчёт всех прогонов")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.cmd == "record-dev-mic":
        record_dev_mic(args.out_dir, prompts_path=args.prompts, device=args.device)
        return
    tune_decoder(
        model_dir=args.model,
        dev_dirs=args.dev_dirs,
        lm_scales=_parse_float_list(args.lm_scales),
        word_costs=_parse_float_list(args.word_costs),
        beams=_parse_float_list(args.beams),
        silences=_parse_float_list(args.silences),
        lm_dir=args.lm_dir,
        lm_text=args.lm_text,
        lexicon_path=args.lexicon,
        max_vocab=args.max_vocab,
        min_bigram_count=args.min_bigram_count,
        apply_best=not args.dry_run,
        out_report=args.out_report,
    )


if __name__ == "__main__":
    main()
