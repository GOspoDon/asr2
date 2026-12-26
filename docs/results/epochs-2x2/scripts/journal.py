"""Regenerate the 2×2 study journal from completed scores and live training logs."""

import csv
import io
import json
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path("runs/epoch2x2")
# CE epochs, LF-MMI epochs, calibrated network source
PLAN = {"A": (1, 3, "A"), "B": (10, 3, "B"), "C": (1, 10, "A"), "D": (10, 10, "B")}
STAGES = {"context_ce": "CE", "calib_bn": "BN", "context_lfmmi": "LF-MMI",
          "compile": "Сборка", "eval": "Оценка"}
BATCHES = {"context_ce": 103, "context_lfmmi": 206}
WORDS, UTTS = 3410, 415
SCORES = "utterances wer cer sub del ins rtf params left right frontend pdfs".split()
SUMMARY = ["id", "ce_epochs", "lfmmi_epochs", "bn_source", *SCORES, "new_seconds"]
EPOCHS = ("id stage epoch steps expected_steps loss_main lfmmi xent grad_norm "
          "lr_start lr_end batch_seconds").split()


def write(name, data):
    target = ROOT / name
    temp = tempfile.NamedTemporaryFile(dir=ROOT, delete=False, mode="w",
                                      encoding="utf-8", newline="")
    try:
        with temp:
            temp.write(data)
        os.replace(temp.name, target)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def csv_text(rows, fields):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def aggregate(key, stage, warnings):
    path = ROOT / key / stage / "metrics.jsonl"
    if not path.is_file():
        return []
    # Resume appends records from the last checkpoint. Keep one record per step.
    steps = {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    warnings.append(f"{key} · {STAGES[stage]} — повреждённая строка метрик.")
                continue
            steps[int(record["step"])] = record
    epochs = defaultdict(list)
    for step in sorted(steps):
        epochs[steps[step]["epoch"]].append(steps[step])
    result = []
    for epoch, records in epochs.items():
        row = dict(id=key, stage=stage, epoch=epoch, steps=len(records),
                   expected_steps=BATCHES[stage], lr_start=records[0].get("lr"),
                   lr_end=records[-1].get("lr"),
                   batch_seconds=round(sum(r.get("sec", 0) for r in records), 3))
        for field in ("loss_main", "lfmmi", "xent", "grad_norm"):
            source = "loss_xent" if field == "xent" and stage == "context_ce" else field
            vals = [r[source] for r in records if r.get(source) is not None]
            row[field] = round(statistics.mean(vals), 6) if vals else None
        result.append(row)
    return result


def duration(value):
    if value is None:
        return "—"
    mins, secs = divmod(round(value), 60)
    return f"{mins}:{secs:02}"


def title(stage):
    label = {"done": "Завершено", "error": "Остановка из-за ошибки",
             "init": "Подготовка"}.get(stage)
    if label:
        return label
    key, _, part = stage.partition("/")
    return f"{key} · {STAGES[part]}" if key in PLAN and part in STAGES else "Подготовка"


def num(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}".replace(".", ",")


def render(state):
    stage = state["stage"]
    times = state.get("times", {})
    warnings, scores, progress, metrics = [], {}, [], []
    for key, (ce, lf, source) in PLAN.items():
        scorefile = ROOT / key / "score.json"
        complete = scorefile.is_file()
        cells = [key]
        for part in STAGES:
            name = f"{key}/{part}"
            if part in ("context_ce", "calib_bn") and key != source:
                cells.append(f"из {source}")
                continue
            epochs = []
            if part in BATCHES:
                epochs = aggregate(key, part, warnings)
                metrics.extend(epochs)
            checked = complete or name in times
            marker = "✓" if checked else ("▶" if stage == name else "·")
            if epochs:
                count = sum(e["steps"] for e in epochs)
                expected = BATCHES[part] * (ce if part == "context_ce" else lf)
                marker += f" {count}/{expected}"
                if checked and count != expected:
                    warnings.append(f"{key} · {STAGES[part]} — в журнале {count} из {expected} шагов.")
            cells.append(marker)
        progress.append("| " + " | ".join(cells) + " |")
        if complete:
            raw = read(scorefile)
            elapsed = [seconds for label, seconds in times.items()
                       if label.startswith(key + "/") and seconds is not None]
            row = dict(id=key, ce_epochs=ce, lfmmi_epochs=lf, bn_source=source,
                       new_seconds=round(sum(elapsed), 2) if elapsed else None)
            row.update({col: raw.get(col) for col in SCORES})
            if row["utterances"] != UTTS or abs(
                    (row["sub"] + row["del"] + row["ins"]) * 100 / WORDS - row["wer"]) > 0.00051:
                warnings.append(f"{key} — проверьте число записей и WER по сумме ошибок.")
            scores[key] = row

    if stage == "done" and len(scores) < len(PLAN):
        warnings.append("Нет результатов для части вариантов.")
    lines = ["# TDNN-F · Влияние длительности CE и LF-MMI", "",
             f"**{title(stage)}.** Оценено {len(scores)} из 4, включая исходную базу A.",
             f"Старт {state['start']} · Обновлено {state['updated']} · Версия {state['sha']}", ""]
    if state.get("error"):
        # Raw tracebacks can include machine-specific paths. They stay in local logs.
        part = re.search(r"[BCD]/(?:context_ce|context_lfmmi|calib_bn|compile|eval)", str(state["error"]))
        context = f" ({title(part.group())})" if part else ""
        lines += [f"**Ошибка{context}.** Подробности в журнале запуска.", ""]
    for warning in dict.fromkeys(warnings):
        lines += ["**Проверка** — " + warning, ""]
    lines += ["## Прохождение этапов", "",
              "| Опыт | CE | BN | LF-MMI | Сборка | Оценка |",
              "|---|---|---|---|---|---|", *progress, "",
              "✓ — готово, ▶ — в работе, · — ожидается. Указаны шаги обучения. "
              "A взят из первого скрининга. C и D используют веса после калибровки BN "
              "из A и B соответственно. LF-MMI начинается заново с расписанием на весь прогон.", "",
              "## Проверка на общей выборке", "",
              "415 записей, 3 410 слов. Время в минутах и секундах суммирует только новые "
              "завершённые этапы. Прочерк означает отсутствие измерения.", "",
              "| Опыт | Эпохи CE / LF-MMI | WER, % | CER, % | Замены | Пропуски | Вставки | RTF | Время |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, (ce, lf, _) in PLAN.items():
        r = scores.get(key, {})
        cells = [key, f"{ce} / {lf}", num(r.get("wer"), 3), num(r.get("cer"), 3),
                 *(str(r.get(c, "—")) for c in ("sub", "del", "ins")),
                 num(r.get("rtf")), duration(r.get("new_seconds"))]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Изменение ошибок, п. п.", "",
              "Положительное значение означает снижение ошибок. Последняя строка показывает, "
              "насколько сильнее эффект продления LF-MMI после длинного CE по сравнению с коротким.", "",
              "| Сравнение | Δ WER | Δ CER |", "|---|---:|---:|"]
    for label, keys in [("CE при 3 эпохах LF-MMI · A − B", "AB"),
                        ("CE при 10 эпохах LF-MMI · C − D", "CD"),
                        ("LF-MMI при 1 эпохе CE · A − C", "AC"),
                        ("LF-MMI при 10 эпохах CE · B − D", "BD"),
                        ("Взаимодействие · (B − D) − (A − C)", "BDCA")]:
        def delta(col):
            if not all(k in scores for k in keys):
                return "—"
            def rate(k):
                if col == "wer":
                    return 100 * sum(scores[k][v] for v in ("sub", "del", "ins")) / WORDS
                return scores[k][col]
            return num(sum(rate(k) * (-1)**i for i, k in enumerate(keys)), 3)
        lines.append(f"| {label} | {delta('wer')} | {delta('cer')} |")
    lines += ["", "Разности WER рассчитаны по числу ошибок, CER — по округлённым значениям. Одна попытка на вариант. "
              "У A не зафиксированы начальные веса. Сравнение режимов CE предварительное. "
              "Dev используется для отбора, независимый тест не проводился.", "",
              "## Время новых этапов, мин:с", "",
              "| Опыт | CE | BN | LF-MMI | Сборка | Оценка |", "|---|---|---|---|---|---|"]
    for k in "BCD":
        lines.append("| " + k + " | " + " | ".join(duration(times.get(f"{k}/{p}")) for p in STAGES) + " |")
    lines += ["", "## Обучение по эпохам", "",
              "Средние по уникальным шагам. При продолжении берётся последняя запись шага. "
              "Незавершённые эпохи видны по числу шагов. CE и LF-MMI используют разные критерии. "
              "Их снижение само по себе не доказывает улучшения WER.", "",
              "| Опыт | Этап | Эпоха | Шаги | loss_main | lfmmi | xent | grad_norm |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        cells = [m["id"], STAGES[m["stage"]], str(m["epoch"]), f"{m['steps']}/{m['expected_steps']}",
                 *(num(m[c]) for c in ("loss_main", "lfmmi", "xent", "grad_norm"))]
        lines.append("| " + " | ".join(cells) + " |")

    rows = list(scores.values())
    write("epoch_metrics.csv", csv_text(metrics, EPOCHS))
    write("summary.csv", csv_text(rows, SUMMARY))
    write("summary.json", json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write("JOURNAL.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    render(read(ROOT / "state.json"))
