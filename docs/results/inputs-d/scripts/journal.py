"""Regenerate the input-feature study journal from completed scores and live training logs."""

import csv
import io
import json
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path("runs/inputsD")
PLAN = ("D", "feat_13_39", "feat_26_78", "feat_40_80", "feat_40_40", "wide512")
STAGES = {"context_ce": "CE", "calib_bn": "BN", "context_lfmmi": "LF-MMI",
          "compile": "Сборка", "eval": "Оценка"}
BATCHES = {"context_ce": 103, "context_lfmmi": 206}
WORDS, UTTS = 3410, 415
SCORES = "utterances wer cer sub del ins rtf params left right frontend pdfs".split()
SUMMARY = ["id", "ce_epochs", "lfmmi_epochs", "num_ceps", "delta_order", "input_dim", "width", "rank", "prefinal_dim", "blocks", *SCORES, "wer_gain_pp_vs_D", "cer_gain_pp_vs_D", "new_seconds"]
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
    specs = {}
    for key in PLAN:
        cfg_path = ROOT / "configs" / f"{key}.json"
        if key == "D" and not cfg_path.exists():
            cfg_path = Path("docs/results/epochs-2x2/configs/D.json")
        cfg = read(cfg_path) if cfg_path.exists() else {}
        ce = cfg.get("context_ce", {}).get("epochs", 10)
        lf = cfg.get("context_lfmmi", {}).get("epochs", 10)
        model = cfg.get("model", {})
        front = cfg.get("frontend", {})
        n = front.get("num_ceps")
        order = front.get("delta_order")
        dim = n * (order + 1) if n and order is not None else None
        specs[key] = dict(ce_epochs=ce, lfmmi_epochs=lf, num_ceps=n, delta_order=order,
                          input_dim=dim, width=model.get("width"), rank=model.get("rank"),
                          prefinal_dim=model.get("prefinal_dim"), blocks=model.get("num_blocks"))
        scorefile = ROOT / key / "score.json"
        complete = scorefile.is_file()
        cells = [key]
        for part in STAGES:
            name = f"{key}/{part}"
            if key == "D":
                cells.append("готово" if complete else "·")
                continue
            epochs = []
            if part in BATCHES:
                epochs = aggregate(key, part, warnings)
                metrics.extend(epochs)
            checked = complete or name in times
            marker = "✓" if checked else ("▶" if stage == name else "·")
            if epochs or (checked and part in BATCHES):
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
            row = dict(id=key, **specs[key],
                       new_seconds=round(sum(elapsed), 2) if elapsed else None)
            row.update({col: raw.get(col) for col in SCORES})
            if row["utterances"] != UTTS or abs(
                    (row["sub"] + row["del"] + row["ins"]) * 100 / WORDS - row["wer"]) > 0.00051:
                warnings.append(f"{key} — проверьте число записей и WER по сумме ошибок.")
            baseline = scores.get("D")
            row["wer_gain_pp_vs_D"] = row["cer_gain_pp_vs_D"] = None
            if baseline:
                row["wer_gain_pp_vs_D"] = round(
                    100 * sum(baseline[c] - row[c] for c in ("sub", "del", "ins")) / WORDS, 3)
                row["cer_gain_pp_vs_D"] = round(baseline["cer"] - row["cer"], 3)
            scores[key] = row

    if stage == "done" and len(scores) < len(PLAN):
        warnings.append("Нет результатов для части вариантов.")
    lines = ["# TDNN-F · Входные признаки и размеры сети при равных сроках обучения", "",
             f"**{title(stage)}.** Оценено {len(scores)} из {len(PLAN)}, включая исходную базу D.",
             f"Старт {state['start']} · Обновлено {state['updated']} · Версия {state['sha']}", ""]
    if state.get("error"):
        # Raw tracebacks can include machine-specific paths. They stay in local logs.
        part = re.search(r"[\w]+/(?:context_ce|context_lfmmi|calib_bn|compile|eval)", str(state["error"]))
        context = f" ({title(part.group())})" if part else ""
        lines += [f"**Ошибка{context}.** Подробности в журнале запуска.", ""]
    for warning in dict.fromkeys(warnings):
        lines += ["**Проверка** — " + warning, ""]
    lines += ["## Прохождение этапов", "",
              "| Опыт | CE | BN | LF-MMI | Сборка | Оценка |",
              "|---|---|---|---|---|---|", *progress, "",
              "✓ — готово, ▶ — в работе, · — ожидается. Указаны шаги обучения. "
              "D взят из предыдущего опыта. Для всех сетей — 10 эпох CE и 10 эпох LF-MMI.", "",
              "## Параметры", "",
              "| Опыт | MFCC / вход | Ширина | Ранг | Предвыход | Блоки | Параметры |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key in PLAN:
        spec = specs[key]
        feature = f"{spec['num_ceps']} / {spec['input_dim']}" if spec["input_dim"] else "—"
        cells = [key, feature, *(str(spec[c] or "—") for c in ("width", "rank", "prefinal_dim", "blocks")),
                 str(scores.get(key, {}).get("params", "—"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["",
              "## Проверка на общей выборке", "",
              "415 записей, 3 410 слов. Время в минутах и секундах суммирует только новые "
              "завершённые этапы. Прочерк означает отсутствие измерения.", "",
              "| Опыт | Эпохи CE / LF-MMI | WER, % | CER, % | Замены | Пропуски | Вставки | RTF | Время |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in PLAN:
        ce, lf = specs[key]["ce_epochs"], specs[key]["lfmmi_epochs"]
        r = scores.get(key, {})
        cells = [key, f"{ce} / {lf}", num(r.get("wer"), 3), num(r.get("cer"), 3),
                 *(str(r.get(c, "—")) for c in ("sub", "del", "ins")),
                 num(r.get("rtf")), duration(r.get("new_seconds"))]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Изменение ошибок, п. п.", "",
              "Положительное значение означает снижение ошибок относительно D. "
              "Разности WER получены из числа ошибок, CER — из округлённых значений.", "",
              "| Опыт | Δ WER | Δ CER |", "|---|---:|---:|"]
    for key in PLAN[1:]:
        row = scores.get(key, {})
        gains = [num(row.get(field), 3) for field in ("wer_gain_pp_vs_D", "cer_gain_pp_vs_D")]
        lines.append(f"| {key} | {gains[0]} | {gains[1]} |")
    lines += ["", "Один запуск на вариант. Для wide512 изменены одновременно ширина, ранг и предвыход. "
              "Dev используется для отбора, независимый тест не проводился.", "",
              "## Время новых этапов, мин:с", "",
              "| Опыт | CE | BN | LF-MMI | Сборка | Оценка |", "|---|---|---|---|---|---|"]
    for k in PLAN[1:]:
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
