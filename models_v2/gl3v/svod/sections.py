"""Разделы сводки Ж-313 п. 14: «Окончательно закрыто», «Процессы», «Чем заняты кодеры»."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .data import DASH, FINISHED

PROC_HEAD = "## Процессы"
LEAD = re.compile(r"^### (Р3-[\w-]+) — (.+)$")
WAVE = re.compile(r"^## Волна ")
PROCS = re.compile(r"Процессов(?: ≤)? (\d+)")  # «Процессов 1.» или «Процессов ≤ 3.» в любом месте строки листа
TICKS = re.compile(r"`([^`\s]+)`")
SNAP = re.compile(r"^Снимок файла заданий: волна «(.+)», sha256 ([0-9a-f]{64})$", re.M)
K3_REL = "docs/zadaniya/2026-11-27_gl3v_k3.md"


def _row(cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def _main_out(block: list) -> str | None:
    """Главный выход листа: строка «Владение», иначе «Пишешь только …»; первый путь без «*» и не каталог, docs/otchety — вперёд."""
    for key in ("Владение", "Пишешь только"):
        for ln in block:
            if ln.lstrip("- ").startswith(key) or (key == "Пишешь только" and key in ln):
                cand = [t for t in TICKS.findall(ln) if "/" in t and "*" not in t and not t.endswith("/")]
                cand.sort(key=lambda t: not t.startswith("docs/otchety"))
                if cand:
                    return cand[0]
    return None


def closed(lines: list, freezes: list) -> list:
    """Модели и горизонты со статусом завершения (манифест заморозки по толкованию (28)); манифесты кода — отдельной строкой."""
    done = [l for l in lines if l.status in FINISHED]
    out = ["## Окончательно закрыто", ""]
    if done:
        out += [_row(("Модель", "Горизонт", "Статус", "Манифест")), "|---|---|---|---|"]
        out += [_row((l.model, f"h={l.h}", l.status, f"`{l.evidence}`")) for l in done]
    else:
        out.append("Ни одна ячейка не закрыта: статусов «горизонт завершён» и «модель завершена» с манифестом заморозки нет (толкование (28): манифест, "
                   "отчёт о проверке упрощения, независимая проверка). "
                   "Статус «горизонт завершён, цель …» в таблице М17 и в `COVERAGE/STATUSY.csv` — технический: циклы исчерпаны, простота проверена; он не означает окончательного закрытия "
                   "(до «горизонт окончательно принят» не хватает отложенной проверки); противоречия с этой строкой нет — это разные уровни статуса.")
    out += ["", ("Манифесты заморозки кода в `docs/otchety/gl3v/` (статус «завершён» они сами не дают): " + ", ".join(f"`{n}`" for n in freezes)
                 + ".") if freezes else "Манифестов заморозки в `docs/otchety/gl3v/` нет."]
    return out + [""]


def processes(path: Path, alive=None) -> list:
    """Снимок журнала запусков; раздел в `--check` не сравнивается (см. `render.normalize`)."""
    out = [PROC_HEAD + " (снимок `ZAPUSKI.csv` на момент сборки; в `--check` не сравнивается)", ""]
    if not path.exists():
        return out + ["Журнал запусков не создан.", ""]
    from ..common import zapusk
    run = [r for r in zapusk.latest(zapusk.read(path)).values() if r["status"] == "running"]
    if not run:
        return out + ["Активных расчётов нет.", ""]
    live = alive or zapusk.alive
    out += [_row(("Задача", "pid", "Жив", "Модель", "h", "Запуск", "Ресурсы")), "|---|---|---|---|---|---|---|"]
    out += [_row((r["task_id"], r["pid"], "да" if live(int(r["pid"])) else "нет", r["model"], r["h"], r["started_at"], r["resources"])) for r in run]
    return out + [""]


def waves(text: str) -> list:
    """Волны файла заданий по порядку: (заголовок, текст до следующей «## Волна »)."""
    out: list = []
    for ln in text.split("\n"):
        if WAVE.match(ln):
            out.append((ln[3:].strip(), []))
        elif out:
            out[-1][1].append(ln)
    return [(n, "\n".join(b)) for n, b in out]


def block_sha(name: str, body: str) -> str:
    return hashlib.sha256(f"## {name}\n{body}".encode("utf-8")).hexdigest()


def _wave(text: str, wave: str | None = None) -> tuple[str, list]:
    """Заголовок волны (последней или названной) и её листы (id, название, исполнитель, процессов) из файла заданий."""
    name, leads = _wave_out(text, wave)
    return name, [l[:4] for l in leads]


def _wave_out(text: str, wave: str | None = None) -> tuple[str, list]:
    """То же, но пятым полем — главный выход листа (путь из строки «Владение» или None)."""
    ws = [w for w in waves(text) if wave is None or w[0] == wave]
    if not ws:
        return "", []
    name, body = ws[-1]
    leads: list = []
    cur = None
    for ln in body.split("\n"):
        m = LEAD.match(ln)
        if m:
            title, _, who = m.group(2).rpartition(" (")
            cur = [m.group(1), title, who.rstrip(")"), DASH, []]
            leads.append(cur)
        elif ln.startswith("## "):
            cur = None
        elif cur is not None:
            cur[4].append(ln)
            if cur[3] == DASH and (p := PROCS.search(ln)):
                cur[3] = p.group(1)
    return name, [(i, t, w, n, _main_out(b)) for i, t, w, n, b in leads]


def _lead_out() -> dict:
    """id листа последней волны файла заданий -> главный выход (из его строки «Владение»; None — путь не назван)."""
    f = Path(__file__).resolve().parents[3] / K3_REL
    return {i: o for i, *_, o in _wave_out(f.read_text(encoding="utf-8"))[1]} if f.is_file() else {}


LEAD_OUT = _lead_out()  # производный, ручного словаря нет


def snapshot_of(doc: str) -> tuple[str, str] | None:
    """(волна, sha256 блока) из строки «Снимок файла заданий …», записанной в SVOD.md; нет строки — None."""
    m = SNAP.search(doc)
    return (m.group(1), m.group(2)) if m else None


def coders(text: str, src_name: str, exists, wave: str | None = None) -> tuple[list, list]:
    """(строки раздела, отказы): листы волны (по умолчанию последней); «выход» — есть ли главный файл листа на момент сборки."""
    name, leads = _wave_out(text, wave)
    if not leads:
        return [], [f"{src_name}: не найдена волна {wave or 'с листами'} с листами «### Р3-… — …»"]
    sha = block_sha(name, dict(waves(text))[name])
    out = [f"## Чем заняты кодеры ({name}; из `{src_name}`)", "", f"Снимок файла заданий: волна «{name}», sha256 {sha}", "",
           _row(("Лист", "Что делает", "Исполнитель", "Процессов ≤", "Главный выход")), "|---|---|---|---|---|"]
    for i, t, who, n, f in leads:
        out.append(_row((i, t, who, n, DASH if f is None else f"`{f}`: {'есть' if exists(f) else 'нет'}")))
    return out + [""], []


AGENTY_REL = "docs/otchety/gl3v/OTD/AGENTY.csv"  # журнал задач агентов (пишет дирижёр): волна, лист, роль, модель, задача, итог, время
AGENTY_HEAD = ("волна", "лист", "роль", "модель_агента", "задача", "итог", "время_мин")


def agenty(path: Path, src_name: str = AGENTY_REL, wave: str | None = None) -> tuple[list, list, str | None]:
    """(строки раздела, отказы, последняя волна): листы волны (по умолчанию последней) из журнала агентов, не из зашитого файла заданий (Р7-SVOD10).

    Заголовок раздела и строка «Снимок файла заданий: волна «…», sha256 …» — как у `coders` (их читает `--check`); sha — по строкам выбранной волны.
    """
    import csv
    if not path.is_file():
        return [], [f"нет файла {src_name}"], None
    with path.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        if tuple(rd.fieldnames or ()) != AGENTY_HEAD:
            return [], [f"{src_name}: столбцы {tuple(rd.fieldnames or ())} вместо {AGENTY_HEAD}"], None
        rows = []
        for r in rd:
            extra = r.pop(None, None) or []  # запятая внутри неэкранированного «итога»: лишние поля возвращаются в «итог», последнее поле — время
            if extra:
                r["итог"] = ",".join([r["итог"], r["время_мин"]] + extra[:-1])
                r["время_мин"] = extra[-1]
            if not (r["время_мин"] or "").strip().isdigit():
                return [], [f"{src_name}: волна {r['волна']}, лист {r['лист']}: «время_мин» не число ({r['время_мин']!r})"], None
            rows.append(r)
    if not rows:
        return [], [f"{src_name}: нет строк"], None
    last = rows[-1]["волна"]
    name = wave or last
    mine = [r for r in rows if r["волна"] == name]
    if not mine:
        return [], [f"{src_name}: нет волны {name}"], last
    sha = hashlib.sha256("\n".join("\t".join(r[k] for k in AGENTY_HEAD) for r in mine).encode("utf-8")).hexdigest()
    out = [f"## Чем заняты кодеры (волна {name}; из `{src_name}`)", "", f"Снимок файла заданий: волна «{name}», sha256 {sha}", "",
           _row(("Лист", "Роль", "Модель агента", "Задача", "Итог", "Время, мин")), "|---|---|---|---|---|---|"]
    out += [_row((r["лист"], r["роль"], r["модель_агента"], r["задача"], r["итог"], r["время_мин"])) for r in mine]
    return out + [""], [], last


def freeze_names(root: Path) -> list:
    return sorted(p.name for p in (root / "docs/otchety/gl3v").rglob("*FREEZE*.json"))
