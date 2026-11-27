"""Текст файлов данных: FIG/<рис>.csv и FIG/FIG_REESTR.md. Всё считается из FigData и таблиц; чисел вписанных руками нет."""
from __future__ import annotations

import csv
import hashlib
import io

from .data import COLS, FigData
from .tables import Tables

FMT = "{:.6f}"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cell(v) -> str:
    if v is None:
        return ""
    return FMT.format(v) if isinstance(v, float) else str(v)


def csv_text(d: FigData) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in d.rows:
        w.writerow([_cell(r[c]) for c in COLS])
    return buf.getvalue()


def _mismatch(t: Tables, num: str) -> str:
    """Что в TAB_FIG_SERIES.csv сказано про ряды рисунка диссертации: какие не равны сохранённым прогнозам."""
    f = t.figser
    col = next(c for c in f.columns if c.startswith("ряд_рисунка"))
    bad = f[(f["рисунок"].astype(str) == num) & (f[col] != "да")]
    if bad.empty:
        return "ряды рисунка равны сохранённым в допуске TAB_FIG_SERIES.csv"
    parts = [f"{r['модель']} (макс. расхождение {FMT.format(float(r['макс_расхождение_по_годам']))}, {int(r['год_макс'])})"
             for _, r in bad.iterrows()]
    return "ряды не равны сохранённым: " + "; ".join(parts)


def _line(d: FigData, t: Tables, csv_sha: str) -> str:
    f = d.fig
    keys = ", ".join(f"{s}: `{k}`" for s, k in d.keys.items())
    notes = "; ".join(d.notes) if d.notes else "—"
    diss = f.diss + (" " + _mismatch(t, f.num) + "." if f.kind == "lines" else "")
    return (f"| {f.num} | {diss} | {f.now} | {keys} | {notes} | {f.old} | `{f.stem}.csv` `{csv_sha[:12]}` | `{f.stem}.png` |")


def reestr_text(data: list, t: Tables, csvs: dict) -> str:
    head = [
        "# FIG — рисунки главы 3 из рядов (Р2-FIG, `python3 -m models_v2.gl3v.fig.build --write | --check`)", "",
        "Генерируется; руками не править. Значения читаются из таблиц при запуске, в генераторе чисел нет.",
        "М17 — среднее по 17 бумагам; D1 (способ диссертации) — отдельным столбцом CSV, в одном рисунке со значением М17 не смешивается.",
        "`--check` пересобирает CSV и этот файл и сверяет побайтно; PNG не сверяется (зависит от версии matplotlib) — проверяется "
        "наличие и то, что в PNG записан sha256 его CSV.", "",
        "Входы (sha256 байтов): " + "; ".join(f"`{n}` `{s[:12]}`" for n, s in sorted(t.shas.items())), "",
        "| № | В диссертации | Теперь | Ряды М17 | Оговорки | Старый скрипт | Данные | Рисунок |", "|---|---|---|---|---|---|---|---|",
    ]
    return "\n".join(head + [_line(d, t, csvs[d.fig.stem]) for d in data]) + "\n"


def files(data: list, t: Tables) -> dict:
    """Имя файла -> текст: CSV по рисункам и FIG_REESTR.md."""
    out = {f"{d.fig.stem}.csv": csv_text(d) for d in data}
    out["FIG_REESTR.md"] = reestr_text(data, t, {k[:-4]: sha(v) for k, v in out.items()})
    return out


def png_tag(csv: str) -> str:
    return "data_sha256=" + sha(csv)
