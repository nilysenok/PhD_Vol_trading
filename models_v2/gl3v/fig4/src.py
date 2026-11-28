"""Входы рисунков: ячейки `TAB_ITOG_*`, ряды по снимку TAB3 (только чтение), печатные ряды М17_YEAR."""
from __future__ import annotations

import csv
import hashlib
import math

from ..tab3 import calc, snap as S
from . import spec


class NoInput(Exception):
    """Нет входа или снимок не соответствует файлам: сообщение — причина."""


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(s):
    """Число из ячейки CSV (точка); пусто или не число — None."""
    try:
        x = float(str(s).strip())
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def tab_rows(table: str, tab_dir=None) -> list:
    p = (tab_dir or spec.TAB) / f"TAB_ITOG_{table}.csv"
    if not p.exists():
        raise NoInput(f"нет файла {p.name}")
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cell(rows: list, row: str, col: str, field: str = "итоговый"):
    """Значение ячейки таблицы (строка, столбец, поле); строки нет — NoInput, пустая ячейка — None."""
    hit = [r for r in rows if r["строка"] == row and r["столбец"] == col]
    if len(hit) != 1:
        raise NoInput(f"в таблице {rows[0]['таблица'] if rows else '?'} нет ровно одной ячейки {row!r} / {col!r} (найдено {len(hit)})")
    return num(hit[0][field])


def snapshot() -> dict:
    """Снимок TAB3; изменённые после `--write` входы снимка — отказ. Живой FIX и файл H1_FIX_KEYS.md не читаются."""
    if not spec.SNAPSHOT.exists():
        raise NoInput("нет TAB3_SNAPSHOT.json (нужен `python3 -m models_v2.gl3v.tab3 --write`)")
    snap = S.read()
    # проверяются только файлы рядов (data/…), которые читает этот генератор; таблицы-входы TAB3 (T2019.csv и др.) читает tab3, а не рисунки:
    # их запись другим листом не должна краснить рисунки (класс № 178); изменение таблиц видно через TAB_ITOG_* и сверку побайтно
    bad = [b for b in S.verify(snap) if ": data/" in b]
    if bad:
        raise NoInput("снимок TAB3 не соответствует входам: " + "; ".join(bad[:3]))
    return snap


def series(snap: dict) -> dict:
    """{h: результат calc.per_h} — те же ряды и общие ключи, что в TAB_ITOG_3.2 / 3.6."""
    return {h: calc.per_h(snap, h) for h in spec.HS}


def print_year(path=None) -> dict:
    """Печатные ряды диссертации по годам (пересчёт сохранённых прогнозов): {(модель, h): {год: М17}}."""
    inv = {v: k for k, v in spec.PRINT_KEY.items()}
    out: dict = {}
    with open(path or spec.M17_YEAR, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] in inv and int(r["year"]) in spec.YEARS:
                out.setdefault((inv[r["model"]], int(r["h"])), {})[int(r["year"])] = float(r["M17"])
    return out
