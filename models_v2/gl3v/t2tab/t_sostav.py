"""Таблица 2.1: сверка составов — архивный (расчёты) и списки docx 2.1, блока, слайда 24, презентаций; по SOSTAV_17.csv (лист Р4-SOS).

Владелец (дословно): «Для воспроизведения сохранить архивный состав инструментов.» Архивный состав — TICKERS в `common/data.py`; он же во всех рядах FIX
(столбец G28_FIX_series). Файла «первоначальной диссертации» и презентации на диске нет — сверка идёт по записанным спискам (SOSTAV_17.md, разд. 1)."""
from __future__ import annotations

import csv

from . import src

SOS_CSV = src.G / "DATA/SOSTAV_17.csv"
ARCH_COL = "G28_FIX_series"
LISTS = (("A01_docx_2.1", "docx правки_5, табл. 2.1 (P346/T11)"), ("A02_blok_2.1", "блок Ж-314 п. 6.1 («табл. 2.1»)"),
         ("A03_blok_sl24", "слайд 24 (блок Ж-314 п. 6.2)"), ("A04_zh309", "блок Ж-309, стр. 96"),
         ("B05_pres_v5", "презентация, скрипт v5"), ("B06_pres_v6", "презентация, скрипт v6"),
         ("B07_pres_v8_sl6", "презентация v8, слайд 6"), ("B08_pres_v8_excl", "презентация v8, слайд 5 («исключены»)"))
EXCLUDED = ("B08_pres_v8_excl",)
COL = {"in_block_61": "A02_blok_2.1", "in_slide24": "A03_blok_sl24", "in_pres_v5": "B05_pres_v5", "in_pres_v6": "B06_pres_v6", "in_pres_v8_sl6": "B07_pres_v8_sl6"}
NO_DOCX = "нет источника: бумаги нет в docx табл. 2.1 (P346/T11), других текстов диссертации на диске нет (SOSTAV_17.md разд. 1)"


def load(path=SOS_CSV) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["ticker"]: r for r in csv.DictReader(f)}


def check_archive(sos: dict, tickers) -> list:
    """Расхождения: архивный состав в коде и в рядах FIX (G28) обязан совпасть; список замечаний, пусто — совпало."""
    fx = sorted(t for t, r in sos.items() if r[ARCH_COL] == "да")
    return [] if fx == sorted(tickers) else [f"состав в коде {sorted(tickers)} ≠ состав рядов FIX {fx}"]


def membership(t: str, sos: dict) -> dict:
    r = sos.get(t, {})
    return {k: r.get(c, "нет данных") for k, c in COL.items()}


def sverka(sos: dict, tickers) -> list:
    """По строке на источник: сколько бумаг, чего нет в архивном составе, чего из архива в источнике нет."""
    arch = set(tickers)
    rows = [{"source": "архивный состав (расчёты, ряды FIX)", "n": len(arch), "common_with_archive": len(arch), "not_in_archive": "", "archive_not_in_source": "",
             "verdict": "эталон для воспроизведения"}]
    for col, name in LISTS:
        s = {t for t, r in sos.items() if r[col] == "да"}
        extra, miss = sorted(s - arch), sorted(arch - s)
        if col in EXCLUDED:  # перечень исключённых бумаг: сравнивается не состав, а противоречие расчётам
            rows.append({"source": name, "n": len(s), "common_with_archive": len(s & arch), "not_in_archive": ", ".join(extra), "archive_not_in_source": "—",
                         "verdict": "перечень исключённых: " + ("все входят в архивный состав и посчитаны — противоречит расчётам" if s <= arch else "есть бумаги вне архива")})
            continue
        rows.append({"source": name, "n": len(s), "common_with_archive": len(s & arch), "not_in_archive": ", ".join(extra), "archive_not_in_source": ", ".join(miss),
                     "verdict": "совпадает с архивом" if not extra and not miss else "расхождение с архивом"})
    return rows
