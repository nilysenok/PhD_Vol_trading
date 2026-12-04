"""Лист Р, дополнение 04.12 (круг 2): числа и факты из исходных документов проекта, разобранные кодом (не вписанные в генераторы).

Источники: C1_DEV.md (D1 dev по ступеням цепочки X0b → X1a → X2a → X4a.r2), служебные json решений T2 (те же числа без округления), M17.md (печатные 0,9187 / 0,9555),
S2_FULL.md (листья узлов 2–3), отчёт о внешних данных (заглядывание вперёд). Только чтение; нет строки или разбор не удался — LookupError (не молчаливая подстановка).
"""
from __future__ import annotations

import json
import re

from . import razl_data as D

ROOT = D.ROOT
C1_DEV = "docs/otchety/gl3v/T2/C1/C1_DEV.md"
DEC = "data/regen/gl3v/T2/decisions_h5.r2.json"
DEC_X = "data/regen/gl3v/T2/decisions_extra_h5.r2.json"
M17_MD = "docs/otchety/gl3v/M17/M17.md"
S2_FULL = "docs/otchety/gl3v/T2/S2/S2_FULL.md"
LEAK_DOC = "docs/otchety/2026-10-25_vneshnie_dannye.md"
NUM4 = re.compile(r"\d,\d{4}")


def lines(rel: str) -> list:
    return (ROOT / rel).read_text(encoding="utf-8").splitlines()


def cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def num4(cell: str) -> float:
    m = NUM4.search(cell)
    if not m:
        raise LookupError(f"в ячейке «{cell}» нет числа с четырьмя знаками")
    return float(m.group(0).replace(",", "."))


def leak_facts(ls: list | None = None) -> dict:
    """Заглядывание вперёд во внешних признаках исходной матрицы: сколько признаков из скольких и где (строка вывода, диапазон строк таблицы вердиктов). Числа — из строки вывода отчёта."""
    ls = ls if ls is not None else lines(LEAK_DOC)
    m = re.search(r"утечки в (\d+) из (\d+) внешних признаков", ls[0])
    if not m:
        raise LookupError(f"{LEAK_DOC}: в строке вывода нет «утечки в N из M внешних признаков»")
    head = next(i for i, s in enumerate(ls) if s.startswith("| Ряд | Лаг в коде"))
    last = head + 1
    while last + 1 < len(ls) and ls[last + 1].startswith("|"):
        last += 1
    return {"leaky": int(m.group(1)), "total": int(m.group(2)), "line_summary": 1, "table_first": head + 3, "table_last": last + 1}


def c1_dev_cells(ls: list | None = None) -> dict:
    """D1 dev h = 5 из таблиц C1_DEV.md (4 знака): X0b, X1a, X2a — таблица «D1_dev по ступеням» (столбец h=5), X4a.r2 — таблица «было / стало» (столбец «стало»), «по одному» — строка «по одному к X0b».
    Возвращает {имя: (число, номер строки файла)}."""
    ls = ls if ls is not None else lines(C1_DEV)
    out = {}
    for n, s in enumerate(ls, 1):
        if not s.startswith("|"):
            continue
        c = cells(s)
        for key in ("X0b", "X1a", "X2a"):
            if c[0].startswith(key + " (") and key not in out:
                out[key] = (num4(c[2]), n)
        if c[0] == "X4a" and len(c) >= 3 and "X4a.r2" not in out:
            out["X4a.r2"] = (num4(c[2]), n)
        if c[0].startswith("«по одному» к X0b"):
            for key in ("X2a-A", "X4a-A"):
                m = re.search(key + r" (\d,\d{4})", c[2])
                if m:
                    out[key + ".r2"] = (float(m.group(1).replace(",", ".")), n)
    miss = [k for k in ("X0b", "X1a", "X2a", "X4a.r2", "X2a-A.r2", "X4a-A.r2") if k not in out]
    if miss:
        raise LookupError(f"{C1_DEV}: не найдены строки {miss}")
    return out


def dec_d1() -> dict:
    """D1 dev без округления из служебных json решений T2 (`decisions_h5.r2.json`, `decisions_extra_h5.r2.json`): {имя: D1}; согласованность предыдущих ступеней проверяется."""
    d = json.loads((ROOT / DEC).read_text(encoding="utf-8"))
    x = json.loads((ROOT / DEC_X).read_text(encoding="utf-8"))
    a, b, c = d["X1a"]["vs_prev"]["X1a"], d["X2a"]["vs_prev"]["X2a"], d["X4"]["vs_prev"]["X4a"]
    if not (a["D1_new"] == b["D1_prev"] and b["D1_new"] == c["D1_prev"]):
        raise LookupError(f"{DEC}: D1_new предыдущей ступени не равно D1_prev следующей")
    ea, ec = x["X2a-A"]["vs_prev"]["X2a-A"], x["X4a-A"]["vs_prev"]["X4a-A"]
    if not (ea["D1_prev"] == a["D1_prev"] == ec["D1_prev"]):
        raise LookupError(f"{DEC_X}: база «по одному» не равна X0b")
    return {"X0b": a["D1_prev"], "X1a": a["D1_new"], "X2a": b["D1_new"], "X4a.r2": c["D1_new"], "X2a-A.r2": ea["D1_new"], "X4a-A.r2": ec["D1_new"]}


def m17_print_row() -> dict:
    """Печатная строка XGBoost h = 5 (full) из M17.md: М17, D1, номер строки. Раздел h = 5 — первая строка «XGBoost печатный» после заголовка «**h = 5**»."""
    ls = lines(M17_MD)
    start = next(i for i, s in enumerate(ls) if s.strip() == "**h = 5**")
    for n in range(start, len(ls)):
        if ls[n].startswith("| XGBoost печатный") and " full " in ls[n]:
            c = cells(ls[n])
            return {"m17": float(c[3].strip("*")), "d1": float(c[4]), "line": n + 1}
    raise LookupError(f"{M17_MD}: нет строки печатного ряда XGBoost h = 5 (full)")


def s2_complexity(series_id: str) -> dict:
    """Сложность узла из S2_FULL.md (строка с id и ячейкой вида «106.1 (52–201)»): {«деревья»: текст ячейки, «листья»: текст следующей ячейки, «строка»: номер}."""
    for n, s in enumerate(lines(S2_FULL), 1):
        c = cells(s) if s.startswith("|") else []
        if c and c[0] == series_id:
            for i, x in enumerate(c):
                if re.fullmatch(r"\d+\.\d \(\d+–\d+\)", x) and i + 1 < len(c) and re.fullmatch(r"\d+ \(\d+–\d+\)", c[i + 1]):
                    return {"деревья": x, "листья": c[i + 1], "строка": n}
    raise LookupError(f"{S2_FULL}: нет строки сложности для {series_id}")
