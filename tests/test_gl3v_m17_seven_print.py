"""М17, таблица семи моделей (Р2-B3): блок «печатные ряды» берёт каждую клетку только из печатного ряда (Ж-312, разд. 1: печатные и текущие не смешиваются).

Дефект: подмена `OVERRIDE` (текущие ряды HAR-J h5, XGBoost h1, LightGBM h22) действовала и на блок печатных рядов — в трёх клетках из 21 стояли текущие ряды.
"""
from __future__ import annotations

import pandas as pd

import gl3v_m17_helpers as H

NT = 17


def _frame(a: float) -> pd.DataFrame:
    rows = [(pd.Timestamp(f"{y}-01-0{d}"), H.tk(k), 1.0, y, a) for y in range(2017, 2026) for k in range(NT) for d in (2, 3)]
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "year", "a"])


def _res(S) -> dict:
    keys = {k for _, k in S.PRINTED} | {k for _, k in S.SEVEN} | set(S.OVERRIDE.values())
    return {"L": {(k, h): _frame(0.1 + 0.01 * i) for i, k in enumerate(sorted(keys)) for h in (1, 5, 22)}}


def _rows_of_block(lines: list, head: str) -> list:
    i = next(j for j, s in enumerate(lines) if s.startswith("### ") and head in s)
    out = []
    for s in lines[i + 1:]:
        if s.startswith("### "):
            break
        if s.startswith("| ") and not s.startswith("| модель") and not s.startswith("|---"):
            out.append([c.strip() for c in s.strip("|").split("|")])
    return out


def test_printed_block_takes_only_printed_series():
    S = H.real("m17_seven")
    rows = _rows_of_block(S.seven_lines(_res(S)), "печатные ряды")
    printed = {m: k for m, k in S.PRINTED}
    assert len(rows) == 21
    assert all(r[1] == printed[r[0]] for r in rows), [(r[0], r[1]) for r in rows if r[1] != printed[r[0]]]


def test_current_blocks_keep_override():
    S = H.real("m17_seven")
    lines = S.seven_lines(_res(S))
    for head in ("2019: текущие ряды", "full 2017–2025"):
        got = {(r[0], r[1]) for r in _rows_of_block(lines, head)}
        assert {("LightGBM", "T3c3.F3"), ("HAR-J", "T1-C3-HARC-F"), ("XGBoost", "T2-C3-ENS.full")} <= got
