"""W8_X: константы, пути и шапка выходов (вынесено из `w8x` из-за лимита 200 строк). Ничего не считает на реальной RV.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение. План — `docs/otchety/harj_struct/W8/W8_STAT_PLAN.md` разд. 3–8."""
from __future__ import annotations

import datetime
import hashlib

from models_v2.s18 import w1_eval_cfg as C

ROOT = C.ROOT
H = ROOT / "data/regen/harj_struct"
OUT = ROOT / "docs/otchety/harj_struct/W8"
REPORT = OUT / "W8_REPORT.md"
TEAMS = ("S", "U", "T")
TABS = {"W8_MAIN": "w8-main-1", "W8_CELLS": "w8-cells-1", "W8_YEARS": "w8-years-1", "W8_DIST": "w8-dist-1", "W8_DX": "w8-dx-1"}
MAINS = {"S": ("H-S:lvl", "W8-S1n", "W6-Q1"), "U": ("H-U:A", "W8-U1", "W1-A"), "T": ("H-T:Q2", "W8-T1", "W6-Q2")}
YEAR_ROWS = (("W8-S1n", "W6-Q1"), ("W8-S2n", "W6-Q2"), ("W8-S1c", "W8-S1n"))     # план разд. 4: 2023–2025 — три строки S (Ж-284 п. 5)
RECORD = (("W5-P2", "лучший изученный ряд W5-P2"), ("W6-Q1", "W6-Q1"))
P2 = H / "W5/P/W5-P2.parquet"
DOCS = ROOT / "docs/otchety/harj_struct"
PRIOR = (("W1-A", "W1-A1", DOCS / "W1/A/EVAL_STATS.csv", "H-A2"), ("W6-Q2", "W6-Q2", DOCS / "W6/Q/EVAL_STATS.csv", "H-Q:W6-Q2|S-RCK"))   # (канал, ряд в файле, файл, гипотеза против S-RCK)
CZERO = 1e-3        # описательный порог «c ≈ 0» у T (карточка T его не задаёт; в отчёт — рядом с квантилями |c|)
CODE = tuple("models_v2/s18/w8x%s.py" % s for s in ("", "_cfg", "_rows", "_cells", "_dx", "_doc", "_doc2"))
HIST = "DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение"


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_sha() -> str:
    return hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in CODE)).hexdigest()


def header(v: str, kind: str, inputs: dict) -> str:
    """Шапка: статус, время по часам машины, sha кода и всех входов (EVAL_STATS.csv и рядов команд, rck, плана, прежних таблиц)."""
    return ("# %s · %s · %s\n# записано %s по часам машины; код sha256 %s (%s)\n# входы sha256: %s\n"
            % (v, kind, HIST, datetime.datetime.now().isoformat(timespec="seconds"), code_sha(), ", ".join(CODE), "; ".join("%s=%s" % kv for kv in sorted(inputs.items()))))
