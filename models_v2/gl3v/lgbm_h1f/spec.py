"""Лист В4-H1F: кандидаты ворот full h1, пути, константы. Кандидат = набор признаков + цель + ссылки на dev-ряды листов H1A / H1B.

H1-5.VOL — «+ объём × TR» (vol20, vol60; бары M10 не читаются). H1-5.OBA — «+ оба × TR» (с диапазоном): тот же код, другой набор признаков;
в этом листе на реальных данных запускается только `--dev-equal`; `--gate` для него отказывает (бары full не готовятся, ждёт решения владельца, вопрос Т4).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root)
VOROTA = ROOT / "docs/plany/lgbm/VOROTA.csv"
DOCS = ROOT / "docs/plany/lgbm/vorota"
OUT = ROOT / "data/regen/gl3v_lgbm/h1f"
SEEDS = (42, 43, 44)
STEPS_DEV, STEPS_FULL = tuple(range(2017, 2022)), tuple(range(2017, 2026))  # шаги 2017–2025 (9), как у F2f full без 2026
FWD_FROM = pd.Timestamp("2026-03-02")  # отложенная выборка: предикат при чтении date < FWD_FROM
DEV_CUT = pd.Timestamp("2021-12-31")  # dev: t⁺ и даты ≤ DEV_CUT
BASE_M17_FULL, BASE_TOL = 0.373668, 5e-7  # известный М17 full ряда T3c5.F2f (VERIFY_T3H.md)
TOL_DEV = 5e-7  # сверка М17 dev ансамбля с записанным (6 знаков)
READY = "разрешено"


@dataclass(frozen=True)
class Cand:
    name: str
    names: tuple  # признаки поверх 234
    bars: bool  # читать бары M10
    chain: str  # ряд цепочки dev листа H1A
    tr: str  # TR-ряд dev листа H1B
    goal: float  # цель М17 full (≤)
    m17_dev: float  # М17 dev ансамбля (листы H1B), 6 знаков


CANDS = {
    "H1-5.VOL": Cand("H1-5.VOL", ("vol20", "vol60"), False, "VOL", "VOLTR", 0.370, 0.272853),
    "H1-5.OBA": Cand("H1-5.OBA", ("vol20", "vol60", "lx", "lx5"), True, "BOTH", "BOTHTR", 0.370, 0.267819),
}


def cand(name: str) -> Cand:
    if name not in CANDS:
        raise SystemExit(f"ОТКАЗ: неизвестный кандидат {name!r}; допустимы {sorted(CANDS)}")
    return CANDS[name]


def paths(c: Cand, out: Path = OUT, docs: Path = DOCS) -> dict:
    """Все файлы кандидата: замок, отметка dev-equal, ряды full, результат ворот."""
    d = docs / c.name
    return {"lock": out / f"{c.name}.GATE_LOCK", "mark": out / f"{c.name}.DEV_EQUAL.json", "abort": out / f"{c.name}.GATE_ABORT.txt",
            "series": out / f"{c.name}.full.s0.parquet", "seed": lambda s: out / f"{c.name}.full.s{s}.parquet",
            "parts": out / f"{c.name}.full.parts.parquet", "meta": out / f"{c.name}.full.json",
            "res_md": d / "VOROTA_REZULTAT.md", "res_csv": d / "VOROTA_REZULTAT.csv"}
