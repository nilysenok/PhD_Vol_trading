"""Окна расчёта (dev и full) и пути выходов. Окно dev повторяет `lgbm_h22a.load` (шаги ≤ 2021, данные ≤ 31.12.2021)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22a import load

REPO = Path(__file__).resolve().parents[3]
CANDIDATE = "H22-2.S3"
FORBIDDEN_FROM = pd.Timestamp("2026-03-02")  # отложенная выборка: строки с этой даты и позже не читаются (предикат чтения)
CUT_DEV = load.CUT  # 2021-12-31
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31")  # full = годы даты 2017–2025 (как `lgbm_itog.load`)
GOAL = 0.850  # цель М17 full (Л-004, ворота № 1): «≤»
BASE_M17_FULL = 0.928004  # факт `T3c3.F3` (OBSHCHEE.md); сверка базы перед кандидатом, допуск 5e-7
BASE_TOL = 5e-7
SERIES_DEV = load.T3 + "T3c3.F3.h22.s0.parquet"
SERIES_FULL = load.T3 + "T3c3.F3.full.h22.s0.parquet"  # путь как в манифесте FIX_h22.json (files_by_window.full)
REF_NAMES = {"S1": "F3_S1.h22.dev.parquet", "S2": "F3_S2.h22.dev.parquet", "S3": "F3_S3.h22.dev.parquet"}


@dataclass(frozen=True)
class Window:
    name: str
    series_rel: str
    row_first: pd.Timestamp | None  # первая дата строки ряда (None — без нижней границы)
    row_last: pd.Timestamp  # последняя дата строки ряда (включительно)
    tp_lt: pd.Timestamp | None  # t⁺ строки строго раньше этой даты; None — раньше FORBIDDEN_FROM (читается в момент вызова)


DEV = Window("dev", SERIES_DEV, None, CUT_DEV, CUT_DEV + pd.Timedelta(days=1))
FULL = Window("full", SERIES_FULL, FIRST, LAST, None)


@dataclass(frozen=True)
class Paths:
    """Все пути записи и чтения выходов; в тестах — tmp_path."""
    vorota_csv: Path = REPO / "docs/plany/lgbm/VOROTA.csv"
    doc_dir: Path = REPO / "docs/plany/lgbm/vorota" / CANDIDATE
    data_dir: Path = REPO / "data/regen/gl3v_lgbm/h22f"
    ref_dir: Path = REPO / "data/regen/gl3v_lgbm/h22a"

    @property
    def marker(self) -> Path:
        return self.data_dir / "DEV_EQUAL_OK.json"

    @property
    def lock(self) -> Path:
        return self.data_dir / "GATE_STARTED.lock"

    @property
    def series(self) -> Path:
        return self.data_dir / "F3_S3.h22.full.parquet"

    @property
    def result_md(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.md"

    @property
    def result_csv(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.csv"
