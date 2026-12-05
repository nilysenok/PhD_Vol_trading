"""Константы, известные ответы и пути выходов версии H5-7.SREZ (ворота h5). Пути записи и чтения — `Paths` (в тестах — tmp_path)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
NAME = "H5-7.SREZ"
BASE_NAME = "UPR8.LG5.GF175"
H = 5
SEEDS = (42, 43, 44)
CUT_DEV = pd.Timestamp("2021-12-31")  # dev: дата цели t⁺ ≤ 31.12.2021
FORBIDDEN_FROM = pd.Timestamp("2026-03-02")  # отложенная выборка: строка с этой даты и позже не читается (предикат чтения)
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31")  # full = годы даты 2017–2025 (как `lgbm_itog.load.clip`)
D_STAR = pd.Timestamp("2018-12-31")  # тест 2019: параметры заморожены на конец валидации 2018
WIN_M = 252  # якорь m252 (карточка H5-7; без подбора)

# известные ответы
REF_DEV_BASE = 0.3693627561804216  # decisions_LG5.json (GF175 m17_dev)
REF_DEV = 0.361472  # карточка H5-7.md: М17 dev версии (шесть знаков)
REF_T19_BASE, REF_T19 = 0.404545, 0.386889  # T19.md; карточка H5-7.md (замороженный протокол)
BASE_M17_FULL = 0.625725804365881  # FIX_h5.json m17_full GF175; itog/ITOG.md 0.6257
BASE_TOL, M17_TOL, DEV_TOL = 5e-7, 6e-7, 1e-12
FACT_RTOL = 1e-9  # факт ряда = RV панели в t⁺ (как `kal.calc.load_frames`, `lgbm_itog`)

PANEL_REL = "moex_volatility/data/features/features_all.parquet"
SERIES_REL = "data/regen/gl3v/UPR8/UPR8.LG5.GF175_{part}_s{s}.parquet"  # part: dev | add
T19_REL = "data/regen/gl3v_lgbm/t19/UPR8.LG5.GF175.t19.s{s}.parquet"
DIAG = REPO / "docs/plany/lgbm/gipotezy_h5_r2/diag"
DIAG_H5 = REPO / "docs/plany/lgbm/gipotezy_h5/diag"


@dataclass(frozen=True)
class Paths:
    """Входы (root — корень данных, ref_root — копия с рядами теста 2019) и выходы кандидата."""
    root: Path = REPO
    ref_root: Path = REPO
    vorota_csv: Path = REPO / "docs/plany/lgbm/VOROTA.csv"
    doc_dir: Path = REPO / "docs/plany/lgbm/vorota" / NAME
    data_dir: Path = REPO / "data/regen/gl3v_lgbm/h5a"

    def panel(self) -> Path:
        return Path(self.root) / PANEL_REL

    def series(self, part: str, s: int) -> Path:
        return Path(self.root) / SERIES_REL.format(part=part, s=s)

    def t19(self, s: int) -> Path:
        return Path(self.ref_root) / T19_REL.format(s=s)

    @property
    def marker(self) -> Path:
        return self.data_dir / f"DEV_EQUAL_OK.{NAME}.json"

    @property
    def lock(self) -> Path:
        return self.data_dir / f"GATE_STARTED.{NAME}.lock"

    @property
    def dev_series(self) -> Path:
        return self.data_dir / f"{NAME}.h5.dev.parquet"

    @property
    def full_series(self) -> Path:
        return self.data_dir / f"{NAME}.full.h5.parquet"

    @property
    def result_md(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.md"

    @property
    def result_csv(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.csv"
