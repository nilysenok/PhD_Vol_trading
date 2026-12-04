"""Кандидаты, окна и пути выходов листа В7-H22K. Окна dev / full — `lgbm_h22f.window`; базы и их кандидаты — `lgbm_h22g.window`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22f.window import BASE_M17_FULL, BASE_TOL, CUT_DEV, DEV, FORBIDDEN_FROM, FULL, LAST, FIRST, Window  # noqa: F401
from models_v2.gl3v.lgbm_h22g import window as WG

REPO = Path(__file__).resolve().parents[3]
GOAL = 0.850  # цель М17 full для h22 (OBSHCHEE.md), «≤»
SVOD_REL = "docs/issledovaniya/div_sverka_svod.csv"
SVERKA_GLOB = "docs/issledovaniya/*div_sverka*_*.csv"
CORP_REL = "data/corporate_actions.csv"
BARS_REL = "data/iss_check/bars_10m_full/{}.parquet"  # бары M10 (как `t4c5.px`), предикат begin < границы при чтении
DEV_END = pd.Timestamp("2022-01-01")  # dev: реестр свода и бары строго раньше (гэп ≤ реестр, поэтому гэп ≤ 2021-12-30)
K1_F3_DEV, K1_F3_TOL = 0.50347, 5e-6  # K1 над F3 на dev (K1_DEV.md разд. 4), допуск карточки H22-16
NPERM, SPIKE = 19, (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))
SHIFTS, DELAYS = (-1, 1, 10), (5, 10, 22)


@dataclass(frozen=True)
class Cand:
    name: str
    base: WG.Cand  # проверенный базовый ряд (`lgbm_h22g`): S4 или ансамбль
    card: str
    m17_base_dev: float  # М17 dev базы (OTCHET_V5_H22C.md)

    @property
    def refs(self) -> tuple:
        return self.base.refs


CANDS = {"H22-18.ENSK1": Cand("H22-18.ENSK1", WG.CANDS["H22-11.ENS"], "H22-18", 0.434459),
         "H22-16.S4K1": Cand("H22-16.S4K1", WG.CANDS["H22-10.S4"], "H22-16", 0.492489)}


@dataclass(frozen=True)
class Paths:
    """Пути записи и чтения выходов одного кандидата; в тестах — tmp_path."""
    cand: Cand
    vorota_csv: Path = REPO / "docs/plany/lgbm/VOROTA.csv"
    doc_root: Path = REPO / "docs/plany/lgbm/vorota"
    data_dir: Path = REPO / "data/regen/gl3v_lgbm/h22k"
    ref_root: Path = REPO / "data/regen/gl3v_lgbm"
    rez_dir: Path = REPO / "docs/plany/lgbm/rezultat/H22K"

    @property
    def doc_dir(self) -> Path:
        return self.doc_root / self.cand.name

    @property
    def marker(self) -> Path:
        return self.data_dir / f"DEV_EQUAL_OK.{self.cand.name}.json"

    @property
    def lock(self) -> Path:
        return self.data_dir / f"GATE_STARTED.{self.cand.name}.lock"

    @property
    def series(self) -> Path:
        return self.data_dir / f"{self.cand.name}.full.h22.parquet"

    @property
    def dev_series(self) -> Path:
        return self.data_dir / f"{self.cand.name}.h22.dev.parquet"

    @property
    def dev_summary(self) -> Path:
        return self.data_dir / f"{self.cand.name}.dev_summary.json"

    @property
    def result_md(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.md"

    @property
    def result_csv(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.csv"

    @property
    def base_full(self) -> Path:
        """Сохранённый ряд базы на full (лист H22G): `--gate` сверяет с ним пересчёт без слоя K1; сам лист файл не читает."""
        return self.ref_root / "h22g" / f"{self.cand.base.name}.full.h22.parquet"

    def ref(self, label: str) -> Path:
        return next(self.ref_root / d / f for lb, d, f in self.cand.refs if lb == label)

    @property
    def final_ref(self) -> Path:
        return self.ref(self.cand.base.final)
