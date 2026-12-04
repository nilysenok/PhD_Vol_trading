"""Кандидаты `.K`, окна и пути выходов листа В10-KALK. Окна dev / full — `lgbm_h22f.window`; базы — `lgbm_h22g.window`; кандидаты прежних ворот — `lgbm_h22k.window`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22f.window import BASE_M17_FULL, BASE_TOL, CUT_DEV, DEV, FORBIDDEN_FROM, FULL, Window  # noqa: F401
from models_v2.gl3v.lgbm_h22g import window as WG

REPO = Path(__file__).resolve().parents[3]
GOAL = 0.850  # цель М17 full для h22 (OBSHCHEE.md), «≤»
FACTS = REPO / "docs/plany/lgbm/kalendar/kalendar_fakty.csv"  # факты исследователя (не править)
CAL_PIT = REPO / "data/regen/gl3v_lgbm/kalendar/kalendar_pit.csv"
CAL_PIT_SHA = "08602b574ef7706fcaa2d5338c4e33f2e59459c62a239bab469eb4325e359928"  # sha256 файла календаря по байтам; ворота и dev сверяют его до чтения строк
CAL_END = pd.Timestamp("2026-03-01")  # календарь строится по эту дату включительно (данные с 2026-03-02 не читаются)
HIST_KNOWN_FROM = "1 января года (прежнее правило проекта)"
TARGET_NAMES = ("H22-11.ENS.K", "H22-18.ENSK1.K")


@dataclass(frozen=True)
class Cand:
    name: str
    old: str  # прежняя версия (строка ворот, dev-ряд)
    base: WG.Cand  # `lgbm_h22g`: ансамбль H22-11.ENS (ряд, проверенный dev-ряд, М17 dev)
    k1: bool  # слой K1 поверх (H22-18)
    old_dev: tuple  # (каталог, файл) прежнего dev-ряда версии — вложение со старым календарём
    m17_old_dev: float  # М17 dev прежней версии (задание: 0,434459; 0,417269)

    @property
    def needs_mon(self) -> bool:
        return self.base.needs_mon

    @property
    def refs(self) -> tuple:
        return self.base.refs


CANDS = {
    "H22-11.ENS.K": Cand("H22-11.ENS.K", "H22-11.ENS", WG.CANDS["H22-11.ENS"], False, ("h22c", "MON_ALL.h22.dev.parquet"), 0.434459),
    "H22-18.ENSK1.K": Cand("H22-18.ENSK1.K", "H22-18.ENSK1", WG.CANDS["H22-11.ENS"], True, ("h22k", "H22-18.ENSK1.h22.dev.parquet"), 0.417269),
}


@dataclass(frozen=True)
class Paths:
    """Пути записи и чтения выходов одного кандидата; в тестах — tmp_path."""
    cand: Cand
    vorota_csv: Path = REPO / "docs/plany/lgbm/VOROTA.csv"
    doc_root: Path = REPO / "docs/plany/lgbm/vorota"
    data_dir: Path = REPO / "data/regen/gl3v_lgbm/h22m"
    ref_root: Path = REPO / "data/regen/gl3v_lgbm"
    cal_file: Path = CAL_PIT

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
    def result_md(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.md"

    @property
    def result_csv(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.csv"

    @property
    def final_ref(self) -> Path:
        """Ключи dev-части результата ворот — новый dev-ряд версии."""
        return self.dev_series

    @property
    def old_dev_ref(self) -> Path:
        return self.ref_root / self.cand.old_dev[0] / self.cand.old_dev[1]

    @property
    def table(self) -> Path:
        return self.doc_dir / "DEV_RAZLOZHENIE.csv"

    def ref(self, label: str) -> Path:
        return next(self.ref_root / d / f for lb, d, f in self.cand.refs if lb == label)
