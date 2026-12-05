"""Кандидаты, окна и пути ворот full для `H22-60.BAG` и `H22-60.BAGK1` (лист В18-BAGF). Определение версий — `lgbm_h22bag.define` (B = 16, 2 % дат, зерно 1000·b + seed), не меняется."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as DF, store
from models_v2.gl3v.lgbm_h22m import window as WM

REPO = WM.REPO
GOAL = WM.GOAL  # 0,850: ворота «М17 full ≤ цели»
DEV_TOL, M17_TOL = 1e-12, 6e-7  # dev-equal: max |Δ ln F|; М17 dev печатается в отчётах с шестью знаками
FORBIDDEN_FROM = WM.FORBIDDEN_FROM  # 2026-03-02: строки и бары с этой даты и позже не читаются
CUTS = {"dev": data.CUT["dev"], "full": data.CUT["full"]}  # 2021-12-31; 2026-02-27 (последняя дата панели full)
YEARS_DEV, YEARS_FULL = DF.YEARS, tuple(range(2017, 2026))
# Шаги, которые ворота обучают сами: 2022–2025 и 2021 — у шага 2021 на full есть строки декабря 2021 с t⁺ в 2022 (их нет в dev-рядах): 5 шагов × 96 = 480
TRAIN_YEARS = (2021, 2022, 2023, 2024, 2025)
N_MODELS = len(DF.MEMBERS) * len(TRAIN_YEARS) * len(DF.SEEDS) * DF.B


@dataclass(frozen=True)
class Cand:
    name: str
    k1: bool  # слой K1 поверх ряда BAG
    k_name: str  # версия `.K` пакета `lgbm_h22m`: её среда слоёв (и K1) — те же, что у действующих ворот
    dev_ref: str  # проверенный dev-ряд версии в `data/regen/gl3v_lgbm/h22bag/` (запись `lgbm_h22bag --table`)
    m17_dev: float  # М17 dev из `BAG_B_sravnenie.csv` (OTCHET_V17_BAG.md)


CANDS = {
    "H22-60.BAG": Cand("H22-60.BAG", False, "H22-11.ENS.K", "BAG_ALL.h22.dev.parquet", 0.459742),
    "H22-60.BAGK1": Cand("H22-60.BAGK1", True, "H22-18.ENSK1.K", "BAGK1_ALL.h22.dev.parquet", 0.442653),
}


@dataclass(frozen=True)
class Paths:
    """Пути чтения и записи одной версии; в тестах — tmp_path."""
    cand: Cand
    vorota_csv: Path = REPO / "docs/plany/lgbm/VOROTA.csv"
    doc_root: Path = REPO / "docs/plany/lgbm/vorota"
    dev_dir: Path = store.OUT  # 480 рядов dev и проверенные dev-ряды версий
    full_dir: Path = store.OUT / "full"  # ряды обучений ворот (шаги 2021–2025), по одному файлу на модель
    gate_dir: Path = store.OUT / "vorota"  # отметки, замки, ряды full
    cal_file: Path = WM.CAL_PIT

    @property
    def doc_dir(self) -> Path:
        return self.doc_root / self.cand.name

    @property
    def marker(self) -> Path:
        return self.gate_dir / f"DEV_EQUAL_OK.{self.cand.name}.json"

    @property
    def lock(self) -> Path:
        return self.gate_dir / f"GATE_STARTED.{self.cand.name}.lock"

    @property
    def failed(self) -> Path:
        return self.gate_dir / f"GATE_FAILED.{self.cand.name}.txt"

    @property
    def series(self) -> Path:
        return self.gate_dir / f"{self.cand.name}.full.h22.parquet"

    @property
    def dev_ref(self) -> Path:
        return self.dev_dir / self.cand.dev_ref

    @property
    def members(self) -> Path:
        return self.gate_dir / "H22-60.members.full.h22.parquet"

    @property
    def members_meta(self) -> Path:
        return self.gate_dir / "H22-60.members.full.h22.json"

    @property
    def result_md(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.md"

    @property
    def result_csv(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.csv"


LIMIT = pd.Timestamp(FORBIDDEN_FROM)
