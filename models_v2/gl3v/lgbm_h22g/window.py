"""Кандидаты, окна и пути выходов листа В6-H22G. Окна dev / full (ряд F3, границы строк, предикат даты) — `lgbm_h22f.window` без изменений."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22f.window import BASE_M17_FULL, BASE_TOL, CUT_DEV, DEV, FORBIDDEN_FROM, FULL, LAST, FIRST, Window  # noqa: F401

REPO = Path(__file__).resolve().parents[3]
GOAL = 0.850  # цель М17 full для h22 (OBSHCHEE.md), «≤»
MON_DEV = "data/regen/gl3v/T3/T3c11.M22.h22.s{}.parquet"  # ряд MON на dev (лист H22C: `lgbm_h22a.load.build_frame`)
MON_FULL = "data/regen/gl3v/T4/T4K3.MON.full.h22.s{}.parquet"  # тот же cfg M22 на шагах 2017–2026 (`models_v2/gl3v/t4k3/mon_full.py`)
# sha256 файлов MON full по байтам (посчитаны 04.12.2026; значения не читались). Ворота сверяют их до чтения строк.
MON_FULL_SHA = {42: "ad986154564813077ba8f0620766446120799a2858f115e6a3594a21cc8084e3",
                43: "a28924073ad95fafb53017da9ffcaef502d4ffe66b8a9991aeca2b7dec76b9b0",
                44: "30167c321a45aa0775630e7327704aa6b0a82801c18084c203e56c7c73ed2fe5"}
CAL_DAYS, CAL_EXPS = "data/calendar/torgovye_dni_moex.csv", "data/calendar/expirations.csv"
USE_CAL = True  # календарь вошёл в S4 на dev (условие слагаемого выполнено, OTCHET_V5_H22C.md); побитное равенство с рядами h22c это проверяет
ENS_W = 0.5  # вес MON, записан до счёта (H22-11)


@dataclass(frozen=True)
class Cand:
    name: str
    needs_mon: bool
    final: str  # метка финального ряда
    refs: tuple  # ((метка, каталог ряда, файл), …) проверенные dev-ряды; финальный — последним
    m17_dev: float  # М17 dev из OTCHET_V5_H22C.md (сверка dev-equal, допуск 6e-7)


CANDS = {
    "H22-11.ENS": Cand("H22-11.ENS", True, "ENS", (("ENS", "h22c", "MON_ALL.h22.dev.parquet"),), 0.434459),
    "H22-10.S4": Cand("H22-10.S4", False, "S4", (("S3", "h22a", "F3_S3.h22.dev.parquet"), ("CAP", "h22c", "CAP.h22.dev.parquet"), ("S4", "h22c", "S4.h22.dev.parquet")), 0.492489),
}


@dataclass(frozen=True)
class Paths:
    """Пути записи и чтения выходов одного кандидата; в тестах — tmp_path."""
    cand: Cand
    vorota_csv: Path = REPO / "docs/plany/lgbm/VOROTA.csv"
    doc_root: Path = REPO / "docs/plany/lgbm/vorota"
    data_dir: Path = REPO / "data/regen/gl3v_lgbm/h22g"
    ref_root: Path = REPO / "data/regen/gl3v_lgbm"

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
    def result_md(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.md"

    @property
    def result_csv(self) -> Path:
        return self.doc_dir / "VOROTA_REZULTAT.csv"

    def ref(self, label: str) -> Path:
        return next(self.ref_root / d / f for lb, d, f in self.cand.refs if lb == label)

    @property
    def final_ref(self) -> Path:
        return self.ref(self.cand.final)


def mon_rel(win: Window, seed: int) -> str:
    return (MON_FULL if win.name == "full" else MON_DEV).format(seed)


assert SEEDS == (42, 43, 44)
