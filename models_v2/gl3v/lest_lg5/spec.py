"""Лестница LG5 (LightGBM h5), критерий В2 (Ж-346, Ж-347): состав ступеней, id, пути, хэши. Без импорта xgboost/torch (модуль читают и обучение, и оценка).

Карточка до счёта — `docs/plany/lestnicy/LG5/LESTNICA.md` (разд. 4, 14, 15). Состав и порядок ступеней записаны там и здесь не меняются. Закрытые модули только импортируются.
Пороги В2 (`LIM_PCT`, `MIN_TICKERS`, `MIN_YEARS`, `CRISIS`, `GATE_WINDOW`) читаются из `upr8/spec.py` в `decide.py`, не копируются.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
CARD = ROOT / "docs/plany/lestnicy/LG5/LESTNICA.md"
REZ = ROOT / "docs/plany/lestnicy/LG5/rezultat"
OUT = ROOT / "data/regen/gl3v/LEST/LG5"
TSELI = ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv"
H, SEEDS, REFIT = 5, (42, 43, 44), 2
TEAM, CYCLE = "LEST", "LEST-B2"
LAST_YEAR = 2025  # выборка 2026 не открывается: даты после 31.12.2025 — отказ
DEV_YEARS, FULL_YEARS = tuple(range(2017, 2022)), tuple(range(2017, 2026))
GATE_FACTOR = 0.97  # буфер 3 % (Ж-341)
GROUP_SIZE = {"G5": 5, "G8": 8, "G12": 12, "F15": 15}
UPR8 = G / "upr8"
REC = ROOT / "data/regen/gl3v/UPR8"  # записанные ряды UPR8 (только чтение): контроль воспроизведения


@dataclass(frozen=True)
class Struct:
    """Структура ступени: группа признаков, число деревьев, листьев (None — как у базы, 8); K-id — id варианта с калибровкой, rec — прежний ряд UPR8 (контроль)."""
    sid: str
    cols: str
    n: int
    leaves: int | None
    k_id: str
    rec: str | None = None

    @property
    def n_leaves(self) -> int:
        return self.leaves or 8

    @property
    def lam(self) -> int:
        return self.n * self.n_leaves

    @property
    def p(self) -> int:
        return GROUP_SIZE[self.cols]

    def zero_id(self) -> str:
        return f"LG5L.{self.sid}.0"


# таблица § 4 карточки; порядок = порядок обхода снизу вверх (ключ p, Λ); `.0` ниже `.K`
STRUCTS = (Struct("A1", "G5", 100, 2, "LG5L.A1.K"), Struct("A2", "G8", 100, 2, "LG5L.A2.K"), Struct("A3", "G12", 100, 2, "LG5L.A3.K"),
           Struct("A4", "G12", 100, 4, "LG5L.A4.K"), Struct("A5", "G12", 175, 4, "LG5L.A5.K"),
           Struct("A5b", "F15", 250, 4, "UPR8.LG5.L4", "UPR8.LG5.L4"), Struct("A6", "F15", 175, 6, "UPR8.LG5.C1", "UPR8.LG5.C1"),
           Struct("A6b", "F15", 150, 8, "LG5L.A6b.K"), Struct("A7", "F15", 175, None, "UPR8.LG5.GF175", "UPR8.LG5.GF175"))
BY_SID = {s.sid: s for s in STRUCTS}
NEW_IDS = tuple(i for s in STRUCTS for i in ((s.zero_id(), s.k_id) if s.k_id.startswith("LG5L.") else (s.zero_id(),)))  # 12 + 3 = 15


def stages() -> list:
    """Ступени (sid, вариант '0' | 'K', id) в порядке обхода снизу вверх."""
    return [(s.sid, v, s.zero_id() if v == "0" else s.k_id) for s in sorted(STRUCTS, key=lambda s: (s.p, s.lam)) for v in ("0", "K")]


def raw_path(sid: str, seed: int) -> Path:
    return OUT / f"LG5L.{sid}.raw.s{seed}.parquet"


def cal_path(sid: str, seed: int) -> Path:
    return OUT / f"LG5L.{sid}.K.s{seed}.parquet"


def goal() -> float:
    """Цель LightGBM h = 5 из `COVERAGE/TSELI_12.csv` (строка «LightGBM, h=5», формат «0,8000»)."""
    with open(TSELI, newline="", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["Модель"] == "LightGBM" and r["h"] == "h=5")
    return float(row["Цель"].replace(",", "."))


def gate() -> float:
    """Порог ворот: 0,97 × цель (граница включительно), округление до 6 знаков (0,776)."""
    return round(GATE_FACTOR * goal(), 6)


def check_date_limit(dates) -> None:
    """Отказ при любой дате после 31.12.2025 (выборка 2026 не открывается)."""
    import pandas as pd
    mx = pd.to_datetime(pd.Series(dates)).max()
    if pd.notna(mx) and mx.year > LAST_YEAR:
        raise SystemExit(f"дата {mx.date()} позже 31.12.{LAST_YEAR}: выборка 2026 не открывается")


def sha_files(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=str):
        h.update(Path(p).name.encode() + Path(p).read_bytes())
    return h.hexdigest()


CODE_FILES = ("spec.py", "series.py", "regis.py", "calc.py", "decide.py")
EXT = ("t3s4/fit.py", "t3s3/fit.py", "t3s2/fit.py", "t3s2/spec.py", "t3/eng.py", "kal/calc.py", "kal/pit.py", "kal/evalu.py", "kal/spec.py", "t2s4/sel.py", "common/m17.py",
       "common/m17_table.py", "common/evalq.py", "stat/core.py", "upr8/evalr.py", "upr8/spec.py", "common/reestr.py")


def code_sha() -> str:
    me = Path(__file__).parent
    h = hashlib.sha256()
    for n in CODE_FILES:
        h.update(f"{n}:".encode() + (me / n).read_bytes())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def params_sha(s: Struct, variant: str) -> str:
    return hashlib.sha256(json.dumps({**asdict(s), "variant": variant, "seeds": SEEDS, "refit": REFIT, "train": "fit"}, sort_keys=True).encode()).hexdigest()


@functools.lru_cache(maxsize=1)
def inputs_sha() -> str:
    """Хэш входов: данные обучения (`t3.keys.data_sha`) и ряды базы K2 и точной R2 (читаются)."""
    from models_v2.gl3v.t3 import keys
    refs = [ROOT / f"data/regen/gl3v/T3/T3S4.h5.K2.h5.s{s}.parquet" for s in SEEDS] + [ROOT / f"data/regen/gl3v/T3/T3S4.h5.K2.full.h5.s{s}.parquet" for s in SEEDS]
    refs += [ROOT / f"data/regen/gl3v/T3/T3S2.R2.h5.s{s}.parquet" for s in SEEDS] + [ROOT / f"data/regen/gl3v/T3/T3S2.R2.full.h5.s{s}.parquet" for s in SEEDS]
    return hashlib.sha256((keys.data_sha() + sha_files(refs)).encode()).hexdigest()
