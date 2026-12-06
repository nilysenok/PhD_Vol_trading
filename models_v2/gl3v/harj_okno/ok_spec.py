"""HARJ-OKNO: константы и клетки окон (карточка `docs/plany/harj/OKNO/KARTOCHKA.md`, до счёта). Спецификация K11.Jl15 без изменений; меняется только окно оценки (`okno_let`).
Движок `harj_pod` не правится: порог допуска 100 пар (отступление карточки) ставится на время вызова подменой `pd_spec.N_MIN` (см. `ok_raschet`)."""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.harj_gl3 import g3_konst as K
from models_v2.gl3v.harj_itog2 import i2_spec as S2
from models_v2.gl3v.harj_pod import pd_spec as P

ROOT = P.ROOT
PKG = Path(__file__).parent
DOCS = ROOT / "docs/plany/harj/OKNO"
OUT = ROOT / "data/regen/gl3v/HARJ/OKNO"
POD_SCHET = ROOT / "docs/plany/harj/POD/SCHET.json"
HORIZONS, YEARS, LIMIT = K.HORIZONS, K.YEARS, K.LIMIT  # (1, 5, 22); 2017–2025; 03.02.2026
YEARS_B = YEARS + (K.YEAR_2026,)
N_MIN_OKNO = 100  # порог допуска карточки (отступление записано до счёта); движок — 250
DATA_START = pd.Timestamp("2014-06-09")  # начало данных: расширяющееся окно OK.RAS
BASE = "OK.W55"
WINDOWS = (("OK.W1", 1.0, "1 год"), ("OK.W15", 1.5, "1,5 года"), ("OK.W2", 2.0, "2 года"), ("OK.W3", 3.0, "3 года"), ("OK.W4", 4.0, "4 года"),
           ("OK.W55", 5.5, "5,5 года"), ("OK.RAS", None, "расширяющееся"))
IDS = tuple(w[0] for w in WINDOWS)
SHORT = ("OK.W1", "OK.W15", "OK.W2")
CORE_COLS = ["date", "ticker", "rv", "f", "tp", "repl", "step", "n_train", "anchor", "f_nof"]
STATUS = "# статус: справочный счёт (не отбор); разработка; данные до 03.02.2026; отложенная выборка не открывалась; базовая K11.Jl15 не заменяется"


def cell_of(wid: str) -> P.Cell:
    """Клетка окна: K11.Jl15 с заменой `okno_let` (None — расширяющееся); id окна."""
    w = next((x for x in WINDOWS if x[0] == wid), None)
    if w is None:
        raise KeyError(f"окно {wid!r} не из карточки")
    return dataclasses.replace(S2.cell(), id=wid, okno_let=w[1])


def label(wid: str) -> str:
    return next(x[2] for x in WINDOWS if x[0] == wid)


def series_path(wid: str, h: int, kind: str) -> Path:
    """kind: full | y2026 (ряды .parquet), test (отдельный прогон 2019), test_info (.json границ обучения)."""
    name = {"full": f"{wid}.h{h}.full.parquet", "y2026": f"{wid}.h{h}.y2026.parquet", "test": f"{wid}.T2019_h{h}.parquet", "test_info": f"{wid}.T2019_h{h}.info.json"}[kind]
    return OUT / name


def sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha() -> str:
    hh = hashlib.sha256()
    for p in sorted(PKG.glob("ok_*.py")):
        hh.update(p.name.encode() + b":" + p.read_bytes())
    return hh.hexdigest()
