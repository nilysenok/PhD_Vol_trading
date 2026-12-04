"""HARJ-ITOG: итоговый пакет выбранной спецификации `K5.k1-N-W6` (блок 3 владельца, `docs/plany/harj/ZHURNAL.md`). Только константы, пути и sha; счёт — в соседних файлах `it_*.py`.
Чужие пакеты (`harj_k3`, `harj_k5`, `harj_h1`, `harj_h5`, `harj22`) только импортируются."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.harj_k3 import k3_spec as S3
from models_v2.gl3v.harj_k5 import k5_spec as S5

ROOT = S3.ROOT
PKG = Path(__file__).parent
DOCS = ROOT / "docs/plany/harj/ITOG"
RYADY = DOCS / "ryady"
OUT = ROOT / "data/regen/gl3v/HARJ/ITOG"
REGISTRY = None  # None — боевой реестр; тесты подменяют путь
TEAM, CYCLE = "HARJ", "ITOG"
HORIZONS, TICKERS = S3.HORIZONS, S3.TICKERS
TARGET, CORRIDOR = S3.TARGET, S3.CORRIDOR
GOAL_2019 = S3.GOAL_2019
CORRIDOR_2019 = {1: (0.282, 0.312), 5: (0.392, 0.434), 22: (0.433, 0.479)}  # ±5 % цели 2019, слова задания (три знака)
YEARS = tuple(range(2017, 2026))
DEV_YEARS = S3.DEV_YEARS
SELECTED = S5.BY_ID["K5.k1-N-W6"]
FORMULA26 = S3.BY_N["S1"]
SEL_ID, F26_ID = SELECTED.id, FORMULA26.id
T2019_ID = {SEL_ID: SEL_ID + ".T2019", F26_ID: F26_ID + ".T2019"}
# цели таблицы 3.2 диссертации по годам 2017–2025 (задание, п. 2)
YEAR_GOAL = {1: (0.251, 0.381, 0.297, 0.423, 0.270, 1.191, 0.436, 0.399, 0.672),
             5: (0.273, 0.447, 0.413, 0.530, 0.305, 3.026, 0.476, 0.507, 0.683),
             22: (0.297, 0.429, 0.456, 1.076, 0.460, 3.635, 0.469, 0.601, 0.677)}
TRAIN_START, TRAIN_END = "2014-01-01", "2017-12-31"  # отдельный прогон 2019: дата пары и дата цели
VAL_YEAR, TEST_YEAR = 2018, 2019
# устойчивость: как в `harj22` (карточка UPR8): блок 44 (h = 22 у `mean_block`), seed 2811, B = 9999
BOOT_H, BOOT_SEED, BOOT_B = 22, 2811, 9999
EXACT_PARAMS = {1: 26, 5: 21, 22: 20}  # параметров на якорь у точных версий (H1/STUPENI.csv, H5/STUPENI.csv, H22/USTOYCHIVOST.md, разд. 7)
EXACT_ID = {1: "T1-FULL-FINAL+КЛ1", 5: "T1c10.E1+КЛ1", 22: "UPR8.HJ22.N1"}
EXACT_M17 = {1: 0.3737, 5: 0.6334, 22: 0.8953}
F26_M17 = {1: 0.4229, 5: 0.7637, 22: 0.9306}


def in_corridor(x: float, h: int, goal2019: bool = False) -> bool:
    lo, hi = (CORRIDOR_2019 if goal2019 else CORRIDOR)[h]
    return lo <= x <= hi


def code_files() -> list:
    """Счётный код отдельного прогона 2019: его файл и спецификации/движок, на которых он стоит (команды, тексты и таблицы в хэш не входят)."""
    return [PKG / "it_spec.py", PKG / "it_t2019.py", S5.PKG / "k5_spec.py", S3.PKG / "k3_spec.py", S3.PKG / "k3_dvizhok.py"]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.name.encode() + b":" + p.read_bytes())
    return h.hexdigest()


def params_sha(st, h: int) -> str:
    d = {"id": T2019_ID[st.id], "h": h, "fields": list(st.fields), "per_ticker": True, "train": [TRAIN_START, TRAIN_END], "test": TEST_YEAR, "n_min": S3.N_MIN}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
