"""T1 цикл 12 (лист Р7-MR22, HAR-J h = 22): собственный прогноз HAR-J h = 5 как регрессор h = 22 (карточка `T1/C12/CARD.md`). Идентификаторы, пути, sha кода и карточки.

База сравнения — точная версия h22 `T1c10.J1b` (КЛ0, блок скачков — доля скачка за месяц): сохранённый ряд и ряд движка листа совпадают побитно (тест вложения).
Модуль HAR-J h = 5 внутри шага — спецификация `Cjfe` цикла 10 (d, w, m, ln J_t; свободный член бумаги), КЛ0, обучение по тем же закрытым парам шага. Закрытые `t1.*`, `t1c10.*`, `t1s*`, `kal.*` только импортируются."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.t1c10 import c10_spec as S10

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/C12"
CARD, DEC, D0 = DOCS / "CARD.md", DOCS / "decision.json", DOCS / "D0_RETURN.csv"
OUT = ROOT / "data/regen/gl3v/T1"
PFX, CYCLE, TEAM = "T1-C12-", "12", "T1"
H22, H5 = 22, 5
GOAL = 0.900
DEV_END = pd.Timestamp("2021-12-31")
REGS5 = S10.REGS5  # d, w, m, ln J_t: Cjfe
KLS = S10.KLS
VARIANTS = ("A2", "A1")  # порядок простоты: A2 — один регрессор h5, A1 — J1b плюс регрессор h5
CTRL = ("CL",) + tuple(f"CM-{v}" for v in VARIANTS) + tuple(f"CU-{v}" for v in VARIANTS)
N_DRAWS, SEED, LAG_MARGIN = S10.N_DRAWS, S10.SEED, S10.LAG_MARGIN
FACT_COEF_GAP = 0.05  # ступень (б) считается, только если коэффициент возврата J1b ниже факта больше чем на это
CODE_FILES = ("spec.py", "eng.py", "crit12.py", "ret0.py", "tables.py", "run.py")
EXT = ("t1c10/c10_spec.py", "t1c10/c10_feat.py", "t1c10/c10_eng.py", "t1c10/c10_ctrl.py", "t1c10/c10_simp.py", "t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s3/s3_calc.py", "t1s2/s2_calc.py",
       "t1c8/c8_tables.py", "t1c9/c9_vars.py", "t1c9/c9_spec.py", "kal/evalu.py", "kal/pit.py", "kal/calc.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py", "common/evalq.py",
       "stat/boot.py", "stat/core.py", "stat/series.py")


def series_path(name: str, kl: str, window: str) -> Path:
    return OUT / f"T1c12.{name}.{kl}.{window}.h{H22}.parquet"


def kl_ids(name: str) -> list:
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in KLS]


def dev_items() -> list:
    """Пары dev, регистрируемые до счёта: (id, роль). Ряд варианта — пара `<v>.KL0`; её калибровки на собственном ряде; контроли."""
    return [(i, "series" if i.endswith(".KL0") else "calib") for v in VARIANTS for i in kl_ids(v)] + [(PFX + c, "control") for c in CTRL]


def full_id(name: str) -> str:
    return f"{PFX}F{name}"


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
