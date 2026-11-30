"""T1 цикл 10 (HAR-J: h = 22 улучшение и упрощение, h = 5 упрощение; карточка `T1/C10/CARD.md`): идентификаторы, пути, sha кода и карточки, спецификации."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/C10"
CARD = DOCS / "CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX, CYCLE = "T1-C10-", "10"
H22, H5 = 22, 5
GOAL = {H22: 0.900, H5: 0.740}
FINAL_FULL = {H22: 0.9137, H5: 0.6354}  # FINAL h22 (КЛ0), точная h5 (FINAL + КЛ1): FIX_h22.json v0, FIX_h5.json v0
FINAL_CFG = {"timing": "d0", "het": "fe"}  # как B0 цикла 9: К1 + К5a, jump k0, режим diss
DEV_END, LAST_YEAR = pd.Timestamp("2021-12-31"), 2025
SELECT = ("RS1", "Q1", "RSQ")  # порядок простоты (карточка, разд. 4)
EXTRAS = {"RS1": ("s",), "Q1": ("q",), "RSQ": ("s", "q")}
CTRL = ("CL",) + tuple(f"CM-{v}" for v in SELECT) + tuple(f"CU-{v}" for v in SELECT)
J1 = ("J1a", "J1b")  # блок скачков 5 → 1 (разд. 6)
SINGLES5 = ("K1", "E1")  # h = 5 (разд. 7)
KLS = ("KL1", "KL2", "KL3", "KL6", "KL6b")  # `t1s.s_spec.COMMON`: одна общая калибровка
N_DRAWS, SEED, LAG_MARGIN = 20, 20261230, 252
REGS5 = ("d", "w", "m", "J0")  # Cjfe: d, w, m, ln J_t
B_NI = 2000
CODE_FILES = ("c10_spec.py", "c10_feat.py", "c10_eng.py", "c10_ctrl.py", "c10_simp.py", "c10_h5.py", "c10_tables.py", "c10_run.py", "c10_full.py")
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s/s_spec.py", "t1s/s_tables.py", "t1s2/s2_calc.py", "t1s2/s2_tables.py", "t1s3/s3_calc.py", "t1s3/s3_spec.py",
       "t1s4/s4_tables.py", "t1s5/calc.py", "kal/evalu.py", "kal/pit.py", "kal/calc.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py",
       "common/evalq.py", "stat/boot.py", "stat/core.py", "stat/series.py", "t1c8/c8_tables.py", "t1c8/c8_spec.py", "t1c9/c9_vars.py", "t1c9/c9_spec.py")


@dataclass(frozen=True)
class H5Spec:
    """h = 5: регрессоры, свободный член, K1 (σ̂²/2 внутри модели), E1 (общий коэффициент у ln RV^w + ln RV^m), допустимые КЛ правила (24)."""
    regs: tuple = REGS5
    het: str = "fe"
    sig: bool = False
    wm: bool = False
    kls: tuple = KLS


def h5_spec(name: str) -> H5Spec:
    comps = {"K1": ("K1",), "E1": ("E1",), "Z.K1E1": ("K1", "E1"), "Cjfe": ()}[name]
    return H5Spec(sig="K1" in comps, wm="E1" in comps, kls=("KL0",) if "K1" in comps else KLS)


def n_params5(sp: H5Spec, kl: str) -> int:
    """Наклоны + 17 свободных членов + σ̂² (K1) + параметр калибровки (КЛ0 — нет)."""
    return len(sp.regs) - int(sp.wm) + 17 + int(sp.sig) + (0 if kl == "KL0" else 1)


def n_comp5(sp: H5Spec, kl: str) -> int:
    return 1 + (0 if kl == "KL0" else 1)


def n_params22(name: str, kl: str) -> int:
    """h = 22: 3 наклона RV + столбцы скачков (J1: один) + 17 свободных членов + калибровка."""
    return 3 + 1 + 17 + (0 if kl == "KL0" else 1)


def kl_ids(name: str, kls: tuple) -> list:
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in kls]


def dev_items() -> list:
    """Пары dev, регистрируемые до первого счёта: (id, h, роль). Z.K1E1 регистрируется отдельно, перед своим счётом."""
    out = [(PFX + v, H22, "select") for v in SELECT] + [(PFX + c, H22, "control") for c in CTRL]
    out += [(i, H22, "simplify") for n in J1 for i in kl_ids(n, KLS)]
    out += [(PFX + "K1.KL0", H5, "simplify")] + [(i, H5, "simplify") for i in kl_ids("E1", KLS)]
    return out


def full_id(name: str) -> str:
    return f"{PFX}F{name}"


def series_path(name: str, kl: str, window: str, h: int) -> Path:
    return OUT / f"T1c10.{name}.{kl}.{window}.h{h}.parquet"


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
