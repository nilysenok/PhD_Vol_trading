"""T1S6 (лист HJ5): HAR-J h = 5, свободный член по геометрическому долгому уровню бумаги m_{i,t} (карточка `RAZBOR_9/LIST_HJ5.md`).
Спецификация, идентификаторы, пути, sha. Единственное определение уровня: расширяющееся среднее ln(RV + ε) по дням s ≤ t бумаги, ≥ LMIN дней."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from models_v2.gl3v.t1s4 import s4_spec as S4

ROOT, G, OUT = S4.ROOT, S4.G, S4.OUT
DOCS = ROOT / "docs/otchety/gl3v/T1/S6"
CARD = ROOT / "docs/otchety/gl3v/RAZBOR_9/LIST_HJ5.md"
PFX, CYCLE, H, NAME = "T1S6.h5.", "S6", 5, "Cjg"
CTRL_ID = f"{PFX}CjgP"
EPS, LMIN = 1e-10, 125  # ε как в FINAL; LMIN как у S2 (полгода)
BASE_REGS = S4.BASE_REGS  # d, w, m, ln J_t (Cjfe)
KLS = S4.S3.COMMON  # КЛ1, КЛ2, КЛ3, КЛ6, КЛ6b
N_PERM, SEED_PERM = 20, 20261129
GOAL = S4.GOALS[H]
EXACT, FINAL_ID, CJFE_ID = S4.EXACT, S4.FINAL_ID, "T1S4.h5.Cjfe"
POTOLOK_N = 20
SPEC_TEXT = (f"m_{{i,t}} = mean_{{s<=t}} ln(RV_{{i,s}}+{EPS}); LMIN={LMIN}; regs=m,{','.join(BASE_REGS)}; het=pool; OLS sklearn; "
             f"refit=yearly diss; KL={','.join(KLS)}; perm=within-year ticker permutation of m, n={N_PERM}, seed={SEED_PERM}")
CODE_FILES = ("spec.py", "calc.py", "run.py", "tables.py")
EXT = S4.EXT + tuple(f"t1s4/{n}" for n in ("s4_spec.py", "s4_tables.py"))


@dataclass(frozen=True)
class Spec:
    """level: m — уровень m_{i,t} в регрессорах, общий свободный член (Cjg); dummies — 17 свободных членов (= Cjfe); none — общий свободный член без уровня (= P1)."""
    level: str = "m"
    kls: tuple = KLS


HET = {"m": "pool", "dummies": "fe", "none": "pool"}


def n_slopes(sp: Spec) -> int:
    return len(BASE_REGS) + (1 if sp.level == "m" else 0)


def n_params(sp: Spec, kl: str) -> int:
    """Наклоны + свободные члены (17 у dummies, иначе 1) + калибровка (КЛ0 — 0)."""
    return n_slopes(sp) + (17 if sp.level == "dummies" else 1) + (0 if kl == "KL0" else 1)


def ids_of() -> list:
    return [f"{PFX}{NAME}.KL0"] + [f"{PFX}{NAME}.{v}" for v in KLS]


def full_id(kl: str) -> str:
    return f"{PFX}{NAME}.full.{kl}"


def series_path(kl: str, window: str, name: str = NAME):
    return OUT / f"T1s6.{name}.{kl}.{window}.h{H}.parquet"


def code_sha() -> str:
    d = G / "t1s6"
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def spec_sha() -> str:
    return hashlib.sha256(SPEC_TEXT.encode()).hexdigest()


def data_sha(p) -> str:
    """sha панели (дата, бумага, RV, скачок): в ключ регистрации."""
    import pandas as pd
    h = pd.util.hash_pandas_object(p[["date", "ticker", "rv", "jump"]], index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()


def params_sha(p) -> str:
    """Ключ регистрации: карточка + спецификация (определение m, LMIN, ε, расписание) + данные."""
    return hashlib.sha256(f"{card_sha()}:{spec_sha()}:{data_sha(p)}".encode()).hexdigest()
