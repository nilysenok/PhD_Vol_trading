"""T1S3 (лист Р5-HJS3): систематическая абляция HAR-J h = 1 от сильнейшей версии (карточка `T1/S3/S3_CARD.md`): компоненты, спецификации, идентификаторы, sha."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace

from models_v2.gl3v.t1s import s_spec as S0
from models_v2.gl3v.t1s2 import s2_spec as S2

ROOT, G, OUT = S0.ROOT, S0.G, S0.OUT
DOCS = ROOT / "docs/otchety/gl3v/T1/S3"
CARD = DOCS / "S3_CARD.md"
PFX, CYCLE, H = "T1-S3-", "S3", 1
GOAL, EXACT, COMMON = S0.GOALS[H], S0.EXACT, S0.COMMON
S1_ID, K6_ID = "T1S.S1", "T1U.K6x0"  # текущая простейшая (55) и контроль «без скачков» (ряды FIX, h = 1, КЛ1)
POTOLOK_N = 100
FINAL_REGS = ("d", "w", "m", "J0", "J1", "J2", "J3", "J4")  # J0…J4 — столбцы `t1.feat.JB` (ln J_t, ln J^ann, J_{t−1}, J_{t−5}, J_{t−22})
JB_COL = {"J0": 0, "J1": 1, "J2": 2, "J3": 3, "J4": 4}
CALIB0 = {"KL0": 0}
CODE_FILES = ("s3_spec.py", "s3_calc.py", "s3_tables.py", "s3_run.py")
EXT = S2.EXT + tuple(f"t1s2/{n}" for n in ("s2_spec.py", "s2_calc.py", "s2_tables.py"))
REMOVE = {"Ad": "d", "Aw": "w", "Am": "m", "Aj0": "J0", "Aj1": "J1", "Aj2": "J2", "Aj3": "J3", "Aj4": "J4"}
SINGLES = tuple(REMOVE) + ("Bp",)  # единичные абляции от FINAL; Z собирается только из них
REFS = ("Cj", "Dd")  # Cj — классическая компактная HAR-J (ABD 2007); Dd — S1 без дневного члена
WHAT = {"Ad": "без дневного члена d", "Aw": "без недельного члена w", "Am": "без месячного члена m", "Aj0": "без ln J_t", "Aj1": "без ln J^ann_t",
        "Aj2": "без ln J_{t−1}", "Aj3": "без ln J_{t−5}", "Aj4": "без ln J_{t−22}", "Bp": "общий свободный член вместо 17 (скачки сохранены)",
        "Cj": "классическая компактная HAR-J: d, w, m, один скачок ln J_t, общий свободный член", "Dd": "S1 без дневного члена (w, m, общий свободный член)"}


@dataclass(frozen=True)
class Spec:
    regs: tuple = FINAL_REGS
    het: str = "fe"  # fe — свой свободный член у каждой из 17 бумаг; pool — общий
    k: int = 1  # шаг переобучения, лет
    kls: tuple = COMMON


STANDALONE = {"Cj": Spec(("d", "w", "m", "J0"), "pool"), "Dd": Spec(("w", "m"), "pool")}


def apply(sp: Spec, comp: str) -> Spec:
    if comp in REMOVE:
        if REMOVE[comp] not in sp.regs:
            raise ValueError(f"{comp}: компонента {REMOVE[comp]} уже нет")
        return replace(sp, regs=tuple(r for r in sp.regs if r != REMOVE[comp]))
    if comp == "Bp":
        return replace(sp, het="pool")
    raise ValueError(f"компонент {comp!r}")


def build(comps: tuple) -> Spec:
    if len(comps) == 1 and comps[0] in STANDALONE:
        return STANDALONE[comps[0]]
    sp = Spec()
    for c in comps:
        sp = apply(sp, c)
    return sp


def name_of(comps: tuple) -> str:
    return comps[0] if len(comps) == 1 else "Z." + "".join(comps)


def comps_of(name: str) -> list:
    return re.findall(r"Aj\d|A[dwm]|Bp", name[2:]) if name.startswith("Z.") else [name]


def ids_of(name: str, sp: Spec) -> list:
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in sp.kls]


def n_params(sp: Spec, kl: str) -> int:
    return len(sp.regs) + (17 if sp.het == "fe" else 1) + CALIB0.get(kl, 1)


def n_components(sp: Spec, kl: str) -> int:
    return len(sp.regs) + (1 if sp.het == "fe" else 0) + (0 if kl == "KL0" else 1)


def series_path(name: str, kl: str, window: str):
    return OUT / f"T1s3.{name}.{kl}.{window}.h{H}.parquet"


def code_sha() -> str:
    d = G / "t1s3"
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
