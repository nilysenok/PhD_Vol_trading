"""T1S7 (лист Р7-SH): дополнительное упрощение HAR-J h = 1 и h = 5 сверх S5 и C10 (карточка `T1/S7/S7_CARD.md`): спецификации, идентификаторы, sha кода и карточки.
Основы (не перезаписываются): h = 1 — `T1S5.h1.Z.K1E1`, h = 5 — `T1c10.E1` + КЛ1. Кандидаты: E2 (один коэффициент у суммы d + w + m), G94 / G80 (один член — ln EWMA RV),
P6 / P3 (свободные члены бумаг → групповые); контроль HAR-RV (без ln J) — отдельной ролью, не кандидат (Ж-317 п. 2)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path

from models_v2.gl3v.t1s import s_spec as S0

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/S7"
CARD = DOCS / "S7_CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX, CYCLE, HS = "T1-S7-", "S7", (1, 5)
GOALS, COMMON = S0.GOALS, S0.COMMON
POTOLOK_N = 50  # карточка, разд. 5: dev ≤ 46 пар, full ≤ 4
FULL_MAX = 4
ANCHOR0, LAST_ANCHOR, DEV_END = 2017, 2025, "2021-12-31"
N_TICKERS = 17
CONTROL = "HARRV"
SINGLES = {1: ("E2", "G94", "G80"), 5: ("E2", "G94", "G80", "P6", "P3")}
BLOCKS, GROUPS = ("E2", "G94", "G80"), ("P6", "P3")  # измерения сочетания (порядок — от простого к сложному не требуется: выбор по (43))
LAMS = {"G94": 0.94, "G80": 0.80}
NGROUPS = {"P6": 6, "P3": 3}
WHAT = {"E2": "один коэффициент у суммы ln RV^d + ln RV^w + ln RV^m", "G94": "один член: ln EWMA RV, λ = 0,94 (вместо d, w, m)", "G80": "один член: ln EWMA RV, λ = 0,80 (вместо d, w, m)",
        "P6": "17 свободных членов бумаг → 6 групповых", "P3": "17 свободных членов бумаг → 3 групповых", CONTROL: "контроль: основа без ln J (HAR-RV)"}
CODE_FILES = ("spec.py", "calc.py", "tables.py", "run.py")
# внешний расчётный код, от которого зависят числа: ряды, КЛ, оценка, правило (42)
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s/s_tables.py", "t1s2/s2_calc.py", "t1s2/s2_tables.py", "t1s3/s3_calc.py", "t1s4/s4_tables.py", "t1s5/calc.py",
       "kal/calc.py", "kal/pit.py", "kal/evalu.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py", "common/evalq.py",
       "stat/boot.py", "stat/core.py", "stat/series.py")
BASE_FILES = {1: {"dev": "T1s5.Z.K1E1.KL0.dev.h1.parquet", "full": "T1s5.Z.K1E1.KL0.full.h1.parquet"},
              5: {"dev": "T1c10.E1.KL1.dev.h5.parquet", "full": "T1c10.E1.KL1.full.h5.parquet"}}  # действующие рекомендованные: ряды читаются, не пересчитываются
BASE_ID = {1: "T1S5.h1.Z.K1E1", 5: "T1c10.E1"}


@dataclass(frozen=True)
class Spec:
    h: int
    rv: str = "d_wm"  # d_wm: d и (w + m) — E1; dwm_sum: один коэффициент у d + w + m — E2; ewma: один член ln EWMA RV
    lam: float | None = None  # λ у ewma
    het: str = "pool"  # pool — общий свободный член; fe — свой у бумаги; grp — групповой (ng групп)
    ng: int = 0
    sig: bool = False  # K1: прибавка σ̂²/2 к ln-прогнозу (только pool)
    jump: bool = True  # False — контроль HAR-RV
    kls: tuple = COMMON
    k: int = 1  # шаг переобучения, лет


def base_spec(h: int) -> Spec:
    """Действующая рекомендованная: h = 1 — Z.K1E1 (общий свободный член, σ̂²/2 внутри, переобучение раз в 2 года); h = 5 — E1 (свободный член бумаги, КЛ по (24), раз в год)."""
    return Spec(1, "d_wm", None, "pool", 0, True, True, ("KL0",), 2) if h == 1 else Spec(5, "d_wm", None, "fe", 0, False, True, COMMON, 1)


def apply(sp: Spec, comp: str) -> Spec:
    if comp == "E2":
        return replace(sp, rv="dwm_sum", lam=None)
    if comp in LAMS:
        return replace(sp, rv="ewma", lam=LAMS[comp])
    if comp in NGROUPS:
        if sp.h != 5:
            raise ValueError(f"{comp}: групповые свободные члены — только h = 5 (на h = 1 свободный член уже общий)")
        return replace(sp, het="grp", ng=NGROUPS[comp])
    if comp == CONTROL:
        return replace(sp, jump=False)
    raise ValueError(f"компонент {comp!r}")


def comps_of(name: str) -> tuple:
    return tuple(re.findall(r"E2|G94|G80|P6|P3", name[2:])) if name.startswith("Z.") else (name,)


def build(h: int, name: str) -> Spec:
    sp = base_spec(h)
    for c in comps_of(name):
        sp = apply(sp, c)
    return sp


def combo_name(comps: tuple) -> str:
    return comps[0] if len(comps) == 1 else "Z." + "".join(comps)


def n_slopes(sp: Spec) -> int:
    """Наклоны: блок RV (d_wm — 2, остальные — 1) + γ при скачке."""
    return (2 if sp.rv == "d_wm" else 1) + int(sp.jump)


def n_intercepts(sp: Spec) -> int:
    return {"pool": 1, "fe": N_TICKERS, "grp": sp.ng}[sp.het]


def n_params(sp: Spec, kl: str) -> int:
    """Наклоны + свободные члены + σ̂² (K1) + параметр калибровки (КЛ0 — нет)."""
    return n_slopes(sp) + n_intercepts(sp) + int(sp.sig) + (0 if kl == "KL0" else 1)


def n_hyper(sp: Spec) -> int:
    """Заданные (не подбираемые) гиперпараметры: λ у EWMA, число групп."""
    return int(sp.rv == "ewma") + int(sp.het == "grp")


def n_components(sp: Spec, kl: str) -> int:
    """Модель + слой КЛ (если есть)."""
    return 1 + (0 if kl == "KL0" else 1)


def refits(k: int) -> int:
    return len(range(ANCHOR0, LAST_ANCHOR + 1, k))


def series_id(h: int, name: str) -> str:
    return f"T1S7.h{h}.{name}"


def pair_id(h: int, name: str, kl: str) -> str:
    return f"{PFX}h{h}-{name}.{kl}"


def full_id(h: int, name: str) -> str:
    return f"{PFX}h{h}-F{name}"


def ids_of(h: int, name: str, sp: Spec) -> list:
    """Пары кандидата: ряд без КЛ и по каждому допустимому варианту КЛ; при калибровке внутри модели (K1) — одна пара `.KL0`."""
    return [pair_id(h, name, "KL0")] + ([] if sp.sig else [pair_id(h, name, v) for v in sp.kls if v != "KL0"])


def series_path(h: int, name: str, kl: str, window: str) -> Path:
    return OUT / f"T1S7.h{h}.{name}.{kl}.{window}.parquet"


def base_path(h: int, window: str) -> Path:
    return OUT / BASE_FILES[h][window]


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
