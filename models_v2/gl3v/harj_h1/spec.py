"""HARJ-H1: лестница HAR-J снизу, h = 1 (карточка `docs/plany/harj/LESTNICA_SNIZU.md`, разд. 2.1, 3, приложение). Состав ступеней, меры сложности, допуск, пути, sha.

Карточка записана до счёта и закоммичена (8314e2ffc); порядок ступеней, фильтр 1а/1б, правило выбора здесь не меняются: тест сверяет `STEPS` с машиночитаемым приложением карточки.
Цель и коридор — слова владельца (`ZHURNAL.md`, блок 1): h1 ≤ 0,480, коридор 0,456–0,480. Ворота — М17 full ≤ цели (без буфера).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
CARD = ROOT / "docs/plany/harj/LESTNICA_SNIZU.md"
DOCS = ROOT / "docs/plany/harj/H1"
OUT = ROOT / "data/regen/gl3v/HARJ/H1"
H, TEAM, CYCLE, PFX = 1, "HARJ", "LS-H1", "LS.H1"
GOAL, CORRIDOR = 0.480, (0.456, 0.480)
LAST_YEAR, DEV_YEARS, FULL_YEARS = 2025, tuple(range(2017, 2022)), tuple(range(2017, 2026))
ANCHOR0 = 2017
TOL_REPRO, TOL_REC = 1e-9, 5e-7  # ряды воспроизводятся до 1e-9; записанное в карточке число — округлено до 6 знаков
SAVED = ROOT / "data/regen/gl3v"
ESTIMATES = {2: (3, 5), 1: (5, 9)}  # якорей на dev / full при переоценке раз в k лет


@dataclass(frozen=True)
class Step:
    n: str  # 1а 1б 1в 2 3 4 5 6 (латиницей: 1a 1b 1v)
    form: str  # lvl | sqrt | ln
    kal: str  # none | sig | KL1
    svob: str  # pool | fe
    k: int
    skachki: int
    wm: int
    param: int
    formula: str
    ozhid: str  # слова карточки: «записано x» или «оценка a–b»
    mine: bool  # считается этим кодом и регистрируется (карточка: «считать»)
    saved_id: str = ""  # у готовых ступеней — запись реестра / ряд проекта

    @property
    def name(self) -> str:
        return f"H1-{self.n}"

    @property
    def id(self) -> str:
        return f"{PFX}.{self.n}" if self.mine else self.saved_id

    @property
    def estimates(self) -> tuple:
        return tuple(self.param * a for a in ESTIMATES[self.k])

    @property
    def has_hj(self) -> bool:
        return self.skachki >= 1  # d, w, m есть у всех форм; скачок — столбцы J

    @property
    def fields(self) -> tuple:
        return (self.form, self.kal, self.svob, self.k, self.skachki, self.wm)


STEPS = (
    Step("1a", "lvl", "none", "pool", 2, 1, 0, 5, "RV_{t+1} = α + β·(RV^d, RV^w, RV^m) + γJ_t, F = ŷ (фильтр)", "оценка 0,37–0,50", True),
    Step("1b", "sqrt", "none", "pool", 2, 1, 0, 5, "√RV_{t+1} = α + β·√(…) + γ√J_t, F = ŷ² (фильтр)", "оценка 0,38–0,46", True),
    Step("1v", "ln", "none", "pool", 2, 1, 0, 5, "ln RV_{t+1} = α + β_d d + β_w w + β_m m + γ ln J_t, F = exp(ŷ)", "записано 0,421720", False, "T1s4.h1.R1.KL0"),
    Step("2", "ln", "sig", "pool", 2, 1, 0, 6, "F = exp(ŷ + σ̂²/2)", "записано 0,375446", False, "T1s5.h1.K1.KL0"),
    Step("3", "ln", "sig", "fe", 2, 1, 0, 22, "α → α_i (17 свободных членов); σ̂² с p = 4 + 17", "оценка 0,372–0,378", True),
    Step("4", "ln", "KL1", "fe", 2, 1, 0, 22, "F = c_d · exp(ŷ), c_d — КЛ1 по закрытым парам", "оценка 0,372–0,377", True),
    Step("5", "ln", "KL1", "fe", 1, 1, 0, 22, "якоря 2017…2025 (k = 1)", "оценка 0,372–0,376", True),
    Step("6", "ln", "KL1", "fe", 1, 5, 0, 26, "точная: пять столбцов скачков, `T1-FULL-FINAL` + КЛ1", "записано 0,373703", False, "T1-FULL-FINAL+KAL.HARJ.KL1"),
)
BY_N = {s.n: s for s in STEPS}
MINE = tuple(s for s in STEPS if s.mine)
# Записанные в карточке числа готовых ступеней (контроль воспроизведения; источник — FIX_h1.json, S5, раздел 2.1 карточки).
RECORDED = {"1v": {"full": 0.421720, "dev": 0.303623}, "2": {"full": 0.375446, "dev": 0.284095}, "6": {"full": 0.373703, "dev": 0.283611}}
PATH_ENDS = {"exact_noKL_full": 0.4204317, "R9_full": 0.3703076, "K1E1_full": 0.376270}  # раздел 4 карточки


def expectation(s: Step) -> tuple:
    """Ожидание карточки: (нижняя, верхняя) граница М17 full; у «записано x» обе равны x."""
    txt = s.ozhid.replace(",", ".").replace("–", " ").split()
    nums = [float(t) for t in txt if t.replace(".", "", 1).isdigit()]
    return (nums[0], nums[-1])


def expectation_hit(s: Step, q: float) -> bool:
    lo, hi = expectation(s)
    return abs(q - lo) <= TOL_REC if s.ozhid.startswith("записано") else lo <= q <= hi


def series_path(n: str, window: str) -> Path:
    return OUT / f"LS.h{H}.{n}.{window}.parquet"


def code_files() -> list:
    d = Path(__file__).parent
    base = [d / n for n in ("spec.py", "calc.py", "metr.py", "walk.py", "reg.py")]
    return base + [G / "t1s5/calc.py", G / "t1/fit.py", G / "t1/engine.py", G / "kal/pit.py", G / "common/evalq.py", G / "common/m17.py"]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.name.encode() + b":" + p.read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def inputs_sha() -> str:
    """Входы: sha панели диссертации и конфигурации (`engine.data_sha`) + sha готовых рядов контролей."""
    from models_v2.gl3v.t1 import engine  # noqa: PLC0415

    h = hashlib.sha256(engine.data_sha().encode())
    for p in saved_files():
        h.update(p.name.encode() + b":" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def saved_files() -> list:
    t1 = SAVED / "T1"
    return [t1 / f"{n}.parquet" for n in ("T1s4.R1.KL0.dev.h1", "T1s4.R1.KL1.full.h1", "T1s5.K1.KL0.dev.h1", "T1s5.K1.KL0.full.h1", "T1-FULL-FINAL_h1", "T1s5.Z.K1E1.KL0.full.h1")] + [
        SAVED / "KAL/KAL.HARJ.KL1.dev.h1.parquet", SAVED / "KAL/KAL.HARJ.KL1.full.h1.parquet", SAVED / "UPR11/UPR11.HJ1.R9.full.parquet"]


def params_sha(s: Step) -> str:
    d = {"fields": list(s.fields), "param": s.param, "formula": s.formula, "filter": "mean-of-train outside [min,max]" if s.form != "ln" else "none"}
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
