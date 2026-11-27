"""Спецификация конфигурации T2 цикла 2 (карточка C2 разд. 3): отбор/сжатие признаков, монотонность, регуляризация, цель, уровень.

Отдельно от `spec.Spec` цикла 1 (его поля и sha готовых рядов не меняются).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from models_v2.gl3v.t2.spec import H0

# регуляризация h=22 (карточка C2, разд. 3)
R1_OVER = {"max_depth": 6, "min_child_weight": 50, "reg_lambda": 10.0, "reg_alpha": 1.0}   # поверх json-HP
R2_HP = {**H0, "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 50, "reg_lambda": 10.0, "reg_alpha": 1.0}
MONO_NAMES = ("rv", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "rv_w0", "rv_m0")   # +1: неубывание по RV-лагам
FSEL = ("all", "own", "k", "pc")
ORDER = {"F": ("Fown", "Fpc5", "Fk20", "Fk60"), "M": ("M1", "R1", "MR1", "R2"), "T": ("Trel", "Tavg"), "L": ("S1", "S2", "S4", "S3")}


@dataclass(frozen=True)
class Spec2:
    """fsel: 'all' (все столбцы ctx) | 'own' (собственные) | 'k' (собственные + top-k внешних по gain, k) | 'pc' (собственные + k главных компонент внешних);
    hp: 'json' | 'h0' | 'r1' (json + R1_OVER) | 'r2' (R2_HP); trees: 'es_json' | 'es1000'; mono: +1 на RV-лагах;
    target: 'abs' | 'rel' | 'avg'; level: 'S0' | S1…S4; cols8: контекст на 8 входах HAR-D0 (контроль K-v)."""
    feat: str = "mix"
    extra: bool = False
    cols8: bool = False
    split: str = "p1"
    fsel: str = "all"
    k: int = 0
    hp: str = "json"
    trees: str = "es_json"
    mono: bool = False
    target: str = "abs"
    level: str = "S0"

    def d(self) -> dict:
        return asdict(self)

    def sha(self, **more) -> str:
        return hashlib.sha256(json.dumps({**self.d(), **more}, sort_keys=True).encode()).hexdigest()

    def with_(self, **kw) -> "Spec2":
        return replace(self, **kw)


def base_spec(h: int) -> Spec2:
    """Итог цепочки цикла 1 (FREEZE): h=1, 22 — X2a; h=5 — X4a.r2."""
    return Spec2(hp="h0", trees="es1000") if h == 5 else Spec2()


STAGE_F = {"Fown": dict(fsel="own"), "Fk20": dict(fsel="k", k=20), "Fpc5": dict(fsel="pc", k=5), "Fk60": dict(fsel="k", k=60)}
STAGE_M = {"M1": dict(mono=True), "R1": dict(hp="r1", trees="es_json"), "MR1": dict(mono=True, hp="r1", trees="es_json"),
           "R2": dict(hp="r2", trees="es1000")}
STAGE_T = {"Trel": dict(target="rel"), "Tavg": dict(target="avg")}
