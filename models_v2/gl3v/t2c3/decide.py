"""Решение по ступени «ансамбль зёрен» (карточка C3, разд. 2): A1–A7 `t2.rule.compare`, A3 «не применимо» (один ряд), порог A1 1,0 %. Только чтение."""
from __future__ import annotations

from models_v2.gl3v.t2 import rule, store
from models_v2.gl3v.t2c3 import fit

THR = 1.0
NA = ("A3",)  # условия, не входящие в решение: ансамбль — один детерминированный ряд, зёрен нет


def frames(scope: str = "dev") -> tuple:
    """(зёрна итога T2, ряд ансамбля, повторённый на каждое зерно — вход `compare`)."""
    base = fit.seed_frames(scope)
    if not store.path(fit.ENS[scope], fit.H, 0).exists():
        raise SystemExit(f"нет ряда {fit.ENS[scope]}")
    e = store.load(fit.ENS[scope], fit.H, 0)
    return base, {s: e for s in fit.SEEDS}


def compare() -> dict:
    base, new = frames("dev")
    return rule.compare(base, new, fit.H, THR)


def conditions(m: dict) -> dict:
    return {k: bool(v) for k, v in m["A"].items() if k not in NA}


def verdict(m: dict) -> bool:
    return all(conditions(m).values())


def accepted() -> bool:
    return verdict(compare())
