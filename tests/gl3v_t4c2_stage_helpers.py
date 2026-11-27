"""Помощники тестов ступеней цикла 2 (Р3-T4S): синтетический кадр со столбцами состояний и каналами шкалы кадра; мутанты — в scratchpad R3T4S.

Основное дерево не меняется; реальные ряды и склад M10 не читаются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tests import gl3v_t4c2_helpers as H

H.MUT_DIR = H.Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3T4S")
STATE = ["e", "xW", "xWs", "xWp", "xD", "xDr", "rvc", "ln_rv0"]
FUT = ("lh", "lx", "ll", "lx42", "ll42", *STATE)


def state_frame(seed: int = 0, tickers=("AAA", "BBB", "CCC")) -> pd.DataFrame:
    """synth_frame + состояния: ln RV дня d (= ln цели пары, сдвинутой на h строк назад внутри бумаги), e ∈ {0,1}, xW/xD — зашумлённые ошибки."""
    fr = H.synth_frame(seed, tickers)
    rng = np.random.default_rng(seed + 100)
    lt = np.log(fr["y"].to_numpy())
    d0 = pd.Series(lt).groupby(fr["ticker"].to_numpy()).shift(5)
    fr["ln_rv0"] = d0.fillna(d0.mean()).to_numpy()
    fr["rvc"] = np.exp(fr["ln_rv0"])
    fr["e"] = (rng.random(len(fr)) < 0.1).astype(int)
    err = lt - fr["lh"].to_numpy()
    for c, k in (("xW", 0.5), ("xWs", 0.3), ("xD", 0.4)):
        fr[c] = k * err + rng.normal(size=len(fr))
    fr["xWp"], fr["xDr"] = rng.normal(size=len(fr)), rng.normal(size=len(fr))
    return fr


def channels(fr: pd.DataFrame) -> dict:
    """Каналы цикла 2 в формате `ch` лестницы: ln прогнозов кадра (шкала кадра), два трека."""
    return {"geo": {"H": fr["lh"].to_numpy(float), "X": fr["lx"].to_numpy(float), "L": fr["ll"].to_numpy(float)},
            "s42": {"H": fr["lh"].to_numpy(float), "X": fr["lx42"].to_numpy(float), "L": fr["ll42"].to_numpy(float)}}


def perturbed_states(fr: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, seed: int = 1) -> pd.DataFrame:
    """perturbed(): цели пар t⁺ ≥ t0 и каналы строк date ≥ t1 заменены; здесь же — все состояния строк date ≥ t1."""
    f2 = H.perturbed(fr, t0, t1, seed)
    rng = np.random.default_rng(seed + 7)
    fut = (fr["date"] >= t1).to_numpy()
    for c in STATE:
        v = f2[c].to_numpy(float).copy()
        v[fut] = rng.integers(0, 2, int(fut.sum())) if c == "e" else rng.normal(-8 if c == "ln_rv0" else 0, 1, int(fut.sum()))
        f2[c] = v.astype(int) if c == "e" else v
    return f2


def thresholds_for_few_tickers(monkeypatch, n: int = 2) -> None:
    """Правило (в) требует ≥ 10 бумаг из 17; на синтетике из 3 бумаг порог снижается (вход, не подгонка кода)."""
    from models_v2.gl3v.t4c2 import rule
    monkeypatch.setattr(rule, "TICK_BETTER", n)
