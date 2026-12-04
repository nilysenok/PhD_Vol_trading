"""`--check` и `--check-bounds`: ничего не обучают и не пишут. Известные ответы признаков, контроль сдвигом, ключи записанных рядов, границы dev."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import feats, guard, rng, shift, vol, walk


def series_files() -> list:
    return sorted(walk.OUT.glob("*.s4?.json")) if walk.OUT.exists() else []


def synthetic_problems() -> list:
    bad = [f"vol: {p}" for p in vol.known_problems(vol.volume_feats)]
    bad += [f"rng: {p}" for p in rng.known_problems(rng.lx_feats)]
    bad += [f"attach: {p}" for p in feats.attach_problems(feats.attach)]
    lg = shift.lags()
    if len(lg) != 20 or lg[0] != 252 or len(set(lg)) != 20 or min(lg) < shift.LAG_LO or max(lg) > shift.LAG_HI:
        bad.append(f"лаги контроля: {lg}")
    pr = pd.DataFrame({"ticker": ["A"] * 6 + ["B"] * 5, "date": list(pd.bdate_range("2019-01-01", periods=6)) + list(pd.bdate_range("2019-01-01", periods=5))})
    Z = np.arange(11, dtype=float)[:, None]
    bad += [f"shift: {p}" for p in shift.problems(pr, Z, shift.cyclic_shift(pr, Z, 2), 2)]
    try:
        shift.cyclic_shift(pr, Z, 0)
        bad.append("shift: лаг 0 не отвергнут")
    except ValueError:
        pass
    return bad


def keys_problems(ext: Path) -> list:
    """Ключ каждого записанного ряда пересчитывается из текущих спецификации, кода, данных и признаков (без обучения)."""
    bad = []
    walk.use_root(ext)
    if not series_files():
        return bad
    F = pd.read_parquet(walk.OUT / "FEATURES.parquet")
    for js in series_files():
        m = json.loads(js.read_text())
        fp = feats.fingerprint(F, m["cols"]) if m["cols"] else "none"
        if m["key"] != walk.key_of(m["cfg"], m["seed"], m["cols"], m["lag"], fp):
            bad.append(f"{js.name}: ключ не совпал (спецификация, код, данные или признаки изменены)")
    return bad


def bounds() -> int:
    """G4: t⁺ ≤ 2021-12-30, шаги 2017–2021, бары < 2021-12-31, отложенная выборка не читается."""
    bad, tmax = [], pd.Timestamp("1900-01-01")
    if guard.BAR_CUT > pd.Timestamp("2021-12-31") or guard.BAR_CUT >= guard.FWD_FROM:
        bad.append("граница баров")
    for js in series_files():
        m = json.loads(js.read_text())
        tmax = max(tmax, pd.Timestamp(m["t_plus_max"]))
        if sorted(s["year"] for s in m["steps"]) != list(guard.YEARS):
            bad.append(f"{js.name}: шаги {[s['year'] for s in m['steps']]}")
        d = pd.read_parquet(js.with_suffix(".parquet"))["date"]
        if pd.to_datetime(d).max() > pd.Timestamp("2021-12-30"):
            bad.append(f"{js.name}: дата > 2021-12-30")
    if walk.OUT.joinpath("FEATURES.parquet").exists():
        fm = pd.read_parquet(walk.OUT / "FEATURES.parquet", columns=["date"])["date"].max()
        if fm > pd.Timestamp("2021-12-30"):
            bad.append(f"признаки: дата {fm.date()}")
    print(f"рядов {len(series_files())}; max t⁺ {tmax.date()}; шаги 2017–2021; бары begin < {guard.BAR_CUT.date()}; отложенная выборка с {guard.FWD_FROM.date()} не читается; нарушений: {bad or 0}")
    return 1 if (bad or tmax > pd.Timestamp("2021-12-30")) else 0


def run(ext: Path) -> int:
    bad = synthetic_problems() + keys_problems(ext)
    print(f"--check: известные ответы, контроль сдвигом, ключи {len(series_files())} рядов; замечаний: {bad or 0}")
    return 1 if bad else 0
