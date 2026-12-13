"""Помощник тестов AM-DATA (S_AM_SPEC разд. 10, AM_AUDIT разд. 1.2, 3.1): загрузка модуля (боевого или копии-мутанта из
AM_DATA_PATH), независимый эталон часов активности из сырых баров, подмена источника баров, снимок файлов.
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "data/fwd/models/calendar.parquet"
LAST = "2026-11-10"
WATCH = [ROOT / "data/regen/harj_struct", ROOT / "data/regen/harj_x1", ROOT / "docs/otchety/harj_struct", ROOT / "docs/otchety/harj_x1"]
if os.environ.get("AM_WATCH_EXTRA"):  # каталог scratchpad, куда пишет мутант AM-M8 (проверка снимка)
    WATCH.append(Path(os.environ["AM_WATCH_EXTRA"]))
MUT = os.environ.get("AM_DATA_PATH")
_cache = {}


def mod():
    if "m" not in _cache:
        if MUT:
            spec = importlib.util.spec_from_file_location("models_v2.s18.am_data", MUT)
            m = importlib.util.module_from_spec(spec)
            sys.modules["models_v2.s18.am_data"] = m
            spec.loader.exec_module(m)
            _cache["m"] = m
        else:
            _cache["m"] = importlib.import_module("models_v2.s18.am_data")
    return _cache["m"]


def calendar():
    return pd.DatetimeIndex(pd.read_parquet(CAL)["date"])


def raw_bars():
    """Сырые бары SBER до LAST (как их читает боевой код); копия."""
    from models_v2.s17.fwd_src import Src
    if "bars" not in _cache:
        _cache["bars"] = Src().bars("SBER", LAST)
    return _cache["bars"].copy()


def main_session(b):
    t = b["begin"].dt.strftime("%H:%M")
    return b[(t >= "10:00") & (t <= "18:40")]


def turnover(b, cal=None):
    """v_r — сумма value баров основной сессии по канонической сессии r (R1); индекс — календарь."""
    cal = calendar() if cal is None else cal
    m = main_session(b)
    return m.groupby(m["begin"].dt.normalize())["value"].sum().reindex(cal)


def oracle(v, r0=502, norm=250, shift=252):
    """a, a_clock, a_shift, N, a_raw по v (Series, индекс — сессии): формулы AM_AUDIT 1.2 п. 2–4, независимо от автора."""
    x = v.to_numpy(float)
    n = len(x)
    N = np.full(n, np.nan)
    for i in range(norm, n):
        N[i] = x[i - norm:i].mean()
    raw = x / N
    a = np.clip(raw, 0.25, 4.0)
    idx = np.arange(n)
    clock = np.where(idx >= r0, a, 1.0)
    sh = np.ones(n)
    sh[r0:] = a[r0 - shift:n - shift]
    return pd.DataFrame({"N": N, "a_raw": raw, "a": a, "a_clock": clock, "a_shift": sh}, index=v.index)


def q_oracle(clock, seg, w=22):
    """ln среднего a_clock за 22 сессии, окно внутри сегмента; NaN, где окно усечено или выходит за начало."""
    out = np.full(len(clock), np.nan)
    for i in range(w - 1, len(clock)):
        if len(set(seg[i - w + 1:i + 1])) == 1:
            out[i] = np.log(clock[i - w + 1:i + 1].mean())
    return out


def scaled(b, g):
    """Копия баров, у которых оборот канонической сессии r (и объём, чтобы U1 не менялся) приведён к g[r]. g — Series по сессиям."""
    cal = calendar()
    v = turnover(b, cal)
    f = (g.reindex(cal) / v).rename("f")
    day = b["begin"].dt.normalize()
    k = day.map(f)
    out = b.copy()
    out["volume"] = out["volume"].astype(float)
    sel = k.notna().to_numpy()
    out.loc[sel, "value"] = out.loc[sel, "value"].to_numpy() * k[sel].to_numpy()
    out.loc[sel, "volume"] = out.loc[sel, "volume"].to_numpy(float) * k[sel].to_numpy()
    return out


def corrupt_after(b, d, factor=None, rng=None, include_d=False):
    """Порча value баров дат > d (или >= d при include_d) случайным множителем."""
    rng = rng or np.random.default_rng(0)
    day = b["begin"].dt.normalize()
    sel = (day >= d) if include_d else (day > d)
    k = rng.uniform(0.3, 8.0, int(sel.sum())) if factor is None else factor
    return scale_rows(b, sel, k)


def scale_rows(b, sel, k):
    """value и volume выбранных строк умножены на k (отношение value/(volume·close), экран U1, не меняется)."""
    out = b.copy()
    out["volume"] = out["volume"].astype(float)
    out.loc[sel, "value"] = out.loc[sel, "value"].to_numpy() * k
    out.loc[sel, "volume"] = out.loc[sel, "volume"].to_numpy() * k
    return out


class Patched:
    """Подмена Src.bars на заданные бары (любой cut возвращает их без изменений)."""

    def __init__(self, mp, bars):
        from models_v2.s17.fwd_src import Src
        mp.setattr(Src, "bars", lambda self, inst, cut: bars.copy())


def activity(bars=None):
    if bars is None:
        return mod().activity()
    mp = pytest_mp()
    try:
        Patched(mp, bars)
        return mod().activity()
    finally:
        mp.undo()


def pytest_mp():
    import pytest
    return pytest.MonkeyPatch()


def snapshot(dirs=None):
    h = {}
    for d in (dirs or WATCH):
        for p in sorted(Path(d).rglob("*")):
            if p.is_file():
                h[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.stat().st_size < 60_000_000 else str(p.stat().st_size)
    return h
