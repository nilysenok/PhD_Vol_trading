"""Р7-K9: синтетические кадры цикла 9 для тестов (бумаги × сессии 2017–2021, известный ответ). Боевых файлов не читает и ничего не пишет."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr

SHA = ("c" * 64, "p" * 64)


@pytest.fixture
def no_real_registry_writes(monkeypatch):
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            path = k.get("path", a[pos] if len(a) > pos else reestr.REESTR)
            if Path(path).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))


def calendar(start="2017-01-02", end="2021-12-30", holidays=()) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end).difference(pd.DatetimeIndex(holidays))


def make_frame(h: int = 5, nt: int = 17, seed: int = 3, start="2017-01-02", end="2021-12-30", holidays=(), edge: float = 0.0, hh_info: float = 0.5) -> dict:
    """Кадр цикла 9 для горизонта h (поля как у `kadr9.frame_dev`). Латентная ln RV — AR(1); b0 — медленная оценка с шумом; hh = p5 = b0 + hh_info·(свежий сигнал − b0) + шум,
    p1 = ½(b0 + hh). edge — сдвиг ln y строк, чей t⁺ идёт после календарного перерыва > 3 дней (h1; известный ответ HG1)."""
    rng = np.random.default_rng(seed)
    cal = calendar(start, end, holidays)
    n = len(cal)
    parts = []
    for t in range(nt):
        lat = np.zeros(n)
        for i in range(1, n):
            lat[i] = 0.97 * lat[i - 1] + rng.normal(0, 0.12)
        lat = lat - 8.0
        idx = np.arange(n - h)
        d, tp = cal[idx], cal[idx + h]
        gap = (tp - d).days.to_numpy() if h == 1 else np.zeros(len(idx), int)
        cls = np.where(gap == 1, 0, np.where(gap == 3, 1, 2))
        ly = lat[idx + h] + rng.normal(0, 0.35, len(idx)) + (edge * (cls == 2) if h == 1 else 0.0)
        b0 = 0.9 * lat[idx] - 0.8 + rng.normal(0, 0.08, len(idx))
        hh = b0 + hh_info * (lat[idx + h] - b0) + rng.normal(0, 0.05, len(idx))                     # информация о латентной цели (в синтетике), доля hh_info
        parts.append(pd.DataFrame({"date": d, "ticker": f"T{t:02d}", "tp": tp, "y": np.exp(ly), "b0": b0, "hh": hh, "cls": cls}))
    df = pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=h, key=df[["date", "ticker", "y", "tp"]].copy(), tk=pd.factorize(df["ticker"], sort=True)[0], d=ns(df["date"]), tp=ns(df["tp"]), y=df["y"].to_numpy(float),
              b0=df["b0"].to_numpy(float), hh=df["hh"].to_numpy(float), n_in=len(df), c1k=np.full(len(df), -8.0), cls=df["cls"].to_numpy(int))
    fr["p5"] = fr["hh"].copy()
    fr["p1"] = 0.5 * (fr["b0"] + fr["hh"])
    return fr
