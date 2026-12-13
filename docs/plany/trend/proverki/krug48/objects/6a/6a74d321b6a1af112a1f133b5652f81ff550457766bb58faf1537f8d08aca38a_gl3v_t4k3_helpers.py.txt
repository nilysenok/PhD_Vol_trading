"""K3-0: синтетические кадры и защита реестра для тестов `test_gl3v_t4k3_*`. Боевых файлов не читает и не пишет, кроме чтения входов регистрации."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k3 import frame

TICKERS = [f"T{i:02d}" for i in range(17)]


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


def make_key(n: int = 760, seed: int = 5, start: str = "2019-06-03", gap: int = 22) -> pd.DataFrame:
    """Ключ как у C9 full: 17 бумаг × n сессий; tp = дата через `gap` сессий; ll ≡ F3 (канал L = F3), HS22 = ⅔(½ lx + ½ ll) + ⅓ P5; y = exp(latent)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, periods=n + gap)
    rows = []
    for j, t in enumerate(TICKERS):
        lat = -8.0 + 0.3 * np.cumsum(rng.normal(size=n + gap)) / np.sqrt(n) + 0.05 * j
        for i in range(n):
            rows.append((cal[i], t, cal[i + gap], lat[i + gap]))
    k = pd.DataFrame(rows, columns=["date", "ticker", "tp", "ly"])
    k["y"] = np.exp(k["ly"])
    k["F3"] = k["ly"] + rng.normal(0.0, 0.6, len(k)) + 0.3
    k["lx"] = k["ly"] + rng.normal(0.0, 0.5, len(k))
    k["P5"] = k["ly"] + rng.normal(0.0, 0.5, len(k))
    k["ll"] = k["F3"]
    k["M22"] = 0.5 * k["lx"] + 0.5 * k["ll"]
    k["HS22"] = frame.hs22p(k["lx"], k["F3"], k["P5"])
    k["dev"] = (k["tp"] <= pd.Timestamp("2021-12-31")).to_numpy()
    return k.drop(columns="ly").sort_values(["date", "ticker"]).reset_index(drop=True)


def make_mon(key: pd.DataFrame, noise: float = 0.3, seed: int = 9) -> pd.Series:
    """ln MON: ближе к истине, чем F3 (шум меньше) — известный ответ «MON лучше»."""
    rng = np.random.default_rng(seed)
    v = np.log(key["y"].to_numpy()) + rng.normal(0.0, noise, len(key)) + 0.1
    return pd.Series(v, index=pd.MultiIndex.from_frame(key[["date", "ticker"]]))
