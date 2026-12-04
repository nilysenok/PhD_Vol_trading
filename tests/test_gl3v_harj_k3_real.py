"""HARJ-K3, реальная панель dev (до 31.12.2021; сеть не нужна): T6 — движок в режиме «пул, k = 2, исключение круга 2» воспроизводит ряды круга 2 `LS2.h{1,5}.1b` (S3k1) и `.1a` (S3u1) до 1e-9; T12 — столбцы скачков панели:
J^ann = √(252·J), лаги = сдвиг строк бумаги на 1, 5, 22; цель h22 = RV строки t + 22. Мутанты обязаны уронить проверки."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_kontrol as KC, k3_spec as S
from tests.test_gl3v_harj_k3_kit import PKG, killed, load_mutant


@pytest.fixture(scope="module")
def real_dev():
    return D.load_panel("dev")


def check_control(mod_d, h: int = 1, window: str = "dev") -> None:
    KC.D = mod_d
    try:
        res = KC.run(h, window)
    finally:
        KC.D = D
    assert res and all(v["ok"] for v in res.values()), f"контроль воспроизведения не прошёл: {res}"
    assert all(v["max_rel_f"] <= 1e-9 for v in res.values())


def test_t6_pool_engine_reproduces_circle2_series():
    for h in (1, 5):
        for w in ("dev", "full"):
            check_control(D, h, w)


def test_t6_mutant_closed_plus_one():
    m = load_mutant(f"{PKG}.k3_dvizhok", "return pd.Timestamp(a - 2, 12, 31)", "return pd.Timestamp(a - 1, 12, 31)", "ctl1")
    assert killed(check_control, m, 1)


def test_t6_mutant_filter_global_bounds():
    m = load_mutant(f"{PKG}.k3_dvizhok", "z, repl = filt(z, float(yt[tr].min()), float(yt[tr].max()), float(yt[tr].mean()))", "z, repl = z, np.zeros(len(te), bool)", "ctl2")
    assert killed(check_control, m, 1, "full")  # замены фильтром у рядов круга 2 есть только на full


def check_columns(p: pd.DataFrame, lag_shift: dict | None = None) -> None:
    sh = {1: 1, 5: 5, 22: 22, **(lag_shift or {})}
    g = p.groupby("ticker", sort=False)
    assert np.allclose(p["jump_annualized"], np.sqrt(252 * p["jump"]), rtol=1e-9, atol=1e-12, equal_nan=True), "J^ann ≠ √(252·J)"
    for k in (1, 5, 22):
        a = p[f"jump_lag{k}"].to_numpy()
        b = g["jump"].shift(sh[k]).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        assert both.sum() > 1000 and np.allclose(a[both], b[both], rtol=1e-9, atol=1e-14), f"jump_lag{k} ≠ сдвиг строк бумаги на {k}"
    for h in S.HORIZONS:
        y, s = p[f"y{h}"].to_numpy(), g["rv"].shift(-h).to_numpy()
        ok = np.isfinite(y)
        assert np.allclose(y[ok], s[ok], rtol=1e-12, atol=0) and (p.loc[ok, f"tp{h}"].to_numpy() == g["date"].shift(-h)[ok].to_numpy()).all(), f"цель h{h} — не RV строки t + {h}"


def test_t12_panel_columns_real(real_dev):
    assert real_dev["date"].max() <= pd.Timestamp("2021-12-31")
    check_columns(real_dev)


def test_t12_mutant_lag_shift_21(real_dev):
    assert killed(check_columns, real_dev, {22: 21})
