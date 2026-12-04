"""В2-H1A: признак диапазона дня lx, lx5 из баров M10. Ручной ответ ln 53; порча баров после d, вечерний бар, бар дня d+1, короткий день."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import guard, rng


def test_honest_known_answer_and_pit():
    assert rng.known_problems(rng.lx_feats) == []


def _lead1(bars, k):
    """Мутант № 1 / № 164: признак дня d взят со строки следующей сессии."""
    out = rng.lx_feats(bars, k)
    out["lx"] = out["lx"].shift(-1)
    return out


def _lx5_centered(bars, k):
    """Мутант: lx5 — центрированное окно (захватывает d+1, d+2)."""
    out = rng.lx_feats(bars, k)
    out["lx5"] = out["lx"].rolling(5, min_periods=5, center=True).mean()
    return out


@pytest.mark.parametrize("fn", [_lead1, _lx5_centered])
def test_lead_mutants_caught(fn):
    assert rng.known_problems(fn)


def test_evening_bars_in_main_session_mutant_caught(monkeypatch):
    monkeypatch.setattr(rng.DL, "main_session", lambda b: b)  # весь день, включая вечерние бары
    assert rng.known_problems(rng.lx_feats)


def test_next_day_first_bar_in_day_d_mutant_caught(monkeypatch):
    """Мутант «бар дня d+1 в диапазоне d»: первый бар следующего дня переносится в день d (10:00 d+1 → 18:50 d… внутри основной сессии)."""
    real = rng.DL.main_session

    def mut(b):
        b = real(b).copy()
        days = b["begin"].dt.normalize()
        first_next = b.groupby(days)["begin"].transform("min") == b["begin"]
        sub = b[first_next]
        return pd.concat([b, sub.assign(begin=sub["begin"] - pd.Timedelta(hours=15, minutes=20))], ignore_index=True).sort_values("begin")
    monkeypatch.setattr(rng.DL, "main_session", mut)
    assert rng.known_problems(rng.lx_feats)


def test_short_day_filter_removed_mutant_caught(monkeypatch):
    monkeypatch.setattr(rng, "MIN_BARS", 1)
    assert rng.known_problems(rng.lx_feats)


def test_weekend_sessions_are_not_sessions():
    b = rng.mono_bars(days=3)
    sat = b[b["begin"].dt.normalize() == b["begin"].dt.normalize().iloc[0]].copy()
    sat["begin"] = sat["begin"] + pd.Timedelta(days=5)  # суббота
    assert (sat["begin"].dt.dayofweek == 5).all()
    out = rng.lx_feats(pd.concat([b, sat], ignore_index=True), 0)
    assert len(out) == 3


def test_load_bars_filters_before_reading_and_refuses_late(tmp_path):
    root = tmp_path
    d = root / rng.BARS_DIR
    d.mkdir(parents=True)
    b = rng.mono_bars(days=3)
    late = b.assign(begin=b["begin"] + pd.Timedelta(days=1500))  # 2023
    pd.concat([b, late]).to_parquet(d / "X.parquet")
    got = rng.load_bars(root, "X")
    assert got["begin"].max() < guard.BAR_CUT and len(got) == len(b)
    with pytest.raises(guard.DevError):
        rng.load_bars(root, "X", cut=pd.Timestamp("2026-03-02"))  # граница позже dev — отказ до чтения
    with pytest.raises(guard.DevError):
        guard.check_bars(pd.concat([b, late]))  # бары позже границы не пропускаются
    with pytest.raises(guard.DevError):
        guard.guard_path(root / "fwd" / "X.parquet")


def test_x_d_equals_k_for_monotone_day_independent_of_seed():
    for k in (0, 7):
        assert np.allclose(rng.session_xd(rng.mono_bars(2), k)["xD"], 53.0, atol=1e-9)
