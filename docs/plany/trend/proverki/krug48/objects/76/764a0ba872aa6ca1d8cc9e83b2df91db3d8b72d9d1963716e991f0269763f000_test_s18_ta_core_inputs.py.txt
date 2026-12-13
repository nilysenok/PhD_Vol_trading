"""TA-CORE: входы заморожены, у каждого вида свои часы (гейт C.G4; TA-M5, TA-M6, TA-M16).
C, β, refit_date = `rck.parquet`; M, s = x1; a = `a_clock` на t⁺, ash = `a_shift` на t⁺, q = ln `a_clock` на d — побитно; обучатели не вызываются; AST ta_core.py чист."""
import ast
import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

import test_s18_ta_core_h as H

BANNED = {"fit_month", "fit_r", "walk", "beta_gap", "roll"}


def _eq(x, y):
    return np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)


def test_inputs_equal_rck_x1_and_act_bitwise_ta_m6_m5():
    from models_v2.s16 import x1_w3_core as C
    inp, r = H.inp_real(), H.rck()
    x, act = C.load(), pd.read_parquet(H.ACT)
    assert _eq(inp["C"], r["C"]) and _eq(inp["beta"], r["beta_gap"])
    assert _eq(inp["M"], x["M"]) and _eq(inp["s"], x["s"]) and len(inp["d"]) == len(r) == 2198
    assert _eq(inp["d"], r["d"]) and _eq(inp["t_plus"], r["t_plus"])
    from models_v2.s16 import x1_w5_gap_cal as CAL
    gap = CAL.pit_table(x, CAL.load_calendar(), CAL.canonical_saturdays())["gap_pit"].to_numpy(int)
    assert np.array_equal(np.asarray(inp["on"], bool), (gap == 1) & r["refit_date"].notna().to_numpy())  # on = gap = 1 и refit_date ≠ NaT (разд. 2)
    tp, d = pd.DatetimeIndex(inp["t_plus"]), pd.DatetimeIndex(inp["d"])
    assert not act.loc[tp, "a_clock"].isna().any() and not act.loc[d, "a_clock"].isna().any() and not act.loc[tp, "a_shift"].isna().any()
    assert _eq(inp["a"], act.loc[tp, "a_clock"]) and _eq(inp["ash"], act.loc[tp, "a_shift"]) and _eq(inp["q"], np.log(act.loc[d, "a_clock"]))


def test_ash_is_shift_without_wraparound_and_not_a_clock_ta_m5():
    """a_shift = a_{r−252}: на первой сессии act нет переноса с конца; значение ash(t⁺) = a_clock(сессия на 252 раньше)."""
    act = pd.read_parquet(H.ACT)
    inp = H.inp_real()
    tp = pd.DatetimeIndex(inp["t_plus"])
    pos = act.index.get_indexer(tp)
    want = act["a_clock"].to_numpy()[pos - 252]
    ok = ~np.isnan(np.asarray(inp["ash"], float))
    assert ok.all() and np.array_equal(np.asarray(inp["ash"], float), want)
    assert not np.array_equal(inp["ash"], inp["a"])


def test_act_parquet_sha_unchanged():
    assert hashlib.sha256(H.ACT.read_bytes()).hexdigest()[:16] == "d1fb6ada943a7137"
    assert hashlib.sha256(H.RCK.read_bytes()).hexdigest()[:16] == "97d6fff21834f09e"


def test_trainers_are_not_called_ta_m6(monkeypatch):
    """TA-M6: fit_month, fit_r, walk, beta_gap — бомбы; inputs и series всех видов не срабатывают."""
    from models_v2.s16 import x1_w5_gap as W5
    from models_v2.s18 import r_loss, r_walk

    def bomb(*a, **k):
        raise AssertionError("обучатель вызван")
    monkeypatch.setattr(r_walk, "fit_month", bomb)
    monkeypatch.setattr(r_loss, "fit_r", bomb)
    monkeypatch.setattr(W5, "walk", bomb)
    for nm in dir(W5):
        if "beta" in nm and callable(getattr(W5, nm)):
            monkeypatch.setattr(W5, nm, bomb)
    inp, y = H.inp_real(), H.synth_y(3)
    for k in H.KINDS:
        H.mod().series(k, y, inp=inp)


def banned_calls(src: str) -> set:
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
    return out & BANNED


def test_ast_scanner_catches_planted_calls_and_ta_core_is_clean():
    assert banned_calls("x = np.roll(a, 252)") == {"roll"}
    assert banned_calls("fit_month(ctx, P)") == {"fit_month"} and banned_calls("W5.walk(d)") == {"walk"} and banned_calls("beta_gap(x)") == {"beta_gap"}
    m = H.mod()
    assert banned_calls(getattr(m, "SOURCE", None) or inspect.getsource(m)) == set()  # SOURCE — исходник мутанта (загрузчик в scratchpad)


@pytest.mark.parametrize("kind, src", (("TA", "a"), ("TAP", "ash"), ("TAC", "a"), ("TA1", None)))
def test_each_kind_reads_only_its_own_clock_ta_m16(kind, src):
    """Подмена чужого источника не меняет ряд; подмена своего — меняет."""
    inp, y = H.inp_real(), H.synth_y(4)
    base = H.mod().series(kind, y, inp=inp)["pi"]
    for nm in ("a", "ash"):
        same = np.array_equal(H.mod().series(kind, y, inp=dict(inp, **{nm: np.ones(len(y))}))["pi"], base)
        assert same == (nm != src), (kind, nm)
