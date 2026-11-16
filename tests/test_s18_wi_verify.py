"""W2-I, независимая проверка (проверяющий): пересчёт из parquet без w1_eval, тождество взаимодействия, сдвиг контроля I1c, PIT реального пути.
Статус: DEVELOPMENT / HISTORICAL. Только чтение; мутации — через monkeypatch (без остатков в sys.modules, № 43/52)."""
import torch  # noqa: F401  (первым, № 152)

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/regen/harj_struct/W2/I"
TAB = ROOT / "docs/otchety/harj_struct/W2/I/EVAL_TABLE.csv"
pytestmark = pytest.mark.skipif(not (O / "W2-I1.parquet").exists(), reason="нет выходов W2-I")


def _rv():
    return pd.read_parquet(ROOT / "data/regen/harj_struct/R/rck.parquet")


def _q(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return float((r - np.log(r) - 1).mean())


def test_qlike_and_interaction_identity_from_parquet():
    rck, tab = _rv(), pd.read_csv(TAB, comment="#").set_index("series")
    rv, Q = rck["rv"].to_numpy(float), {"S-RCK": _q(rck["rv"], rck["F"])}
    for k in ("W2-I1", "W2-I1a", "W2-I1c", "W2-I1d", "W2-I1s"):
        d = pd.read_parquet(O / (k + ".parquet"))
        assert len(d) == 2198 and np.array_equal(d["rv"].to_numpy(float), rv)
        Q[k] = _q(rv, d["F"])
        assert abs(Q[k] - tab.loc[k, "qlike"]) < 1e-12
    D = lambda a, b: 100 * (Q[a] / Q[b] - 1)
    a, b, J = D("W2-I1d", "S-RCK"), D("W2-I1s", "S-RCK"), D("W2-I1", "S-RCK")
    f = pd.read_csv(ROOT / "docs/otchety/harj_struct/W2/I/EVAL_FACTORIAL.csv", comment="#")
    assert abs((J - a - b) - float(f.loc[f.label == "H-Ii", "value_pct"].iloc[0])) < 1e-12
    wrong = J - a + b      # перепутан знак b — обязано расходиться
    assert abs(wrong - float(f.loc[f.label == "H-Ii", "value_pct"].iloc[0])) > 0.1
    F = {k: pd.read_parquet(O / (k + ".parquet"))["F"].to_numpy(float) for k in ("W2-I1", "W2-I1d", "W2-I1s")}
    l = lambda x: (rv / x) - np.log(rv / x) - 1
    i_t = l(F["W2-I1"]) - l(F["W2-I1d"]) - l(F["W2-I1s"]) + l(rck["F"].to_numpy(float))
    assert abs(100 * i_t.mean() / Q["S-RCK"] - (J - a - b)) < 1e-12


def test_i1d_equals_w1a1_bitwise():
    w1 = pd.read_parquet(ROOT / "data/regen/harj_struct/W1/A/W1-A1.parquet")
    assert np.array_equal(w1["F"].to_numpy(), pd.read_parquet(O / "W2-I1d.parquet")["F"].to_numpy())


def test_shift_finite_no_wrap_and_pit(monkeypatch):
    from models_v2.s18 import wi_feat as WF
    s = np.array([np.nan] * 3 + list(np.arange(1.0, 11.0)) + [np.nan] + list(np.arange(11.0, 16.0)))
    out = WF.shift_finite(s, 4)
    fin = np.flatnonzero(np.isfinite(s))
    assert np.isnan(out[fin[:4]]).all() and np.array_equal(out[fin[4:]], s[fin[:-4]])
    s2 = s.copy(); s2[fin[8:]] *= 9
    assert np.array_equal(WF.shift_finite(s2, 4)[:fin[8]], out[:fin[8]], equal_nan=True)      # прошлое не видит будущее
    with pytest.raises(ValueError):
        WF.shift_finite(s, 0)
    # мутация np.roll: переносит конец в начало — обязана ловиться проверкой «первые k NaN»
    mut = lambda v, k=4: np.roll(np.asarray(v, float), k)
    assert not np.isnan(mut(s)[fin[:4]]).all()


def test_control_i1c_not_degenerate_and_differs():
    F = {k: pd.read_parquet(O / (k + ".parquet"))["F"].to_numpy(float) for k in ("W2-I1", "W2-I1c", "W2-I1a")}
    assert np.abs(np.log(F["W2-I1c"] / F["W2-I1"])).max() > 0.1 and np.abs(np.log(F["W2-I1c"] / F["W2-I1a"])).max() > 0.1


def test_pit_real_path_feature_corruption_after_month(monkeypatch):
    from models_v2.s18 import r_loss as RL, r_walk as RW, wa_data as WD, wi_feat as WF, wi_walk as WW
    ctx, F, ref = WW.inputs()
    xd = pd.DatetimeIndex(ctx.x["d"])
    a, b = [m for m in RW.month_bounds(ctx) if xd[m[0]] >= pd.Timestamp("2023-06-01")][0]

    def fm(F_, P=None):
        P = RL.pool_of("CK", ctx.D, ctx.x, a) if P is None else P
        return WW.fit_month(ctx, F_, xd[a].year, WF.CELLS["i"], P, ctx.dp[a:b], ctx.x["C"].to_numpy(float)[a:b], ref[a:b])
    st, _ = WD.load(WD.OUT)
    feat = pd.read_parquet(WF.FEAT)
    f2 = feat.copy()
    for c in ("c_m", "p_m", "u_m"):
        f2.loc[f2.index > xd[b - 1], c] *= 5.0
    F2 = WF.pair_feats(st, f2, ctx.x)
    Y = xd[a].year
    y2 = F2[Y]["y"].copy(); y2[b:] = y2[b:] * 7 + 3
    F2[Y] = dict(y=y2, ok=F2[Y]["ok"])
    r0, r1 = fm(F), fm(F2)
    assert r0["active"] and np.array_equal(r0["C"], r1["C"]) and np.array_equal(r0["th_new"], r1["th_new"])
    # мутация «закрыто + 1»: пара с t⁺ > D в пуле обязана менять результат при порче её строки
    P = RL.pool_of("CK", ctx.D, ctx.x, a)
    nxt = np.flatnonzero(pd.DatetimeIndex(ctx.x["t_plus"]) > xd[a])[:1]
    y3 = F[Y]["y"].copy(); y3[nxt] = y3[nxt] * 7 + 3
    F3 = dict(F); F3[Y] = dict(y=y3, ok=F[Y]["ok"])
    assert not np.array_equal(fm(F, np.r_[P, nxt])["th_new"], fm(F3, np.r_[P, nxt])["th_new"])
    # мутация «стандартизация по всей выборке»: порча будущего меняет z пула
    monkeypatch.setattr(WF, "_z", lambda v, T: WF.WM.ztil(v, *WF.WM.std_stats(v, np.arange(len(v)))))
    assert not np.array_equal(fm(F)["th_new"], fm(F2)["th_new"])
