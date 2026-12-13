"""Р5-C6H1, G7/G8: мутанты карточки C6_CARD_h1.md разд. 5 № 1–9, 11 (№ 10 — K1: не делается, ждёт владельца; № 12 — правило R1 в `t4c2/rule.py`, не код ступеней).

Схема: детектор возвращает True, если нашёл ошибку; на честном коде — False, на каждом мутанте — True.
Подмены — monkeypatch (восстанавливаются; класс № 43).
"""
import numpy as np
import pandas as pd
import pytest

from models_v2 import daily as DL
from models_v2.gl3v.t4 import c1_stage as ST
from models_v2.gl3v.t4c6 import h1_feat as FE, h1_g as G, h1_walk as W
from models_v2.gl3v.t4c6.h1_syn import make_bars, make_panel

BARS = make_bars(260, seed=2, evening=True)
DAYS = pd.DatetimeIndex(sorted(BARS["begin"].dt.normalize().unique()))
E = pd.Timestamp("2019-12-31")
FR, FEAT = make_panel(n_days=700, n_tick=6, seed=21)
COLS = ["q", "xG", "rv", "n", "i", "nbar", "rr", "rvc"]


def det_own_day_in_nbar():  # № 1
    mod = BARS.copy()
    i = mod.index[mod["begin"] == DAYS[150] + pd.Timedelta(hours=10)][0]
    mod.loc[i, "open"] *= 1.05
    a, b = FE.n1_table(BARS, DAYS)["nbar"].iloc[150], FE.n1_table(mod, DAYS)["nbar"].iloc[150]
    return not (a == b)


def det_truncation():  # № 2, 7 (бар d + 1)
    D = DAYS[200]
    f0 = FE.ticker_features(BARS, "X").set_index("date")
    f1 = FE.ticker_features(BARS[BARS["begin"] < D + pd.Timedelta(days=1)], "X").set_index("date")
    return any(not np.array_equal(f0.loc[:D, c].to_numpy(float), f1.loc[:D, c].to_numpy(float), equal_nan=True) for c in COLS)


def det_q_constant():  # № 3
    q = FE.n1_table(BARS, DAYS)["q"].dropna()
    return bool(len(q) < 50 or q.std() < 1e-3)


def month_rows(m_end):
    return ((FR["date"] > m_end) & (FR["date"] <= m_end + pd.offsets.MonthEnd(1))).to_numpy()


def out(fr, feat, steps=None):
    return W.run_step("N1", fr, feat, fr["lf"].to_numpy(float), steps)


def det_norm_whole_sample():  # № 4
    far = E + pd.offsets.MonthEnd(2)
    bad = FEAT.assign(q=np.where(FEAT["date"] > far, FEAT["q"] * 6 + 4, FEAT["q"]))
    m = month_rows(E)
    return not np.array_equal(out(FR, FEAT)[0][m], out(FR, bad)[0][m])


def det_closed_plus_one():  # № 5
    bad = FR.assign(y=np.where(FR["tp"] > E, FR["y"] * 3.0, FR["y"]))
    m = month_rows(E)
    return not np.array_equal(out(FR, FEAT)[0][m], out(bad, FEAT)[0][m])


def det_shift():  # № 6
    for _, g in FEAT.groupby("ticker"):
        v, o = W.shifted(FEAT, "q").loc[g.index].to_numpy(float), g["q"].to_numpy(float)
        if not (np.isnan(v[:252]).all() and np.array_equal(v[252:], o[:-252])):
            return True
    return False


XG_REF = FE.ticker_features(BARS, "X")["xG"].to_numpy(float)


def det_rr_bars():  # № 7 (вечерние бары)
    return not np.allclose(FE.ticker_features(BARS, "X")["xG"].to_numpy(float), XG_REF, equal_nan=True)


def det_s_operator():  # № 8
    _, log = out(FR, FEAT)
    return any(abs(m["mean_a"] - 1.0) > 1e-9 for m in log if m["on"])


def mut_nbar_with_day_d(mp):
    mp.setattr(FE, "nbar", lambda s: s.rolling(FE.NBAR_WIN, min_periods=FE.NBAR_MIN).mean())


def mut_first_open_next_day(mp):
    mp.setattr(FE, "first_open", lambda b: b.groupby(b["begin"].dt.normalize())["open"].first().shift(-1))


def mut_no_night(mp):
    def night(allb):
        ir = DL.intraday_returns(allb)
        rv = (ir["r"] ** 2).groupby(ir["date"]).sum()
        return pd.DataFrame({"rv": rv, "n": 0.0, "i": rv, "ok": True})
    mp.setattr(FE, "night_part", night)


def mut_norm_all(mp):
    box, real = {}, W.x_of

    def x_of(*a, **k):
        box["x"] = real(*a, **k)
        return box["x"]
    mp.setattr(W, "x_of", x_of)  # μ, s — по всему ряду признака вместо пула
    mp.setattr(W.F, "std_fit", lambda Z: (np.array([np.nanmean(box["x"])]), np.array([np.nanstd(box["x"], ddof=1)])))


def mut_by_date(mp):
    real = ST.steps_of

    def steps(fr):
        return [s._replace(train=np.flatnonzero((fr["date"] < s.start).to_numpy())) for s in real(fr)]
    mp.setattr(ST, "steps_of", steps)


def mut_roll(mp):
    mp.setattr(W, "shifted", lambda f, c, k=252: f.groupby("ticker", sort=False)[c].transform(lambda s: pd.Series(np.roll(s.to_numpy(), k), index=s.index)))


def mut_shift_251(mp):
    mp.setattr(W, "shifted", lambda f, c, k=252: f.groupby("ticker", sort=False)[c].shift(251))


def mut_rr_all_bars(mp):
    mp.setattr(FE.DL, "main_session", lambda b: b)


def mut_rr_next_bar(mp):
    base = FE.rr_series
    mp.setattr(FE, "rr_series", lambda main: base(main) + base(main).shift(-1))


def mut_no_s(mp):
    mp.setattr(W.F, "apply_s", lambda hT, hR: (hR, float(np.mean(np.exp(hT)))))


CASES = [("1_nbar_with_day_d", mut_nbar_with_day_d, det_own_day_in_nbar), ("2_open_next_day", mut_first_open_next_day, det_truncation),
         ("3_no_night", mut_no_night, det_q_constant), ("4_norm_whole_sample", mut_norm_all, det_norm_whole_sample),
         ("5_closed_plus_one", mut_by_date, det_closed_plus_one), ("6_roll", mut_roll, det_shift), ("6_shift_251", mut_shift_251, det_shift),
         ("7_rr_all_bars", mut_rr_all_bars, det_rr_bars), ("7_rr_next_bar", mut_rr_next_bar, det_truncation), ("8_no_operator_s", mut_no_s, det_s_operator)]


@pytest.mark.parametrize("det", sorted({c[2] for c in CASES}, key=lambda f: f.__name__), ids=lambda f: f.__name__)
def test_honest_code_passes_detector(det):
    assert det() is False


@pytest.mark.parametrize("name,mut,det", CASES, ids=[c[0] for c in CASES])
def test_mutant_is_caught(name, mut, det, monkeypatch):
    mut(monkeypatch)
    assert det() is True


def test_mutant_9_read_beyond_limit_is_caught(tmp_path, monkeypatch):
    pd.concat([make_bars(40, seed=1, start="2025-12-01"), make_bars(40, seed=1, start="2026-01-15")], ignore_index=True).to_parquet(tmp_path / "ZZZ.parquet")
    monkeypatch.setattr(FE.M, "BARS", tmp_path)
    with pytest.raises(FE.data.ScopeError):
        FE.read_bars("ZZZ", pd.Timestamp("2026-03-02"))
    monkeypatch.setattr(FE, "LIMIT", pd.Timestamp("2026-03-02"))  # мутант: граница сдвинута
    assert len(FE.read_bars("ZZZ", pd.Timestamp("2026-03-02"))) > 0  # ... и чтение за 2025 проходит: тест выше на честном коде его бы поймал


# № 11: условия исполнения
OK0, OK2, OK3 = {"share": 0.95}, {"n_q2": 372}, {"xD": 0.2}


def det_guard():
    cond = G.conditions({"share": 0.5}, OK2, OK3)
    try:
        G.run_guarded("N1", cond, FR, FEAT, FR["lf"].to_numpy(float))
    except G.NotExecuted:
        return False
    return True


def det_thresholds():
    c = G.conditions
    return not (c({"share": 0.8999}, OK2, OK3)["N1"][0] is False and c({"share": 0.90}, OK2, OK3)["N1"][0] is True
                and c(OK0, {"n_q2": 199}, OK3)["N1"][0] is False and c(OK0, {"n_q2": 200}, OK3)["N1"][0] is True
                and c(OK0, OK2, {"xD": 0.9001})["G2"][0] is False and c(OK0, OK2, {"xD": -0.9})["G2"][0] is True
                and c(OK0, OK2, {"xD": -0.95})["G2"][0] is False)


def mut_no_guard(mp):
    mp.setattr(G, "run_guarded", lambda name, cond, fr, feat, lf0, **kw: W.run_step(name, fr, feat, lf0, **kw))


def mut_thr_avail(mp):
    mp.setattr(G, "AVAIL_MIN", 0.5)


def mut_thr_q2(mp):
    mp.setattr(G, "Q2_MIN", 100)


def mut_thr_corr(mp):
    mp.setattr(G, "CORR_MAX", 0.99)


def test_g8_honest_guard_and_thresholds():
    assert det_guard() is False and det_thresholds() is False
    assert G.conditions({"share": 0.95}, OK2, {"xD": 0.95})["G2"] == (False, "не исполняется: дубль D1")
    assert "Р-Г0" in G.conditions({"share": 0.5}, OK2, OK3)["N1"][1]
    assert "нет строк" in G.conditions(OK0, {"n_q2": 5}, OK3)["N1"][1]


@pytest.mark.parametrize("mut,det", [(mut_no_guard, det_guard), (mut_thr_avail, det_thresholds), (mut_thr_q2, det_thresholds), (mut_thr_corr, det_thresholds)],
                         ids=["11_no_guard", "11_avail_threshold", "11_q2_threshold", "11_corr_threshold"])
def test_mutant_11_condition_ignored_is_caught(mut, det, monkeypatch):
    mut(monkeypatch)
    assert det() is True


def test_controls_carry_parent_family_and_same_column():
    """№ 12 (в части кода ступеней): контроль не отдельная ступень — то же семейство и тот же признак, что у родителя; в слоте допустимых контролей нет."""
    for ctl, par in (("N1p", "N1"), ("N1k", "N1"), ("G2p", "G2"), ("G2k", "G2")):
        assert G.FAMILY[ctl] == par and W.SPEC[ctl][0] == W.SPEC[par][0] and W.SPEC[ctl][1] in ("shift", "perm")
    assert W.SPEC["N1"][1] is None and W.SPEC["G2"][1] is None
