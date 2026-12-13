"""Р5-C6H22: SB — PIT-детектор рыночного сдвига: μ, s, CUSUM (известный ответ), сигнал b, ψ, условие Р-Г5, вложение, контроли SBp и к2 (карточка C6_CARD_h22, ступень S2)."""
from __future__ import annotations

import functools
import itertools

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_fit as F
from models_v2.gl3v.t4c6 import h22_g as G, h22_lvl as L, h22_sb as SB, h22_syn as W


def _series(v, start="2010-01-04") -> pd.Series:
    return pd.Series(np.asarray(v, float), index=pd.bdate_range(start, periods=len(v)))


def _alt(n_before=300, shift=3.0, n_after=40) -> np.ndarray:
    base = np.where(np.arange(n_before + n_after) % 2 == 0, 1.0, -1.0)
    return base + np.where(np.arange(n_before + n_after) >= n_before, shift, 0.0)


def test_std_u_known_answer_ddof1_and_before_t():
    u = SB.std_u(np.array([1.0, 2.0, 3.0, 10.0]), min_s=2)
    assert np.isnan(u[:2]).all()
    assert np.isclose(u[2], (3.0 - 1.5) / np.sqrt(0.5))     # μ, s по [1, 2], ddof = 1
    assert np.isclose(u[3], (10.0 - 2.0) / 1.0)             # μ = 2, s = 1 по [1, 2, 3]; сам день t не входит


def test_std_u_future_does_not_change_past():
    m = np.sin(np.arange(400) / 7.0)
    a, b = SB.std_u(m), SB.std_u(np.where(np.arange(400) >= 300, m + 5.0, m))
    assert np.isfinite(a[300 - 1]) and np.array_equal(a[:300], b[:300], equal_nan=True)
    assert np.isnan(a[:SB.MIN_SESS]).all() and np.isfinite(a[SB.MIN_SESS])


def test_cusum_known_answer_strict_threshold_and_reset():
    assert SB.cusum(np.array([3.0, 3.0, 3.0, 0.0])).tolist() == [False, False, True, False]   # S = 2,5; 5,0 (не > 5); 7,5
    assert SB.cusum(np.array([10.5, 0.5, 0.5])).tolist() == [True, False, False]               # после тревоги S = 0
    assert SB.cusum(np.array([np.nan, 6.0])).tolist() == [False, True]
    assert not SB.cusum(np.array([-9.0, 5.4, 0.0])).any() and SB.cusum(np.array([5.51])).all()


def test_detector_finds_set_shift_not_before_and_with_delay():
    m = _series(_alt())
    al = SB.alarms(m)
    idx = np.flatnonzero(al.to_numpy())
    mm, ref = m.to_numpy(), []
    s = 0.0
    for j in range(len(mm)):                                     # независимая медленная реализация
        if j < SB.MIN_SESS:
            continue
        s = max(0.0, s + (mm[j] - mm[:j].mean()) / mm[:j].std(ddof=1) - 0.5)
        if s > 5.0:
            ref.append(j)
            s = 0.0
    assert idx.tolist() == ref and idx[0] == 302                 # сдвиг в сессии 300: u ≈ 3 даёт S = 2,5; 4,96; 7,4 — первая тревога на третий день
    assert idx.min() >= 300 + 2                                  # не раньше сдвига; задержка не меньше двух сессий
    assert not SB.alarms(_series(_alt(shift=0.0))).any()         # без сдвига тревог нет


def test_signal_window_known_answer_and_dates_between_sessions():
    al = _series(np.zeros(400)).astype(bool)
    al.iloc[100] = True
    d = al.index.to_numpy("datetime64[ns]")
    b = SB.signal(d, al)
    assert b[:100].sum() == 0 and b[100:166].all() and b[166:].sum() == 0     # 66 сессий, считая день тревоги
    half = np.timedelta64(12, "h")                                            # момент вне сессий: по последней сессии ≤ d
    assert SB.signal(np.array([d[165] + half], "datetime64[ns]"), al)[0] == 1 and SB.signal(np.array([d[166] + half], "datetime64[ns]"), al)[0] == 0


def test_signal_pit_future_alarms_ignored():
    al = _series(np.zeros(400)).astype(bool)
    al.iloc[[100, 300]] = True
    d = al.index.to_numpy("datetime64[ns]")
    al2 = al.copy()
    al2.iloc[300] = False
    assert np.array_equal(SB.signal(d, al)[:300], SB.signal(d, al2)[:300])


def test_mkt_level_min_tickers_no_ffill_and_rolling_weekly():
    t = pd.bdate_range("2020-01-01", periods=8)
    rows = []
    for i in range(14):
        for k, d in enumerate(t):
            if k == 6 and i >= 11:                                # день 7: 11 бумаг из 14 < 12
                continue
            rows.append((f"T{i:02d}", d, float(np.exp(i + 0.1 * k))))
    m = SB.mkt_level(pd.DataFrame(rows, columns=["ticker", "t", "y"]))
    assert list(m.index) == [d for k, d in enumerate(t) if k >= 4 and k != 6]    # RV^w — с пятого наблюдения; дня с 11 бумагами нет
    k = 4
    want = np.mean([np.log(np.mean([np.exp(i + 0.1 * j) for j in range(k - 4, k + 1)])) for i in range(14)])
    assert np.isclose(m.iloc[0], want)


def test_condition_and_refusal():
    b = np.zeros(1000, int)
    b[:499] = 1
    assert SB.condition(b) == (499, False)
    b[499] = 1
    assert SB.condition(b) == (500, True)
    fr, lf, st = _pipe()[:3]
    try:
        SB.sb_walk(fr, st, lf, np.zeros(len(fr), int))
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_psi_clip_and_exact_optimum():
    y = np.exp(np.linspace(-1, 1, 50))
    assert np.isclose(SB.fit_psi(y, np.log(y) - 0.4 + 0.0) - 0.4, F.level_l1(y, np.log(y) - 0.4) - 0.4)
    assert SB.fit_psi(y, np.log(y) - 3.0) == SB.PSI_MAX and SB.fit_psi(y, np.log(y) + 3.0) == -SB.PSI_MAX
    grid = np.linspace(-SB.PSI_MAX, SB.PSI_MAX, 2001)
    lf = np.log(y) - 0.2 + 0.3 * np.sin(np.arange(50))
    best = grid[np.argmin([np.mean(F.qlike_ln(y, lf + p)) for p in grid])]
    assert abs(best - SB.fit_psi(y, lf)) < 2e-3                      # argmin по сетке = оптимум ln mean(y/F)


def test_constants_are_the_card_constants():
    assert (SB.K_CUSUM, SB.H_ALARM, SB.WIN, SB.MIN_SESS, SB.MIN_TICK, SB.RVW, SB.MIN_ROWS, SB.MIN_B) == (0.5, 5.0, 66, 250, 12, 5, 500, 250)
    assert SB.PSI_MAX == np.log(2.0)


def test_pairs_before_known_answer(monkeypatch):
    monkeypatch.setattr(G, "H", 2)
    t = pd.bdate_range("2016-12-26", periods=6)                    # 26, 27, 28, 29, 30 дек. и 2 янв.
    obs = pd.DataFrame({"ticker": "A", "t": t, "y": 1.0})
    al = pd.Series([False, True, False, False, False, False], index=t)
    # пары (d, t⁺ = d + 2): (26→28), (27→29), (28→30), (29→02.01); t⁺ < 2017-01-01: первые три; b_d = 1 для d = 27, 28 (окно 66)
    assert G.pairs_before(obs, al, pd.Timestamp("2017-01-01")) == 2


@functools.lru_cache(maxsize=None)
def _pipe():
    fr0, lf = W.alt_world(n_days=1100, seed=7)
    fr = W.with_shift(W.with_shift(fr0, 400, 1.0, 150), 950, 1.0, 120)   # второй эпизод вне окон сдвига SBp на 252 от первого
    obs = L.rv_obs(fr)
    al = SB.alarms(SB.mkt_level(obs))
    b = SB.signal(fr["date"].to_numpy("datetime64[ns]"), al)
    st = W.monthly_steps(fr)
    return fr, lf, st, al, b, SB.sb_walk(fr, st, lf, b), SB.sb_walk(fr, st, lf, SB.shift_b(fr, b), require=False)


def _ql(fr, out, lo, hi) -> float:
    m = ((fr["date"] >= lo) & (fr["date"] <= hi)).to_numpy()
    return float(np.mean(F.qlike_ln(fr["y"].to_numpy(float)[m], out[m])))


def test_pipeline_finds_both_episodes_not_before_shift():
    fr, lf, st, al, b, *_ = _pipe()
    cal = W.tp_calendar(fr)
    hits = al.index[al.to_numpy()]
    assert len(hits) >= 2 and hits.min() >= cal[400]               # первая тревога — не раньше сдвига
    assert ((hits >= cal[400]) & (hits < cal[400 + 20])).any() and ((hits >= cal[950]) & (hits < cal[950 + 20])).any()
    assert SB.condition(b)[1]


def test_pipeline_pit_future_y_does_not_change_past_b():
    fr, lf, st, al, b, *_ = _pipe()
    D = pd.Timestamp(W.tp_calendar(fr)[700])
    bad = fr.assign(y=np.where((fr["tp"] > D).to_numpy(), fr["y"] * 30.0, fr["y"]))
    b2 = SB.signal(bad["date"].to_numpy("datetime64[ns]"), SB.alarms(SB.mkt_level(L.rv_obs(bad))))
    m = (fr["date"] <= D).to_numpy()
    assert b[m].sum() > 0 and np.array_equal(b[m], b2[m])


def test_psi_learned_on_first_episode_helps_second_and_control_does_not():
    fr, lf, st, al, b, sb, sbp = _pipe()
    out, log = sb
    cal = W.tp_calendar(fr)
    lo, hi = cal[950], cal[1090]
    assert 0.0 < log[-1]["psi"] <= SB.PSI_MAX and max(r["psi"] for r in log) > 0.4
    gain = _ql(fr, lf, lo, hi) - _ql(fr, out, lo, hi)
    gain_p = _ql(fr, lf, lo, hi) - _ql(fr, sbp[0], lo, hi)
    assert gain > 0.1 and abs(gain_p) < 0.05 and gain > gain_p + 0.1   # SBp разрушает привязку к дате: выигрыша нет


def test_nesting_no_signal_or_few_rows_is_input_bitwise():
    fr, lf, st, al, b, (out, log), _ = _pipe()
    assert np.array_equal(SB.sb_walk(fr, st, lf, np.zeros(len(fr), int), require=False)[0], lf)
    assert np.array_equal(out[b == 0], lf[b == 0])                     # вне окна сигнала ψ·b = 0 побитно
    early = [r for r in log if r["n_b"] < SB.MIN_B]
    assert early and all(r["psi"] == 0.0 for r in early) and np.array_equal(out[st[0].test], lf[st[0].test])


def test_shift_b_no_wrap_and_perm_b_blocks_no_roll():
    fr, lf, st, al, b, *_ = _pipe()
    d = fr["date"].to_numpy("datetime64[ns]")
    u = np.unique(d)
    sh = SB.shift_b(fr, b)
    v = pd.Series(b).groupby(d).first().reindex(u).to_numpy(int)
    sv = pd.Series(sh).groupby(d).first().reindex(u).to_numpy(int)
    assert (sv[:SB.SHIFT] == 0).all() and np.array_equal(sv[SB.SHIFT:], v[:-SB.SHIFT])
    assert sv[SB.SHIFT:].sum() == v[:-SB.SHIFT].sum() and sv.sum() < v.sum()      # хвост не вернулся в начало (нет np.roll)


def test_perm_b_is_whole_blocks_in_other_order_no_roll():
    n = 334
    d = pd.bdate_range("2020-01-01", periods=n)
    fr = pd.DataFrame({"date": np.repeat(d, 2), "ticker": ["A", "B"] * n})
    v = (np.random.default_rng(0).random(n) < 0.5).astype(int)
    b = np.repeat(v, 2)
    pb = SB.perm_b(fr, b)
    pv = pb[::2]
    assert np.array_equal(pb[::2], pb[1::2]) and not np.array_equal(pv, v) and np.array_equal(SB.perm_b(fr, b), pb)   # seed фиксирован
    ch = [v[i:i + 66] for i in range(0, n, 66)]                       # 5 блоков по 66 и хвост из 4
    assert any(np.array_equal(pv, np.concatenate([ch[k] for k in p])) for p in itertools.permutations(range(6)))
