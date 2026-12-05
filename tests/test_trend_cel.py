"""Т-004, Л19: движок CEL — известные ответы на синтетике (Дончиан, Supertrend, фильтр, оба исполнения, H4, дневной ряд, мера, K) и мутации.

Мутация = подложенная ошибка: `caught(check, ...)` — проверка обязана упасть на мутантe (и проходить на настоящем коде). Тест в сеть и к данным ≥ 2022 не ходит;
только сохранённые позиции диссертации (якорь) читаются из репозитория.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
import cel_dannye as D  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_vorota as V  # noqa: E402

COMM = M.COMM


def caught(check, *a, **k):
    """True, если проверка упала (мутант пойман)."""
    try:
        check(*a, **k)
    except AssertionError:
        return True
    return False


def mkbars(c, o=None, h=None, l=None, day=None, fown=None, fmkt=None):
    c = np.asarray(c, float)
    n = len(c)
    day = np.datetime64("2020-01-01") + np.arange(n) if day is None else np.asarray(day, "datetime64[D]")
    days, didx = np.unique(day, return_inverse=True)
    z = np.zeros(n, np.int8)
    return D.Bars(o=c.copy() if o is None else np.asarray(o, float), h=c.copy() if h is None else np.asarray(h, float),
                  l=c.copy() if l is None else np.asarray(l, float), c=c, day=day, didx=didx.astype(np.int64), days=days, cal=np.arange(len(days)),
                  fown=z if fown is None else np.asarray(fown, np.int8), fmkt=z if fmkt is None else np.asarray(fmkt, np.int8))


def pt(strat="S3", tf="D", a=3, b=1, shorts=False, filt="f0"):
    return G.Point(strat, tf, a, b, shorts, filt)


# ───────────── сетка ─────────────
def test_grid_counts_names_and_neighbours():
    g = G.krug1()
    assert (len(g), len(G.points("S3")), len(G.points("S4"))) == (300, 156, 144) and len({p.name for p in g}) == 300
    assert [len(G.points("S3")) for _ in range(1)] == [156]
    p = G.Point("S3", "D", 55, 1, True, "own")
    assert sorted(x.a for x in G.neighbours(p)) == [40, 80] and all((x.b, x.shorts, x.filt) == (1, True, "own") for x in G.neighbours(p))
    assert [x.a for x in G.neighbours(G.Point("S3", "H1", 100, 2, False, "f0"))] == [200]            # край сетки — один сосед
    q = G.Point("S4", "H4", 20, 4, True, "f0")
    assert sorted((x.a, x.b) for x in G.neighbours(q)) == [(20, 3), (20, 5), (40, 4)]
    assert G.Point("S3", "D", 20, 2, False, "f0").m_exit == 10 and G.Point("S3", "D", 20, 1, False, "f0").m_exit == 20


# ───────────── Дончиан ─────────────
C9 = [10, 10, 10, 11, 12, 12, 9, 8, 13]


def check_donch():
    b = mkbars(C9)
    assert list(S.signal(b, pt(a=3, b=1))) == [0, 0, 0, 1, 1, 1, 0, 0, 1]                      # только длинные: вход пробоем, выход за нижней границей M = N
    assert list(S.signal(b, pt(a=3, b=1, shorts=True))) == [0, 0, 0, 1, 1, 1, -1, -1, 1]       # с короткими: переворот
    c = mkbars([10, 10, 10, 10, 11, 12, 11.5, 10.9, 10.9])
    assert list(S.signal(c, pt(a=4, b=2))) == [0, 0, 0, 0, 1, 1, 1, 0, 0]                      # M = N/2 = 2: выход раньше
    assert list(S.signal(c, pt(a=4, b=1))) == [0, 0, 0, 0, 1, 1, 1, 1, 1]                      # M = N = 4: ещё держим


def test_donchian_known_answer_and_lookahead_mutation(monkeypatch):
    check_donch()
    monkeypatch.setattr(S, "prev_max", lambda x, w: pd.Series(x).rolling(w).max().values)       # мутация: канал включает текущий бар
    monkeypatch.setattr(S, "prev_min", lambda x, w: pd.Series(x).rolling(w).min().values)
    assert caught(check_donch)


def naive_donch(h, l, c, n, m, shorts):
    """Независимая запись правила карточки: срезы окон, цикл на Python."""
    s, out = 0, []
    for t in range(len(c)):
        if t < n:
            out.append(0)
            continue
        up, dn = c[t] > max(h[t - n:t]), c[t] < min(l[t - n:t])
        if s == 1:
            s = -1 if (dn and shorts) else (0 if c[t] < min(l[t - m:t]) else 1)
        elif s == -1:
            s = 1 if up else (0 if c[t] > max(h[t - m:t]) else -1)
        else:
            s = 1 if up else (-1 if (dn and shorts) else 0)
        out.append(s)
    return out


def test_donchian_equals_naive_loop_on_random_walk():
    c, o, h, l = walk(600, seed=5)
    for n, m in ((20, 20), (20, 10), (55, 27), (120, 60)):
        for shorts in (True, False):
            assert list(S.donchian_state(h, l, c, n, m, shorts)) == naive_donch(h, l, c, n, m, shorts), (n, m, shorts)


def walk(n=400, seed=3):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 0.002, n))
    return c, o, np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.004, n))), np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.004, n)))


def check_causal(points=(pt("S3", a=20, b=2, shorts=True), pt("S4", a=10, b=3, shorts=True))):
    c, o, h, l = walk()
    for p in points:
        full = S.signal(mkbars(c, o, h, l), p)
        for k in (60, 150, 299):
            part = S.signal(mkbars(c[:k], o[:k], h[:k], l[:k]), p)
            assert list(full[:k]) == list(part), (p.name, k)                                       # состояние на t не зависит от баров после t


def test_signal_uses_only_past_bars_and_centered_channel_mutation(monkeypatch):
    check_causal()
    real = S.donchian_state
    monkeypatch.setattr(S, "donchian_state", lambda *a: np.r_[real(*a)[1:], 0].astype(np.int8))     # мутация: сигнал на t берёт закрытие t + 1
    assert caught(check_causal, (pt("S3", a=20, b=2, shorts=True),))


# ───────────── Supertrend ─────────────
def test_supertrend_matches_dissertation_code_and_flips():
    spec = importlib.util.spec_from_file_location("rc2", ROOT / "moex_volatility/scripts/strategies_rolling_calib_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    c, o, h, l = walk(500, seed=11)
    for p, mult in ((10, 3), (20, 2), (14, 4)):
        _, ref = m.calc_supertrend(h, l, c, p, float(mult))
        assert list(S.supertrend_dir(h, l, c, p, mult)) == list(ref.astype(np.int8)), (p, mult)
    up = np.r_[np.linspace(100, 160, 80), np.linspace(160, 90, 80)]
    b = mkbars(up, h=up + 0.5, l=up - 0.5)
    ls, lo = S.signal(b, pt("S4", a=10, b=2, shorts=True)), S.signal(b, pt("S4", a=10, b=2, shorts=False))
    assert ls[70] == 1 and ls[-1] == -1 and 1 in set(ls[:100]) and -1 in set(ls[90:])             # переворот вверх, затем вниз
    assert (lo == np.maximum(ls, 0)).all() and lo[-1] == 0                                           # только длинные: короткая сторона обнуляется


# ───────────── фильтр SMA 200 ─────────────
def test_filter_masks_sides():
    st = np.array([1, 1, -1, -1, 0, 1], np.int8)
    fl = np.array([1, -1, -1, 1, 1, 0], np.int8)
    assert list(S.apply_filter(st, fl)) == [1, 0, -1, 0, 0, 0]


def synth_frames(n_days=300, tickers=("AFLT", "ALRS"), start="2020-01-01", ends_flat=230):
    days = pd.bdate_range(start, periods=n_days)
    close = np.where(np.arange(n_days) < ends_flat, 100.0, 100.0 + 2.0 * (np.arange(n_days) - ends_flat + 10))
    d, h = [], []
    for t in tickers:
        d.append(pd.DataFrame({"ticker": t, "date": days, "open": close, "high": close + 0.1, "low": close - 0.1, "close": close, "volume": 1}))
        prev = np.r_[close[0], close[:-1]]
        for hr in range(9):
            cc = prev + (close - prev) * (hr + 1) / 9
            h.append(pd.DataFrame({"ticker": t, "datetime": days + pd.Timedelta(hours=10 + hr), "open": cc - 0.01, "high": cc + 0.02, "low": cc - 0.02,
                                   "close": cc, "volume": 1}))
    idx = pd.Series(close, index=days)
    return pd.concat(d, ignore_index=True), pd.concat(h, ignore_index=True), idx


def rw_market(tickers=("AFLT", "ALRS", "SBER"), n_days=900, start="2014-06-09"):
    """Случайные блуждания по бумагам (свои у каждой), дневные бары и часовые, собранные из тех же дней."""
    days = pd.bdate_range(start, periods=n_days)
    d, h, closes = [], [], {}
    for k, t in enumerate(tickers):
        c, o, hi, lo = walk(n_days, seed=20 + k)
        closes[t] = (c, o, hi, lo)
        d.append(pd.DataFrame({"ticker": t, "date": days, "open": o, "high": hi, "low": lo, "close": c, "volume": 1}))
        for hr in range(9):
            cc = np.r_[o[0], c[:-1]] + (c - np.r_[o[0], c[:-1]]) * (hr + 1) / 9
            h.append(pd.DataFrame({"ticker": t, "datetime": days + pd.Timedelta(hours=10 + hr), "open": cc, "high": cc * 1.001, "low": cc * 0.999, "close": cc, "volume": 1}))
    idx = pd.Series(walk(n_days, seed=99)[0], index=days)
    return D.build_market(pd.concat(d), pd.concat(h), idx, "razrabotka", pd.Timestamp("2021-12-30")), closes


def test_point_end_to_end_equals_independent_calculation_on_daily_bars():
    mk, closes = rw_market()
    kr = pd.Series(0.07, index=pd.date_range("2013-01-01", "2022-01-01"))
    p = pt("S3", "D", a=20, b=2, shorts=True)
    r = R.run_point(mk, p, kr)
    rets, expo = [], []
    for c, o, hi, lo in closes.values():
        s = np.array(naive_donch(hi, lo, c, 20, 10, True), float)
        pos = np.r_[0.0, s[:-1]]
        lr = np.r_[0.0, np.diff(np.log(c))]
        net = pos * lr - COMM * np.abs(np.diff(pos, prepend=0.0))
        m = pd.bdate_range("2014-06-09", periods=len(c)) >= pd.Timestamp("2015-01-05")
        rets.append(net[m].sum() / (m.sum() / 252) * 100)
        expo.append(np.abs(pos[m]).mean() * 100)
    assert r["ret"] == pytest.approx(np.mean(rets), abs=0.01) and r["expo"] == pytest.approx(np.mean(expo), abs=0.1)
    assert R.run_point(mk, pt("S3", "D", a=20, b=2, shorts=True, filt="own"), kr)["expo"] < r["expo"]       # фильтр только убирает позиции


def check_filter_day():
    d, h, idx = synth_frames()
    mk = D.build_market(d, h, idx, "razrabotka", pd.Timestamp("2021-12-30"))
    bd, bh = mk.bars["D"]["AFLT"], mk.bars["H1"]["AFLT"]
    k = 230                                                                                         # первый день, когда закрытие выше SMA 200
    assert bd.fown[k - 1] == 0 and bd.fown[k] == 1                                                  # D-бар: закрытие этого же дня
    assert (bh.fown[k * 9:(k + 1) * 9] == 0).all() and (bh.fown[(k + 1) * 9:(k + 2) * 9] == 1).all()   # внутридневной: вчерашний завершённый день
    assert (bd.fmkt[k] == 1) and (bh.fmkt[k * 9] == 0) and (bh.fmkt[(k + 1) * 9] == 1)             # рынок — так же, по индексу


def test_filter_uses_last_completed_day_on_intraday_and_today_mutation(monkeypatch):
    check_filter_day()
    real = D.asof_flag
    monkeypatch.setattr(D, "asof_flag", lambda rd, rf, bd, strict: real(rd, rf, bd, False))        # мутация: сегодняшний день на внутридневном баре
    assert caught(check_filter_day)


# ───────────── H4, дневной ряд, исполнение ─────────────
def test_h4_blocks_and_short_last_block():
    d1 = pd.Timestamp("2020-03-02")
    rows = [(d1 + pd.Timedelta(hours=10 + i), 10 + i, 20 + i, 5 + i, 11 + i) for i in range(9)] + [(d1 + pd.Timedelta(days=1, hours=10 + i), 1, 2, 0.5, 1.5) for i in range(5)]
    h = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close"]).assign(ticker="AFLT", volume=1)
    o = D.to_h4(h)
    assert list(o["n"]) == [4, 4, 1, 4, 1]                                                         # последний блок дня короче
    b0 = o.iloc[0]
    assert (b0["open"], b0["high"], b0["low"], b0["close"]) == (10, 23, 5, 14) and o.iloc[2]["open"] == 18 and o.iloc[2]["close"] == 19


def two_day_bars():
    c = [100, 101, 102, 103, 104, 105]
    day = ["2020-01-02"] * 3 + ["2020-01-03"] * 3
    return mkbars(c, o=[100, 100.5, 101.5, 102.5, 103.5, 104.5], day=day)


def check_series():
    b = two_day_bars()
    s = np.array([0, 1, 1, 1, 0, 0], np.int8)
    r = M.bar_series(b, s)
    assert np.allclose(r["pos"], [1 / 3, 2 / 3]) and np.allclose(r["cost"], [COMM, COMM]) and list(r["entries"]) == [1, 0]
    assert np.allclose(r["g_close"], [np.log(102 / 101), np.log(104 / 102)])                        # close: позиция с закрытия бара сигнала
    # next: бар 2 — от открытия 101.5 до закрытия 102; бары 3, 4 — как close; бар 5 — разрыв закрытие 104 → открытие 104.5 у прежней позиции
    assert np.allclose(r["g_next"], [np.log(102 / 101.5), np.log(103 / 102) + np.log(104 / 103) + np.log(104.5 / 104)])


def test_two_executions_daily_series_known_answer_and_mutations():
    check_series()
    orig = M.bar_series

    def mut_next_in_signal_bar(b, s, comm=COMM):                                                    # мутация: next исполняет в баре сигнала
        r = orig(b, s, comm)
        r["g_next"] = np.bincount(b.didx, weights=s * np.log(b.c / b.o), minlength=len(b.days))
        return r

    def mut_no_cost_flip(b, s, comm=COMM):                                                          # мутация: комиссия за переворот как за одну сторону
        r = orig(b, s, comm)
        p = np.r_[0, s[:-1]].astype(float)
        r["cost"] = comm * np.bincount(b.didx, weights=(p != np.r_[0.0, p[:-1]]).astype(float), minlength=len(b.days))
        return r
    M.bar_series = mut_next_in_signal_bar
    try:
        assert caught(check_series)
    finally:
        M.bar_series = orig
    def check_flip():                                                                               # переворот: |Δ| = 2 — комиссия 2 × 0,05 %
        b = mkbars([100, 101, 102, 103, 104])
        s = np.array([0, 1, -1, -1, 0], np.int8)
        assert np.allclose(M.bar_series(b, s)["cost"], COMM * np.array([0, 0, 1, 2, 0]))            # p = [0,0,1,−1,−1]: |Δ| = 0,0,1,2,0
    check_flip()
    M.bar_series = mut_no_cost_flip
    try:
        assert caught(check_flip)                                                                   # мутант считает 1 вместо 2 — тест падает
    finally:
        M.bar_series = orig


# ───────────── портфель и показатели ─────────────
def one_ticker_wide(n=100, g=0.001, pos=1.0):
    dates = np.datetime64("2020-01-01") + np.arange(n)
    P, Gm, C, E = (np.zeros((n, M.NT)) for _ in range(4))
    Mk = np.zeros((n, M.NT), bool)
    P[:, 0], Gm[:, 0], Mk[:, 0] = pos, g, True
    C[0, 0] = COMM * abs(pos)
    E[0, 0] = 0
    return M.Wide(dates=dates, P=P, G=Gm, C=C, Ct=C, E=E, M=Mk)


def check_indicators():
    w = one_ticker_wide()
    rows = M.rows_of(w, "2020-01-01", "2030-01-01")
    v = M.indicators(w, rows, pd.Series(0.10, index=pd.date_range("2019-12-01", "2021-01-01")), D.TICKERS)
    net = np.full(100, 0.001)
    net[0] -= COMM
    assert v["ret"] == pytest.approx(round(net.sum() / (100 / 252) * 100, 2)) and v["expo"] == 100.0 and v["dd"] == 0.0 and v["wr"] == 100.0
    wt = 1 / 17
    total = net * wt + (1 - wt) * 0.10 / 365                                                       # 1/17 — в бумаге, остальное лежит под ставку
    ex = total - 0.10 / 365
    assert v["sharpe"] == pytest.approx(round(ex.mean() * np.sqrt(252) / total.std(ddof=1), 3), abs=1e-9)


def test_indicators_known_answer_and_short_series_nan():
    check_indicators()
    w = one_ticker_wide(n=20)
    assert np.isnan(M.sharpe(w, M.rows_of(w, "2020-01-01", "2030-01-01"), pd.Series(0.1, index=pd.date_range("2019-12-01", "2021-01-01"))))   # < 30 дней — NaN
    w2 = one_ticker_wide(g=-0.001)                                                                  # перепутанный знак доходности: просадка и Шарп меняются
    r = M.rows_of(w2, "2020-01-01", "2030-01-01")
    assert M.indicators(w2, r, pd.Series(0.1, index=pd.date_range("2019-12-01", "2021-01-01")), D.TICKERS)["dd"] < -9


def test_lags_mera_k_and_admission():
    s3 = {"sharpe": 0.62, "ret": 16.4, "dd": -34.9, "wr": 51.6}
    assert max(M.lags("S3", {**s3, "sharpe": 1.5, "ret": 30, "dd": -10, "wr": 60}).values()) == 0.0   # превышение цели в меру не входит
    lg = M.lags("S3", {**s3, "dd": -52.35})
    assert lg["dd"] == pytest.approx(0.5) and M.mera("S3", {**s3, "dd": -52.35}) == pytest.approx(0.5)  # просадка глубже цели на 50 %
    assert M.lags("S3", {**s3, "sharpe": 0.31})["sharpe"] == pytest.approx(0.5)
    assert M.mera("S4", {"sharpe": 0.46, "ret": 14.8, "dd": -28.0, "wr": 52.2}) == pytest.approx(0.5)
    mera = {"a": 0.2, "b": 0.5, "c": 0.8}
    assert M.k_values(mera, {"a": ["b"], "b": ["a", "c"], "c": ["b"]}) == pytest.approx({"a": 0.35, "b": 0.5, "c": 0.65})
    assert M.admitted(0.5, 0.2, 0.3, 0.26) and not M.admitted(0.5, 0.2, 0.3, 0.24)                   # next: Шарп упал более чем вдвое
    assert not M.admitted(0.5, -0.1, 0.9, 0.5) and not M.admitted(0.5, 0.2, 0.0, 0.5)               # половина с Шарпом ≤ 0
    assert (M.planka(0.04, 1, 1), M.planka(0.18, 1, 1), M.planka(0.6, 1, 1), M.planka(0.0, 1, 1), M.planka(0.04, 1, -1)) == (4, 2, 0, 5, -1)


# ───────────── обрезка данных ─────────────
def write_synth(tmp):
    d, h, idx = synth_frames(n_days=40, tickers=("AFLT",), start="2021-12-10")
    d, h = d.copy(), h.copy()
    p = {"daily": tmp / "d.parquet", "hourly": tmp / "h.parquet", "imoex": tmp / "i.parquet", "rate": tmp / "r.parquet"}
    d.to_parquet(p["daily"], index=False)
    h.to_parquet(p["hourly"], index=False)
    ii = pd.DataFrame({"begin": [f"{x:%Y-%m-%d} 10:00:00" for x in idx.index], "close": idx.values})
    ii.to_parquet(p["imoex"], index=False)
    pd.DataFrame({"date": pd.bdate_range("2021-12-01", periods=60), "value": 8.5, "ticker": "KEY"}).to_parquet(p["rate"], index=False)
    return p


def check_dev_cut(tmp):
    p = write_synth(tmp)
    assert D.read_bars("razrabotka", p["daily"], p["hourly"])[0]["date"].max() > pd.Timestamp("2021-12-20")        # данные до конца разработки есть
    mk = D.load_market("razrabotka", p["daily"], p["hourly"], p["imoex"], p["rate"])
    last = np.datetime64("2021-12-30")
    assert max(b.days.max() for tf in D.TFS for b in mk.bars[tf].values()) <= last                 # ни одного бара 2022 года (подложены строки 2022-01-…)
    assert mk.cal["D"].max() <= last and mk.rate.index.max() <= pd.Timestamp("2021-12-30")
    assert D.read_imoex("razrabotka", p["imoex"]).index.max() <= pd.Timestamp("2021-12-30")


def test_dev_loader_cuts_2022_rows_and_mutation_without_cut(tmp_path, monkeypatch):
    p = write_synth(tmp_path)
    assert pd.read_parquet(p["daily"])["date"].max() >= pd.Timestamp("2022-01-10")                 # подложенные строки 2022 в файле есть
    check_dev_cut(tmp_path)
    monkeypatch.setattr(D, "_cut_filter", lambda col, last, is_str=False: None)                     # мутация: фильтра при чтении нет
    with pytest.raises(RuntimeError):                                                              # охранник не даёт молча отдать бар 2022 года
        D.read_bars("razrabotka", p["daily"], p["hourly"])
    assert caught_any(check_dev_cut, tmp_path)


def caught_any(check, *a):
    try:
        check(*a)
    except (AssertionError, RuntimeError):
        return True
    return False


def test_gate_mode_closed_outside_open_command():
    with pytest.raises(PermissionError):
        D.read_bars("vorota")
    with D.gate():
        assert D.last_day("vorota") == pd.Timestamp("2026-02-03")
    with pytest.raises(PermissionError):
        D.last_day("vorota")
    assert D.last_day("razrabotka") == pd.Timestamp("2021-12-30") and D.HARD == pd.Timestamp("2026-02-27")


# ───────────── ворота ─────────────
def gate_market(mode):
    assert D.last_day(mode) == pd.Timestamp("2026-02-03")                                           # внутри gate режим открыт
    d, h, idx = synth_frames(n_days=1400, tickers=("AFLT", "ALRS", "SBER"), start="2020-06-01", ends_flat=100)
    return D.build_market(d, h, idx, mode, pd.Timestamp("2026-02-03"))


P3, P4 = "S3-D-N20-MN-LS-f0", "S4-D-p10-m3-LS-f0"


def paths(tmp):
    return {"propusk": tmp / "propuska.csv", "vorota": tmp / "vorota.csv", "outroot": tmp / "vorota", "loader": gate_market,
            "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))}


def give_pass(tmp):
    (tmp / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{P3},{P4},P-1\n", encoding="utf-8")


def refuses(*a, **k):
    try:
        V.open_pair(*a, **k)
    except SystemExit:
        return True
    return False


def check_gate(tmp):
    kw = paths(tmp)
    assert refuses(P3, P4, **kw)                                                                    # без пропуска — отказ
    assert not kw["vorota"].exists()
    give_pass(tmp)
    row = V.open_pair(P3, P4, **kw)
    assert row["num"] == 1 and kw["vorota"].exists() and (kw["outroot"] / "1" / f"{P3}.parquet").exists()
    assert refuses(P3, P4, **kw)                                                                    # та же пара второй раз — отказ
    assert len(V.read_rows(kw["vorota"])) == 1
    return row


def test_gate_requires_pass_once_per_pair_and_mutations(tmp_path, monkeypatch):
    row = check_gate(tmp_path)
    assert pd.read_parquet(tmp_path / "vorota" / "1" / f"{P3}.parquet")["date"].min() >= pd.Timestamp("2022-01-03")
    assert float(row["mera_pair"]) == max(float(row["S3_mera"]), float(row["S4_mera"])) and int(row["planka"]) in range(-1, 6)
    with pytest.raises(SystemExit):
        V.open_pair(P4, P3, **paths(tmp_path))                                                      # S3 и S4 перепутаны местами
    monkeypatch.setattr(V, "check_pass", lambda *a, **k: None)                                      # мутация: открытие без пропуска проходит
    t2 = tmp_path / "m1"
    t2.mkdir()
    assert caught_any(check_gate, t2)
    monkeypatch.undo()
    monkeypatch.setattr(V, "check_not_opened", lambda *a, **k: None)                                # мутация: повторное открытие той же пары проходит
    t3 = tmp_path / "m2"
    t3.mkdir()
    assert caught_any(check_gate, t3)


# ───────────── реестр, якорь ─────────────
def test_reestr_is_append_only(tmp_path):
    df = pd.DataFrame([{c: 0 for c in R.COLS}]).assign(name="x")
    R.append_reestr(df, tmp_path / "r.csv")
    with pytest.raises(SystemExit):
        R.append_reestr(df, tmp_path / "r.csv")
    R.append_reestr(df.assign(name="y"), tmp_path / "r.csv")
    assert list(pd.read_csv(tmp_path / "r.csv")["name"]) == ["x", "y"]


def test_series_roundtrip(tmp_path):
    w = one_ticker_wide()
    R.save_series(tmp_path / "s.parquet", w, w, win=(pd.Timestamp("2020-01-01"), pd.Timestamp("2030-01-01")))
    a, b = R.load_series(tmp_path / "s.parquet")
    assert np.allclose(a.P, w.P) and np.allclose(a.G, w.G) and np.allclose(b.C, w.C) and (a.M == w.M).all()


def test_anchor_dissertation_positions_equal_chest_lib():
    import chest_lib as C
    pos = C.read_pos(str(ROOT / "docs/plany/trend/a_sprav/baza/daily_positions.parquet"))
    ref, _ = C.indicators(pos)
    kr = C.kr_diss()
    for s in ("S3", "S4"):
        w = M.wide_from_positions(pos[pos["strategy"] == s], D.TICKERS)
        got = M.indicators(w, M.rows_of(w, "2022-01-01", "2025-12-31"), kr, D.TICKERS)
        for k in M.IND:
            assert got[k] == pytest.approx(ref[(s, k)], abs=1e-9), (s, k)
    assert round(ref[("S3", "sharpe")], 3) == 0.593 and round(ref[("S4", "sharpe")], 3) == 0.881
    assert round(ref[("S3", "ret")], 2) == 16.42 and round(ref[("S4", "ret")], 2) == 14.80
