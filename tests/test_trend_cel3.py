"""Т-004, Л21: круг 3 — известные ответы на синтетике для Ib, Ibb, J, J+I, дневных баров из часовых, просадки при весах 1/N; сетка (107), реестр, ворота для точек круга 3;
мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): короткая при индексе выше средней; флаг индекса берёт текущий день; моментум включает
текущую сессию; ставка из будущего; дневной бар из часовых включает бар следующего дня; просадка при весах 1/N без масштаба. Тест в сеть и к данным ≥ 2022 не ходит."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run3 as R3  # noqa: E402
import cel_strat3 as S3m  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, rw_market, synth_frames  # noqa: E402


def mk3_from(closes, idx, rate_value=0.0, rate=None, start="2020-01-06"):
    """Рынок круга 3 из дневных закрытий (внутри дня все девять часовых баров равны закрытию; high = ×1,001, low = ×0,999); ставка — постоянная либо ряд `rate`."""
    days = pd.bdate_range(start, periods=len(idx))
    h = [pd.DataFrame({"ticker": t, "datetime": days + pd.Timedelta(hours=10 + hr), "open": np.asarray(c, float), "high": np.asarray(c, float) * 1.001,
                       "low": np.asarray(c, float) * 0.999, "close": np.asarray(c, float), "volume": 1.0}) for t, c in closes.items() for hr in range(9)]
    if rate is None:
        cal = pd.date_range(days[0] - pd.Timedelta(days=400), days[-1], freq="D")
        rate = pd.Series(rate_value, index=cal)
    return D3.build_market3(pd.concat(h, ignore_index=True), pd.Series(np.asarray(idx, float), index=days), "razrabotka", days[-1], rate), days


def p3(strat="S3", rule="I", a=3, b=1, ib="b", lb=0, sma=3, tf="D", shorts=None):
    return G3.P3(name="x", strat=strat, fam="I", base="", tf=tf, a=a, b=b, rule=rule, ib=ib, lb=lb, sma=sma, dh=tf == "D", shorts=rule in ("I", "JI") if shorts is None else shorts)


# ───────────── дневные бары из часовых ─────────────
def hourly_two_days():
    t0, t1 = pd.Timestamp("2020-03-02"), pd.Timestamp("2020-03-03")
    rows = [("A", t0 + pd.Timedelta(hours=9), 99, 99, 99, 99, 5), ("A", t0 + pd.Timedelta(hours=10), 10, 12, 9, 11, 1), ("A", t0 + pd.Timedelta(hours=11), 11, 13, 10, 12, 2),
            ("A", t0 + pd.Timedelta(hours=18), 12, 12.5, 8, 9, 3), ("A", t0 + pd.Timedelta(hours=19), 77, 77, 77, 77, 5),
            ("A", t1 + pd.Timedelta(hours=10), 20, 21, 19, 20.5, 4), ("A", t1 + pd.Timedelta(hours=18), 20.5, 25, 20, 24, 6)]
    return pd.DataFrame(rows, columns=["ticker", "datetime", "open", "high", "low", "close", "volume"])


def check_daily_from_hourly():
    d = D3.daily_from_hourly(hourly_two_days()).set_index("date")
    a, b = d.loc["2020-03-02"], d.loc["2020-03-03"]
    assert (a["open"], a["high"], a["low"], a["close"], a["volume"]) == (10, 13, 8, 9, 6)           # часы 9 и 19 не входят; open первого, close последнего бара дня
    assert (b["open"], b["high"], b["low"], b["close"], b["volume"]) == (20, 25, 19, 24, 10)
    assert len(d) == 2


def test_daily_from_hourly_known_answer_and_next_day_mutation(monkeypatch):
    check_daily_from_hourly()
    monkeypatch.setattr(D3, "session_day", lambda dt: (dt + pd.Timedelta(hours=10)).dt.normalize())     # мутация: поздние часы дня уходят в следующий день
    assert caught(check_daily_from_hourly)


def test_market3_daily_bars_are_hourly_built_and_cut_guard():
    d, h, idx = synth_frames(n_days=40, tickers=("AFLT",), ends_flat=40)
    mk = D3.build_market3(h, idx, "razrabotka", pd.Timestamp("2021-12-30"))
    bd = mk.bars["D"]["AFLT"]
    assert len(bd.c) == 40 and np.allclose(bd.c, h[h["datetime"].dt.hour == 18]["close"].values) and np.allclose(bd.o, h[h["datetime"].dt.hour == 10]["open"].values)
    with pytest.raises(PermissionError):
        D3.read_hourly("vorota")                                                                         # ворота только внутри gate()


# ───────────── Ib / Ibb ─────────────
AFLT = [10, 10, 10, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1.5, 1.2]                                                # пробой вниз на t = 4, дальше падает
ALRS = [10 + k for k in range(14)]                                                                       # растёт: длинная с t = 3
SBER = [10, 10, 10, 10, 9, 8] + [8 * 1.0005 ** k for k in range(1, 9)]                                  # шорт с t = 4; медленный рост (< 0,1 % — выхода нет), выше своей SMA 3 с дня 7
IDX = [10, 11, 12, 13, 14, 15, 14, 13, 12, 11, 10, 9, 8, 7]                                              # ниже SMA 3 со дня 6 (флаг прошлого дня — со дня 7)


def market_ib():
    return mk3_from({"AFLT": AFLT, "ALRS": ALRS, "SBER": SBER}, IDX)[0]


def check_ib():
    mk = market_ib()
    pos = lambda pt, t: list(S3m.state_rule(mk, pt, t))  # noqa: E731
    pb, pbb = p3(ib="b"), p3(ib="bb")
    assert pos(pb, "AFLT") == [0] * 7 + [-1] * 7                      # короткая только со дня 7: индекс ниже SMA 3 по закрытию дня 6 (прошлый день), а не дня 5 и не дня 6
    assert pos(pb, "ALRS") == [0] * 3 + [1] * 11                      # длинные — без фильтра, индекс ниже средней их не гасит
    assert pos(pb, "SBER") == [0] * 7 + [-1] * 7                      # Ib: индекс, бумага не нужна
    assert pos(pbb, "SBER") == [0] * 7 + [-1] + [0] * 6               # Ibb: бумага ниже своей SMA 3 по закрытию дня 6, с дня 7 выше — короткая есть только в день 7
    assert pos(pbb, "AFLT") == [0] * 7 + [-1] * 7                     # индекс и бумага ниже — короткая есть


def test_ib_ibb_known_answer():
    check_ib()


def test_short_blocked_when_index_above_average_mutation(monkeypatch):
    monkeypatch.setattr(S3m, "bear_ok", lambda fm, fo=None: (fm > 0) if fo is None else (fm > 0) & (fo > 0))       # мутация: короткая при индексе выше средней
    assert caught(check_ib)


def test_index_flag_must_be_previous_day_mutation(monkeypatch):
    def today(mk, b, sma=S3m.SMA):
        dates, close = mk.ref["idx"]
        return D.asof_flag(dates, D.day_flags(dates, close, sma), b.day, False)
    monkeypatch.setattr(S3m, "prev_flag_idx", today)                                                    # мутация: флаг индекса берёт текущий день
    assert caught(check_ib)


def test_intraday_bars_use_previous_completed_day_flag():
    mk = market_ib()
    pt = p3(tf="H1", ib="b")
    s = S3m.state_rule(mk, pt, "AFLT")
    b = mk.bars["H1"]["AFLT"]
    assert set(s[b.didx <= 6]) == {0.0} and set(s[b.didx >= 7]) == {-1.0}


# ───────────── J и J+I ─────────────
def rising(n, g):
    return [100.0 * (1 + g) ** k for k in range(n)]


def check_j_const_rate():
    c = rising(10, 0.02) + [rising(10, 0.02)[-1]] * 10                                                   # 2 % в день 10 сессий, затем плоско
    mk, _ = mk3_from({"AFLT": c}, [100.0] * 20, rate_value=0.365)                                       # ставка 36,5 % годовых — 0,1 % в день
    s = list(S3m.state_rule(mk, p3(rule="J", lb=3, shorts=False), "AFLT"))
    assert s == [0] * 4 + [1] * 9 + [0] * 7          # t = 4…12: сессия t−1 (3…11) выше ставки: C[i]/C[i−3] − 1 = 6,1 % … 2,0 % > ~0,4 %; с i = 12 доходность окна 0


def test_j_known_answer_and_current_session_mutation(monkeypatch):
    check_j_const_rate()
    monkeypatch.setattr(S3m, "last_done", lambda days, bar_day: np.searchsorted(days, bar_day, side="right") - 1)       # мутация: окно включает текущую сессию
    assert caught(check_j_const_rate)


def naive_up(c, days, rate, L):
    out = []
    for i in range(len(c)):
        if i < L:
            out.append(False)
            continue
        acc = 1.0
        for d in pd.date_range(days[i - L] + pd.Timedelta(days=1), days[i], freq="D"):
            acc *= 1 + rate.loc[d] / 365.0
        out.append(bool(c[i] / c[i - L] - 1 > acc - 1))
    return np.array(out)


def check_j_rate_step():
    c = rising(10, 0.02) + [rising(10, 0.02)[-1] * 1.02 ** k for k in range(1, 11)]
    days = pd.bdate_range("2020-01-06", periods=20)
    cal = pd.date_range(days[0] - pd.Timedelta(days=400), days[-1], freq="D")
    rate = pd.Series(np.where(cal < days[8], 0.0, 20.0), index=cal)                                    # ставка 0, с дня 8 — 2000 % годовых (5,5 % в день)
    mk, _ = mk3_from({"AFLT": c}, [100.0] * 20, rate=rate)
    up, _ = S3m.momentum_flags(mk, "AFLT", 3)
    want = naive_up(c, days, rate, 3)
    assert list(up) == list(want)
    assert up[3:8].all() and not up[10:].any()                          # до скачка ставки моментум выше ставки, после — ниже даже при росте 2 % в день


def test_j_uses_rate_in_force_not_future_mutation(monkeypatch):
    check_j_rate_step()
    real = S3m._cum_log_rate
    monkeypatch.setattr(S3m, "_cum_log_rate", lambda rate: real(rate.shift(-5).ffill()))               # мутация: ставка берётся на 5 дней вперёд
    assert caught(check_j_rate_step)


def check_ji():
    mk = mk3_from({"AFLT": AFLT, "ALRS": ALRS, "SBER": SBER}, IDX, rate_value=0.0)[0]
    pj, pji = p3(rule="J", lb=3, shorts=False), p3(rule="JI", lb=3)
    pos = lambda pt, t: list(S3m.state_rule(mk, pt, t))  # noqa: E731
    assert pos(pj, "ALRS") == [0] * 4 + [1] * 10                         # J: сессия t−1 даёт доходность окна > 0 (ставка 0)
    assert pos(pj, "AFLT") == [0] * 14 and pos(pj, "SBER") == [0] * 14   # J: коротких нет
    assert pos(pji, "ALRS") == [0] * 4 + [1] * 10
    assert pos(pji, "AFLT") == [0] * 7 + [-1] * 7                        # короткая: индекс ниже (с дня 7) и доходность окна < 0
    assert pos(pji, "SBER") == [0] * 7 + [-1, -1] + [0] * 5              # доходность окна SBER выше нуля с сессии 8 → короткая гаснет, хотя индекс по-прежнему ниже


def test_j_plus_i_known_answer_and_mutation(monkeypatch):
    check_ji()
    monkeypatch.setattr(S3m, "bear_ok", lambda fm, fo=None: fm > 0)
    assert caught(check_ji)


def test_j_s4_uses_supertrend_direction():
    mk, _ = mk3_from({"AFLT": rising(60, 0.01), "ALRS": [100.0] * 60}, [100.0] * 60, rate_value=0.0)
    pt = p3(strat="S4", rule="J", a=5, b=2, lb=10, shorts=False)
    s = S3m.state_rule(mk, pt, "AFLT")
    assert s.max() == 1.0 and s[-1] == 1.0 and set(S3m.state_rule(mk, pt, "ALRS")) <= {0.0}


# ───────────── веса 1/N: просадка единичной позиции ─────────────
def wide_one_ticker(k, g, n=40):
    P = np.zeros((n, M.NT)); Gm = np.zeros((n, M.NT)); Mk = np.zeros((n, M.NT), bool)
    P[:, 0], Gm[:, 0], Mk[:, 0] = k, k * g, True
    z = np.zeros((n, M.NT))
    return M.Wide(dates=np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + n), P=P, G=Gm, C=z, Ct=z, E=z, M=Mk, scale=k)


G_DD = np.r_[np.full(30, 0.01), np.full(5, -0.02), np.zeros(5)]                                         # пик 30 %, затем −10 % → просадка единичной позиции 10 %


def check_unit_dd():
    k = 17 / 4
    w = wide_one_ticker(k, G_DD)
    t = M.ticker_rows(w, np.ones(40, bool), ["AFLT"]).iloc[0]
    u = M.ticker_rows(wide_one_ticker(1.0, G_DD), np.ones(40, bool), ["AFLT"]).iloc[0]
    assert t["max_dd_pct"] == u["max_dd_pct"] == 10.0                    # просадка — единичной позиции
    assert abs(t["ann_ret_pct"] - k * u["ann_ret_pct"]) < 0.05 and abs(t["exposure"] - k * u["exposure"]) < 0.1     # доходность и экспозиция — с весами


def test_weighted_drawdown_is_unit_position_and_mutation(monkeypatch):
    check_unit_dd()
    real = M.ticker_rows
    def no_scale(w, rows, tickers):
        w.scale = 1.0
        return real(w, rows, tickers)
    monkeypatch.setattr(M, "ticker_rows", no_scale)                      # мутация: масштаб позиции не учитывается — просадка вклада (k × единичная, 42,5 %)
    assert caught(check_unit_dd)


def test_top_wnu_point_scale_roundtrip_and_unit_dd(tmp_path):
    mk, _ = rw_market()
    pt = G3.P3(name="x", strat="S3", fam="L", base="", tf="H1", a=20, b=1, opts=G2.opts(top=2, wts="N"))
    wc, wn = R3.wides3(mk, pt)
    assert wc.scale == wn.scale == 8.5 and np.abs(wc.P).max() <= 8.5 + 1e-9
    kr = pd.Series(0.07, index=pd.date_range("2014-01-01", "2022-01-01"))
    r = R.eval_wides(wc, wn, kr, "S3")
    unit = M.Wide(dates=wc.dates, P=wc.P / 8.5, G=wc.G / 8.5, C=wc.C / 8.5, Ct=wc.Ct / 8.5, E=wc.E / 8.5, M=wc.M)
    old = M.indicators(M.Wide(**{**wc.__dict__, "scale": 1.0}), M.rows_of(wc, *R.WIN["full"]), kr, D.TICKERS)
    ru = M.indicators(unit, M.rows_of(unit, *R.WIN["full"]), kr, D.TICKERS)
    assert r["dd"] == ru["dd"] and abs(old["dd"]) > abs(ru["dd"]) * 1.5                                  # новая просадка = единичной позиции; прежняя (вклад) глубже
    R.save_series(tmp_path / "s" / "daily.parquet", wc, wn)
    lc, ln = R.load_series(tmp_path / "s" / "daily.parquet")
    assert lc.scale == ln.scale == 8.5 and R.eval_wides(lc, ln, kr, "S3")["dd"] == r["dd"]
    R.save_series(tmp_path / "u" / "daily.parquet", unit, unit)
    assert R.load_series(tmp_path / "u" / "daily.parquet")[0].scale == 1.0                              # ряды без масштаба читаются как раньше


# ───────────── сетка, реестр ─────────────
def test_grid3_counts_names_neighbours_bases():
    g = G3.krug3()
    fam = {f: sum(p.fam == f for p in g) for f in "IJKL"}
    assert len(g) == 107 and fam == {"I": 24, "J": 40, "K": 21, "L": 22} and len({p.name for p in g}) == 107
    assert not ({p.name for p in g} & set(G2.all_by_name()))                                             # имён кругов 1–2 нет
    assert sum(p.rule == "JI" for p in g) == 16 and sum(p.fam == "I" and p.strat == "S3" for p in g) == 16 and sum(p.fam == "K" and p.strat == "S4" for p in g) == 8
    assert sorted(G3.neighbours_names("S3-H1-N50-MN-Ib")) == ["S3-H1-N100-MN-Ib", "S3-H1-N25-MN-Ib"] and G3.neighbours_names("S3-H1-N200-MN2-Ibb") == ["S3-H1-N100-MN2-Ibb"]
    assert G3.neighbours_names("S4-H4-p40-m3-Ib") == [] and sorted(G3.neighbours_names("S4-Dh-p10-m3-J126")) == ["S4-Dh-p10-m3-J252", "S4-Dh-p10-m4-J126"]
    assert sorted(G3.neighbours_names("S3-H1-N50-MN-J126")) == ["S3-H1-N100-MN-J126", "S3-H1-N25-MN-J126", "S3-H1-N50-MN-J252"]
    assert sorted(G3.neighbours_names("S3-H1-N50-MN-JI126")) == ["S3-H1-N100-MN-JI126", "S3-H1-N50-MN-JI252"]
    assert "S4-H4-p40-m3-L-f0+prof252" in G3.neighbours_names("S4-H4-p20-m3-L-f0+prof252") and G3.neighbours_names("S3-F-N20-MN-L-f0+prof252") == []
    pts = {p.name: p for p in g}
    assert pts["S3-Dh-N20-MN-L-f0"].dh and pts["S3-Dh-N20-MN-L-f0"].tf == "D" and pts["S3-Dh-N20-MN-L-f0"].tf_label == "Dh"
    assert pts["S3-H1-N50-MN-L-f0+top4wNu"].base == "S3-H1-N50-MN-L-f0" and pts["S3-H1-N100-MN2-L-f0+top9wNu"].base == "S3-H1-N100-MN2-L-f0+top9wN"
    assert pts["S4-Dh-p10-m4-L-own+top6wNu"].wts == "1/N" and all(p.shorts for p in g if p.rule in ("I", "JI")) and not any(p.shorts for p in g if p.rule == "J")
    assert {p.name for p in g if p.fam == "K"} >= {"S3-H1-N100-MN-L-f0+prof252h", "S4-H4-p20-m4-L-f0+prof252", "S4-H4-p40-m4-L-f0+prof252"}


def test_add_k3_and_append_reestr3_only_appends(tmp_path):
    old = pd.DataFrame([{c: 1.5 for c in R.COLS} | {"name": f"o{i}", "num": i, "tf": "H1", "sides": "L", "filt": "f0", "krug": 2, "fam": "A", "base": "", "wts": "1/17"} for i in (1, 2)])
    path = tmp_path / "r.csv"
    old[R3.R2.COLS2].to_csv(path, index=False, float_format="%.10g")
    before = path.read_bytes()
    new = pd.DataFrame([{c: 2.5 for c in R.COLS} | {"name": "n3", "num": 3, "tf": "H1", "sides": "L", "filt": "f0", "krug": 3, "fam": "K", "base": "o1", "wts": "1/17"}])
    R3.append_reestr3(new, path)
    assert path.read_bytes().startswith(before) and len(pd.read_csv(path)) == 3
    with pytest.raises(SystemExit):
        R3.append_reestr3(new, path)                                                                     # повтор имени — отказ
    with pytest.raises(SystemExit):
        R3.append_reestr3(new.assign(name="n4", num=9), path)                                            # номера не подряд — отказ
    df3 = pd.DataFrame([{"name": "S3-H1-N25-MN-Ib", "mera": 0.5, "sharpe": 1.0, "sharpe_h1": 0.2, "sharpe_h2": 0.3, "sharpe_next": 0.9},
                        {"name": "S3-H1-N50-MN-Ib", "mera": 0.3, "sharpe": 1.0, "sharpe_h1": 0.2, "sharpe_h2": -0.3, "sharpe_next": 0.9}])
    k = R3.add_k3(df3, pd.DataFrame({"name": ["S3-H1-N100-MN-Ib"], "mera": [0.1]}))                      # мера соседа вне таблицы — из реестра
    assert abs(k.loc[0, "K"] - 0.4) < 1e-12 and abs(k.loc[1, "K"] - 0.3) < 1e-12 and list(k["admitted"]) == [True, False]    # K — среднее по точке и соседям; допуск — обе половины > 0


# ───────────── ворота: точки круга 3 ─────────────
def gate_market3(mode):
    assert D.last_day(mode) == pd.Timestamp("2026-02-03")                                                # внутри gate режим открыт
    d, h, idx = synth_frames(n_days=1400, tickers=("AFLT", "ALRS", "SBER"), start="2020-06-01", ends_flat=100)
    return D3.build_market3(h, idx, mode, pd.Timestamp("2026-02-03"), pd.Series(0.08, index=pd.date_range("2019-01-01", "2026-03-01")))


def no_old_loader(*a, **k):
    raise AssertionError("рынок кругов 1–2 не нужен: обе точки — круга 3")


def gate_kw(tmp, loader=no_old_loader):
    return {"propusk": tmp / "propuska.csv", "vorota": tmp / "vorota.csv", "outroot": tmp / "vorota", "loader": loader, "loader3": gate_market3,
            "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))}


def test_gate_opens_circle3_pair_with_rate_rule_and_refuses_unknown(tmp_path):
    p3_, p4_ = "S3-H1-N50-MN-J126", "S4-Dh-p10-m3-JI126"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p4_}.parquet")
    assert row["num"] == 1 and q["date"].min() >= pd.Timestamp("2022-01-03") and q["pos"].abs().max() <= 1.0
    assert float(row["mera_pair"]) == max(float(row["S3_mera"]), float(row["S4_mera"]))
    with pytest.raises(SystemExit):
        V.open_pair(p3_, p4_, **gate_kw(tmp_path))                                                       # повторное открытие — отказ
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-J999", p4_, **gate_kw(tmp_path))                                       # нет такой точки


def test_gate_mixed_pair_uses_old_market_for_circle12_point(tmp_path):
    old_calls = []

    def old_loader(mode, m10=False):
        old_calls.append(mode)
        d, h, idx = synth_frames(n_days=1400, tickers=("AFLT", "ALRS", "SBER"), start="2020-06-01", ends_flat=100)
        return D.build_market(d, h, idx, mode, pd.Timestamp("2026-02-03"))

    p3_, p4_ = "S3-D-N20-MN-L-f0", "S4-Dh-p10-m3-J126"                                                   # S3 — круг 1 (дневной файл), S4 — круг 3
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    V.open_pair(p3_, p4_, **gate_kw(tmp_path, old_loader))
    assert old_calls == ["vorota"] and (tmp_path / "vorota" / "1" / f"{p3_}.parquet").exists()
