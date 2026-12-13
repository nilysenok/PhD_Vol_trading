"""Л8: подход A, итоговые таблицы — известный ответ на синтетике, мутации (копии кода с подложенной ошибкой) и сверка с сохранённым."""
import inspect
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "trend"))
import a_itog as I  # noqa: E402
import a_itog_dop as D  # noqa: E402
import a_itog_lib as A  # noqa: E402
import a_itog_tab as T  # noqa: E402
import sharpe_pech_lib as L  # noqa: E402

POS = np.array([0, 1, 1, 0, 0, -1, -1, -1, 0, 0], float)
GROSS = np.array([0, 0.01, -0.005, 0, 0, 0.02, -0.03, 0.005, 0, 0])


def mutant(fn, old, new, ns=None):
    """Копия функции с одной подложенной правкой текста."""
    src = inspect.getsource(fn)
    assert old in src, f"в {fn.__name__} нет фрагмента {old!r}"
    g = dict(vars(inspect.getmodule(fn)) if ns is None else ns)
    exec(src.replace(old, new), g)
    return g[fn.__name__]


# ---------- известный ответ: определения compute_per_ticker_stats
def test_ticker_stats_known_answer():
    """net = [0, .009, −.005, −.001, 0, .019, −.03, .005, −.001, 0]; 2 входа, 5 дней в позиции, 3 прибыльных; сделки: +0,003 и −0,007."""
    s = A.ticker_stats(POS, GROSS, comm=0.001)
    assert s["trades_yr"] == 50.4 and s["n_trades"] == 2          # 2/(10/252)
    assert s["win_rate"] == 60.0                                    # дни: 3 из 5
    assert s["win_rate_trades"] == 50.0 and s["n_win_trades"] == 1  # сделки: 1 из 2
    assert s["exposure"] == 50.0
    assert s["ann_ret_pct"] == pytest.approx(-10.08)
    assert s["max_dd_pct"] == pytest.approx(3.0)


def test_win_rate_counts_days_not_trades_mutation_caught():
    m = mutant(A.ticker_stats, '"win_rate": round(win, 1)', '"win_rate": round(nw / max(nt, 1) * 100, 1)')
    assert m(POS, GROSS, comm=0.001)["win_rate"] == 50.0
    assert A.ticker_stats(POS, GROSS, comm=0.001)["win_rate"] != m(POS, GROSS, comm=0.001)["win_rate"]


def test_trades_per_year_denominator_and_rounding_mutations_caught():
    pos, gross = np.append(POS, [0, 0, 0]), np.append(GROSS, [0, 0, 0])      # n = 13: 2/(13/252) = 38.769…
    assert A.ticker_stats(pos, gross, 0.001)["trades_yr"] == 38.8
    m1 = mutant(A.ticker_stats, "round(entries / n_years, 1)", "entries / n_years")
    m2 = mutant(A.ticker_stats, "n_years = max(n / BPY, 0.01)", "n_years = max(n / 365, 0.01)")
    assert m1(pos, gross, 0.001)["trades_yr"] != 38.8
    assert m2(pos, gross, 0.001)["trades_yr"] != 38.8


def test_trade_count_equals_code_entries_and_open_trade_at_end():
    rng = np.random.default_rng(1)
    for _ in range(50):
        p = rng.choice([0.0, 1.0, -1.0], size=60, p=[0.5, 0.25, 0.25])
        net = rng.normal(0, 0.01, 60)
        nt, nw = A.trade_wins(p, net)
        assert nt == int(np.sum((np.abs(p[1:]) > 0) & (np.abs(p[:-1]) == 0))) and 0 <= nw <= nt
    nt, nw = A.trade_wins(np.array([0, 1, 1.0]), np.array([0, 0.01, 0.02]))     # сделка не закрыта до конца окна
    assert (nt, nw) == (1, 1)
    assert A.trade_wins(np.array([1, 1, 0, 1.0]), np.array([0.5, 0.5, 0, 0.1])) == (1, 1)  # вход в первый день — не сделка


# ---------- ±5 %
def test_within5_is_relative_to_printed_and_mutation_caught():
    assert A.within5(1.0, 1.0526) is False and A.within5(4.0, 3.85) is True and A.within5(4.0, 3.7) is False and A.within5(-34.9, -34.865) is True
    m = mutant(A.within5, "abs(printed)", "abs(repro)")
    assert m(1.0, 1.0526) is True            # от воспроизведённого получилось бы «в пределах» — мутация видна
    assert A.dev_pct(-34.9, -34.865) == pytest.approx(0.100, abs=1e-3)


# ---------- период и обрезка
def _fake_2026(tmp_path, dates):
    rows = [{"date": pd.Timestamp(d), "strategy": "S3_Donchian", "tf": "daily", "ticker": "SBER", "approach": "A",
             "test_year": 2026, "position": 1.0, "daily_gross_return": 0.001} for d in dates]
    p = tmp_path / "daily_positions_2026.parquet"
    pd.DataFrame(rows).to_parquet(p)
    return p


def test_rows_after_end_of_period_do_not_reach_the_count(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "P2026", _fake_2026(tmp_path, ["2026-02-03", "2026-02-10", "2026-03-05"]))
    d = A.load_a_positions(A.END2)
    assert d["date"].max() == pd.Timestamp("2026-02-03")
    assert not ((d["date"] > A.END2).any())
    d_all = A.load_a_positions(pd.Timestamp("2026-12-31"))                    # даже при «конце» позже: март не читается
    assert d_all["date"].max() == pd.Timestamp("2026-02-10")
    orig = A.read_v4_positions
    m = mutant(orig, "min(pd.Timestamp(end), L.CUTOFF)", "L.CUTOFF")
    monkeypatch.setattr(A, "read_v4_positions", m)
    assert A.load_a_positions(A.END2)["date"].max() == pd.Timestamp("2026-02-10")   # мутация: строка после 03.02 дошла до счёта
    m2 = mutant(orig, "min(pd.Timestamp(end), L.CUTOFF)", "pd.Timestamp(end)")
    monkeypatch.setattr(A, "read_v4_positions", m2)
    assert A.load_a_positions(pd.Timestamp("2026-12-31"))["date"].max() == pd.Timestamp("2026-02-10")   # второй слой защиты держит
    m3 = mutant(A.load_a_positions, "end = min(pd.Timestamp(end), L.CUTOFF)", "end = pd.Timestamp(end)")
    monkeypatch.setattr(A, "load_a_positions", m3)
    assert A.load_a_positions(pd.Timestamp("2026-12-31"))["date"].max() == pd.Timestamp("2026-03-05")  # оба слоя сняты: март дошёл


# ---------- ставка
def test_implied_rate_known_answer_and_files_disagree(tmp_path):
    idx = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-07"])             # cal_days 1, 1, 3
    ann = np.array([0.085, 0.085, 0.20])
    cd = np.array([1.0, 1.0, 3.0])
    d = pd.DataFrame({"total_ret": 0.001, "excess_ret": 0.001 - ann / 365 * cd}, index=idx)
    d.to_csv(tmp_path / "a.csv"), d.to_csv(tmp_path / "b.csv")
    imp, n, spread = A.implied_rate(tmp_path, ["*.csv"])
    assert n == 2 and spread < 1e-12 and list(imp["stavka_annual"]) == [0.085, 0.085, 0.2]
    d2 = d.assign(excess_ret=d["excess_ret"] + 1e-6)
    d2.to_csv(tmp_path / "b.csv")
    assert A.implied_rate(tmp_path, ["*.csv"])[2] > 1e-4


def test_rate_diff_periods_known_answer():
    idx = pd.date_range("2025-01-06", periods=4, freq="B")
    imp = pd.Series([0.21, 0.21, 0.21, 0.21], index=idx)
    repo = pd.Series([0.21, 0.20, 0.20, 0.18], index=idx)
    r = A.rate_diff_periods(imp, repo)
    assert list(r["n_days"]) == [2, 1] and list(r["repo"]) == [0.20, 0.18]


def test_series_parts_equals_pech_excess_sharpe():
    rng = np.random.default_rng(3)
    g, p = rng.normal(0, 0.01, 80), rng.choice([0.0, 1.0, -1.0], 80)
    rf, cd = np.full(80, 0.16), np.ones(80)
    _, tot, ex = A.series_parts(g, p, rf, cd)
    assert I.np.mean(ex) * np.sqrt(252) / np.std(tot, ddof=1) == pytest.approx(
        L.pech_excess_sharpe(g[:, None], p[:, None], np.array([1.0]), rf, cd, A.COMM), rel=1e-12)


def test_owner_rate_format_refused_when_wrong(tmp_path):
    pd.DataFrame({"date": ["2022-01-03"], "key_rate": [8.5]}).to_parquet(tmp_path / "k.parquet")
    with pytest.raises(ValueError):
        A.read_owner_rate(tmp_path / "k.parquet")
    pd.DataFrame({"date": ["2022-01-03", "2026-03-05"], "key_rate": [0.085, 0.2]}).to_parquet(tmp_path / "k2.parquet")
    assert len(A.read_owner_rate(tmp_path / "k2.parquet")) == 1        # данные с 02.03.2026 не читаются


def test_params_rank1_and_strategy_name(tmp_path):
    pd.DataFrame({"strategy": ["S3_Donchian"] * 2, "ticker": ["SBER"] * 2, "test_year": [2022] * 2, "rank": [2, 1],
                  "x": [5.0, 7.0]}).to_csv(tmp_path / "p.csv", index=False)
    assert A.read_params(tmp_path / "p.csv") == {("S3", "SBER", 2022): "x=7"}


def test_reference_rows_wait_for_l9_when_dir_missing(tmp_path):
    ag = {s: {"ret": 1.0, "expo": 2.0, "tpy": 3.0, "dd": -4.0, "wr": 50.0} for s in L.STRATS}
    res = pd.DataFrame([{"strategy": s, "approach": "A", "selection": sel, "weight_scheme": w, "comm_label": "inst", "sharpe_excess": 0.5}
                        for s in L.STRATS for sel, w in [("POSITIVE", "EW"), ("ALL", "IV"), ("ALL", "EW")]])
    r = T.reference_rows(tmp_path, None, ag, res)
    assert set(r.loc[r["status"] == "ждёт Л9", "name"]) == set(A.SPRAV_DIRS.values())
    assert set(r.loc[r["ref"] == "а", "status"]) == {"посчитано"}


# ---------- реальные данные
@pytest.fixture(scope="module")
def real():
    return I.compute(None)


def test_per_ticker_equals_saved_csv(real):
    pt = A.per_ticker_table(A.load_a_positions(A.END1))
    old = pd.read_csv(A.PTS_CSV)
    old = old[(old["approach"] == "A") & (old["comm_label"] == "inst") & old["strategy"].isin(L.STRATS)]
    j = pt.merge(old, on=["strategy", "ticker"], suffixes=("", "_o"))
    assert len(j) == 34
    for c in ["sharpe_trading", "ann_ret_pct", "exposure", "trades_yr", "max_dd_pct", "win_rate", "n_days"]:
        assert (j[c] - j[c + "_o"]).abs().max() < 1e-9, c


def test_main_table_values_and_flags(real):
    csv, ctx = real
    m = csv["main_table"].set_index(["strategy", "indicator"])
    assert round(m.loc[("S3", "sharpe"), "repro"], 3) == 0.622 and round(m.loc[("S4", "sharpe"), "repro"], 3) == 0.921
    assert len(m) == 13 and bool(m["within5"].all())
    assert ctx["spread"] <= 1e-12 and ctx["chk"]["max_abs"]["sharpe_excess"] <= 1e-12 and ctx["chk"]["series_max_abs"] <= 1e-12 \
        and ctx["chk"]["series_max_abs_slsqp"] <= 1e-8
    assert list(csv["sharpe_po_godam_portfel"]["year"].unique()) == [2022, 2023, 2024, 2025, 2026]
    assert csv["dva_perioda"]["sessions"].tolist() == [1062, 1062, 1089, 1089]


def test_printed_row_uses_dissertation_rate_not_repo_mutation_caught(real):
    """Подмена ряда диссертации рядом репозитория в строке «напечатанный вариант» даёт 0,632 / 0,926, а не 0,622 / 0,921."""
    kr = A.rate_series(A.implied_rate()[0])
    macro, p1 = L.kr_series("macro"), A.load_a_positions(A.END1)
    ok = I.main_runs(p1, p1, kr, macro)[0]
    assert round(float(A.pick(ok, "S3", "POSITIVE", "EW")["sharpe_excess"]), 3) == 0.622
    assert round(float(A.pick(ok, "S4", "ALL", "IV")["sharpe_excess"]), 3) == 0.921
    m = mutant(I.main_runs, "A.run_cells(p1, kr)", "A.run_cells(p1, macro)", ns=vars(I))
    bad = m(p1, p1, kr, macro)[0]
    assert round(float(A.pick(bad, "S3", "POSITIVE", "EW")["sharpe_excess"]), 3) == 0.632
    assert round(float(A.pick(bad, "S4", "ALL", "IV")["sharpe_excess"]), 3) == 0.926


def test_rate_differences_against_repo(real):
    d = real[0]["stavka_rashozhdenie"]
    d = d[d["repo_series"] == "macro"]
    assert d["date_from"].astype(str).iloc[0] == "2022-02-14" and d["dissertation"].iloc[-1] == 0.21


def test_cli_unknown_flag_refused_and_check_compares_with_doc(real, capsys, monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        I.main(["--bogus"])
    assert e.value.code == 2
    csv, ctx = real
    monkeypatch.setattr(I, "compute", lambda stavka: real)           # пересборка уже посчитана в фикстуре (полный --check — гейт CLI)
    monkeypatch.setattr(I, "DOC", tmp_path / "A_ITOG.md")
    monkeypatch.setattr(A, "OUT", tmp_path / "csv")
    I.write_csv(csv)
    I.DOC.write_text(I.render(csv, ctx, "2026-12-04 00:00:00 MSK"), encoding="utf-8")
    assert I.main(["--check"]) == 0 and capsys.readouterr().out.strip().endswith("OK")
    I.DOC.write_text(I.DOC.read_text(encoding="utf-8").replace("0.622", "0.623", 1), encoding="utf-8")   # подмена числа в документе
    assert I.main(["--check"]) == 1


# ---------- Л10: замечания проверяющего П4
def test_portfolio_dd_known_answer_and_mutations_caught():
    """net = [0.1, −0.2, 0.05, −0.1]: сумма 0.1, −0.1, −0.05, −0.15, пик 0.1 → −25 %; кривая 1, 1.1, 0.88, 0.924, 0.8316 → −24.4 %."""
    s, c = A.portfolio_dd(np.array([0.1, -0.2, 0.05, -0.1]))
    assert s == pytest.approx(-25.0) and c == pytest.approx(-24.4)
    s2, c2 = A.portfolio_dd(np.array([-0.1, 0.05]))                    # пик кривой не ниже 1: просадка с первого дня видна
    assert c2 == pytest.approx(-10.0) and s2 == pytest.approx(0.0)     # накопленная сумма — как код: без нулевой точки
    m = mutant(A.portfolio_dd, "eq = np.r_[1.0, np.cumprod(1.0 + net)]", "eq = np.cumprod(1.0 + net)")
    assert m(np.array([-0.1, 0.05]))[1] == pytest.approx(0.0)           # мутация: первая просадка потеряна
    m2 = mutant(A.portfolio_dd, "np.min(eq / np.maximum.accumulate(eq) - 1.0)", "np.max(eq / np.maximum.accumulate(eq) - 1.0)")
    assert m2(np.array([0.1, -0.2, 0.05, -0.1]))[1] != pytest.approx(-24.4)


def test_net_series_is_total_minus_fdr_plus_margin():
    idx = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-07"])               # cal_days 1, 1, 3
    c = pd.DataFrame({"total_ret": [0.01, 0.02, 0.03], "exposure": [0.5, 1.0, 1.5]}, index=idx)
    kr = pd.Series(0.365, index=idx)                                                 # 36,5 %: rf/365 = 0.001 в день
    net = A.net_series(c, kr)
    assert net == pytest.approx([0.01 - 0.5 * 0.001, 0.02, 0.03 + 0.5 * (0.365 + 0.02) / 365])


def test_oos_period_known_answer_boundary_delta_and_mutation():
    d = list(pd.bdate_range("2025-11-03", periods=35))
    d = [x for x in d if x <= pd.Timestamp("2025-12-31")] + list(pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]))
    n25 = len(d) - 4
    pos = np.array([0.0] * (n25 - 1) + [1.0, 1.0, 1.0, 0.0, 0.0])             # в позиции 30.12.2025 — Δ на стыке лет равна 0
    gross = np.array([0.0] * (n25 - 1) + [0.005, 0.01, 0.02, 0.0, 0.0])
    rows = [{"date": x, "strategy": s, "ticker": "SBER", "position": p, "daily_gross_return": g}
            for s in L.STRATS for x, p, g in zip(d, pos, gross)]
    o = A.oos_period(pd.DataFrame(rows))
    assert o["S3"]["sessions"] == 4 and o["S3"]["n_tickers"] == 1
    assert o["S3"]["ret_period"] == pytest.approx((0.01 + 0.02 - 0.0005) * 100)    # вход 2025 не платится заново, выход 08.01 платится
    assert o["S3"]["expo"] == pytest.approx(50.0)                                   # позиции 2026: 1, 1, 0, 0
    old = 'net = g["daily_gross_return"].values - np.abs(np.diff(g["position"].values, prepend=0.0)) * COMM'
    m = mutant(A.oos_period, old, 'g = g[g["date"].dt.year == year]; ' + old)         # мутация: Δпозиции считается заново на срезе года
    assert m(pd.DataFrame(rows))["S3"]["ret_period"] == pytest.approx((0.01 - 0.0005 + 0.02 - 0.0005) * 100)


def test_top10_info_known_answer_sorted_by_rank_not_row_order():
    d = pd.DataFrame({"strategy": "S3_Donchian", "ticker": "T", "test_year": 2022, "rank": [2, 1, 3, 4],
                      "criterion_train": [0.5, 0.5, 0.3, 0.5], "selection_pass": "reserve"})
    r = A.top10_info(d)[("S3", "T", 2022)]
    assert r == {"n_same": 3, "n_sets": 4, "pass": "reserve"}
    d2 = d.assign(criterion_train=[0.5, 0.4, 0.3, 0.5])                            # у ранга 1 критерий 0.4: совпадает только он сам
    assert A.top10_info(d2)[("S3", "T", 2022)]["n_same"] == 1
    m = mutant(A.top10_info, 'g = g.sort_values("rank")', "pass")
    assert m(d2)[("S3", "T", 2022)]["n_same"] != 1                                # мутация без сортировки по рангу сравнивает с первой строкой


def test_key_param_reads_rank1_signal_parameter():
    assert I._key_param("S3", "sp_dc_window=10; rm_initial_sl_mult=2; ep_min_hold=0") == "DC10"
    assert I._key_param("S4", "sp_atr_period=14; sp_multiplier=3.5; rm_trail_n=15") == "ATR14×3.5"
    assert I._key_param("S3", "") == "—"


def test_matmul_portfolio_equals_fsum_on_real_s3_a():
    """Предупреждения numpy `RuntimeWarning … in matmul` (numpy 2.0.2, Accelerate) — ложные: входы конечны, результат равен счёту циклом math.fsum до 1e-12.
    Предупреждения здесь записываются (record), а не подавляются; проверяется результат."""
    p1 = A.load_a_positions(A.END1)
    s3 = p1[p1["strategy"] == "S3"]
    P = s3.pivot(index="date", columns="ticker", values="position").sort_index().fillna(0.0).to_numpy(float)
    G = s3.pivot(index="date", columns="ticker", values="daily_gross_return").sort_index().fillna(0.0).to_numpy(float)
    assert P.shape == (1062, 17) and np.isfinite(P).all() and np.isfinite(G).all()
    net = G - np.abs(np.diff(P, axis=0, prepend=0.0)) * A.COMM
    rng = np.random.default_rng(5)
    ws = [np.full(17, 1 / 17), rng.dirichlet(np.ones(17))]                          # равные и неравные веса
    for w in ws:
        for X in (np.abs(P), G, net):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                got = X @ w
            ref = np.array([math.fsum(float(a) * float(b) for a, b in zip(row, w)) for row in X])
            assert np.isfinite(got).all() and np.abs(got - ref).max() < 1e-12
    with warnings.catch_warnings(record=True) as rec:                                 # те же предупреждения — и на этих умножениях (запись, не подавление)
        warnings.simplefilter("always")
        bad, ok = np.abs(P)[:, ::-1] @ ws[1], np.abs(P) @ ws[1]                       # перепутанный порядок столбцов — результат другой
    assert np.abs(bad - ok).max() > 1e-6 and all(issubclass(w.category, RuntimeWarning) for w in rec)


def test_document_starts_with_warning_and_has_reference_and_oos_blocks(real):
    csv, ctx = real
    doc = I.render(csv, ctx, "2026-12-04 00:00:00 MSK")
    first = doc.splitlines()[0]
    assert first.startswith("**ВНИМАНИЕ. Отбор параметров подхода A для года Y включает сам год Y**") and "strategies_walkforward_v4.py:494" in first \
        and "c22a4b367" in first and "05.01–03.02.2026" in first and "30.12.2025" in first
    assert "**Справочные строки" in doc and "**Вне выборки: 05.01–03.02.2026**" in doc and "27 сессий — не статистика" in doc
    assert "не просадка портфеля" in doc and "Резерв отбора" in doc and "набор ранга 1 из ансамбля 10 наборов" in doc
    o = csv["vne_vyborki_2026"].set_index("strategy")
    assert o.loc["S3", "sessions"] == o.loc["S4", "sessions"] == 27 and o.loc["S3", "n_tickers"] == 17
    assert o.loc["S3", "sharpe_trading_net_all_ew"] == pytest.approx(0.371, abs=5e-4)


def test_reference_trading_sharpe_is_after_commission_and_portfolio_dd_not_ticker_mean(real):
    csv, ctx = real
    sp = csv["sprav_stroki"].set_index(["ref", "strategy"])
    for s in L.STRATS:
        gross = float(A.pick(ctx["res1"], s, "ALL", "EW")["sharpe_trading"])       # stage5c: Σw·gross
        net = float(sp.loc[("а", s), "sharpe_trading_net"])
        assert 0 < gross - net < 0.05                                                 # комиссия 0,05 % снижает торговый Шарп
        assert abs(sp.loc[("а", s), "dd_portfolio_cumsum"]) < abs(sp.loc[("а", s), "dd"])   # портфель диверсифицирован: просадка меньше средней по бумагам
        assert sp.loc[("а", s), "dd_portfolio_compound"] >= sp.loc[("а", s), "dd_portfolio_cumsum"] - 1e-9
    assert float(sp.loc[("а", "S3"), "sharpe_trading_net"]) == pytest.approx(1.055, abs=5e-4)
    assert float(sp.loc[("а", "S4"), "sharpe_trading_net"]) == pytest.approx(1.267, abs=5e-4)


def test_trade_pools_two_definitions_named_and_differ(real):
    csv, ctx = real
    ag, ts = ctx["agg1"], ctx["ts"].set_index("strategy")
    assert round(ag["S3"]["wr_trades_pool"], 1) == 47.4 and round(ag["S4"]["wr_trades_pool"], 1) == 48.5      # пул по полному периоду
    assert round(ts.loc["S3", "wr_pooled"], 1) == 47.4 and round(ts.loc["S4", "wr_pooled"], 1) == 51.1        # пул по ячейкам бумага×год
    assert ag["S3"]["n_trades_sum"] == 285 and ag["S4"]["n_trades_sum"] == 198 and ts.loc["S3", "n_trades"] == 310
    assert round(ag["S3"]["tpy"], 2) == 3.97 and round(ts.loc["S3", "tpy_mean_cells"], 2) == 4.31             # два определения «сделок в год»


# ---------- Л11: справочные строки б, в, г против независимого пересчёта из своего каталога a_sprav
def _indep_ref(path, comm=0.0005):
    """Независимый пересчёт справочной строки из daily_positions.parquet: чистый Python по каждой бумаге, без a_itog_lib / numpy-кода счёта.
    Шесть показателей — определения compute_per_ticker_stats (округление по бумаге, среднее по бумагам); портфель ALL/EW — как stage5c: равные веса, лента на объединении дат, у бумаги без строки позиция и доход 0 (Δпозиции считается по этой ленте)."""
    q = pd.read_parquet(path)
    q = q[(q["tf"] == "daily") & (q["approach"] == "A") & (q["date"] <= pd.Timestamp("2025-12-31"))]
    out = {}
    for strat, s in (("S3_Donchian", "S3"), ("S4_Supertrend", "S4")):
        per, nets = [], {}
        for t, g in q[q["strategy"] == strat].groupby("ticker"):
            g = g.sort_values("date")
            pos, gr, dts = g["position"].tolist(), g["daily_gross_return"].tolist(), g["date"].tolist()
            net = [gr[i] - abs(pos[i] - (pos[i - 1] if i else 0.0)) * comm for i in range(len(pos))]
            if len(net) < 30:
                continue
            yrs, cum, peak, dd = len(net) / 252, 0.0, None, 0.0
            for x in net:
                cum += x
                peak = cum if peak is None else max(peak, cum)
                dd = max(dd, peak - cum)
            act = [x for x, p in zip(net, pos) if abs(p) > 0]
            ent = sum(1 for i in range(1, len(pos)) if abs(pos[i]) > 0 and abs(pos[i - 1]) == 0)
            per.append({"ret": round(sum(net) / yrs * 100, 2), "expo": round(sum(abs(p) for p in pos) / len(pos) * 100, 1), "tpy": round(ent / yrs, 1),
                        "dd": round(dd * 100, 2), "wr": round(sum(1 for x in act if x > 0) / len(act) * 100, 1)})
            nets[t] = (dict(zip(dts, pos)), dict(zip(dts, gr)))
        days = sorted(set().union(*[set(v[0]) for v in nets.values()]))
        wide = []                                       # stage5c:340-360: ленты на объединении дат, нет строки — позиция и доход 0, Δпозиции с первой даты = 0
        for pw, gw in nets.values():
            p = [pw.get(d, 0.0) for d in days]
            wide.append([gw.get(d, 0.0) - abs(p[i] - (p[i - 1] if i else 0.0)) * comm for i, d in enumerate(days)])
        pnet = [sum(col) / len(wide) for col in zip(*wide)]
        m = sum(pnet) / len(pnet)
        sd = (sum((x - m) ** 2 for x in pnet) / (len(pnet) - 1)) ** 0.5
        cum, peak, pdd = 0.0, None, 0.0
        for x in pnet:
            cum += x
            peak = cum if peak is None else max(peak, cum)
            pdd = max(pdd, peak - cum)
        out[s] = {k: sum(r[k] for r in per) / len(per) for k in ("ret", "expo", "tpy", "wr")}
        out[s].update(dd=-sum(r["dd"] for r in per) / len(per), sharpe_trading_net=m * 252 ** 0.5 / sd, dd_portfolio_cumsum=-pdd * 100)
    return out


REF_DIRS = {"а": "baza", "б": "do_goda_Y", "в": "kom_005", "г": "do_goda_Y_kom_005"}
REF_COLS = ["ret", "expo", "tpy", "dd", "wr", "sharpe_trading_net", "dd_portfolio_cumsum"]


def _ref_mismatch(sp, ref, indep, tol=1e-7):
    """Столбцы (стратегия, столбец) строки ref, где значение таблицы расходится с независимым пересчётом."""
    r = sp[sp["ref"] == ref].set_index("strategy")
    return [(s, c) for s in L.STRATS for c in REF_COLS if not abs(float(r.loc[s, c]) - indep[s][c]) <= tol]


def test_reference_rows_equal_independent_recount_from_own_directory(real):
    """Каждая справочная строка (а, б, в, г) равна пересчёту по daily_positions.parquet СВОЕГО каталога; б ≠ а (иначе ничто не доказывает, что б считана по своему каталогу)."""
    sp = real[0]["sprav_stroki"]
    ind = {k: _indep_ref(A.SPRAV / d / "daily_positions.parquet") for k, d in REF_DIRS.items()}
    for k in REF_DIRS:
        assert _ref_mismatch(sp, k, ind[k]) == [], k
    for k in "бвг":                                   # строки различаются между собой и с базой — по доходности и просадке портфеля
        for s in L.STRATS:
            assert abs(ind[k][s]["ret"] - ind["а"][s]["ret"]) > 0.1 and abs(ind[k][s]["dd_portfolio_cumsum"] - ind["а"][s]["dd_portfolio_cumsum"]) > 0.1


def test_reference_rows_mutation_do_goda_Y_takes_base_positions_is_caught(real, monkeypatch):
    """Мутация: для строки б вместо каталога do_goda_Y читаются позиции базы — независимый пересчёт обязан это поймать (с мутацией красный, без неё зелёный)."""
    _, ctx = real
    kr = A.rate_series(A.implied_rate()[0])
    monkeypatch.setattr(A, "SPRAV_DIRS", {"б": "do_goda_Y"})
    own, base = _indep_ref(A.SPRAV / "do_goda_Y" / "daily_positions.parquet"), _indep_ref(A.SPRAV / "baza" / "daily_positions.parquet")
    ok = T.reference_rows(A.SPRAV, kr, ctx["agg1"], ctx["res1"])
    assert _ref_mismatch(ok, "б", own) == []                                           # без мутации — зелёный
    m = mutant(T.reference_rows, 'pos = A.read_v4_positions(f, A.END1)', 'pos = A.read_v4_positions(sprav / "baza" / "daily_positions.parquet", A.END1)', ns=vars(T))
    bad = m(A.SPRAV, kr, ctx["agg1"], ctx["res1"])
    assert _ref_mismatch(bad, "б", own) != []                                          # с мутацией — красный: строка б не равна счёту по своему каталогу
    assert _ref_mismatch(bad, "б", base) == []                                         # и равна счёту по базе, то есть мутация применилась


# ---------- Л11: выходные сессии, шкала «на календарный год», последний бар
def test_weekend_sessions_known_answer_and_mutation_caught():
    dts = pd.to_datetime(["2024-04-27", "2025-02-28", "2025-03-01", "2025-03-02", "2025-03-03", "2025-03-03"])      # повтор даты — одна сессия
    w = D.weekend_sessions(dts).set_index("year")
    assert w.loc[2024, "weekend"] == 1 and w.loc[2025, "sessions"] == 4 and w.loc[2025, "weekend"] == 2 and w.loc[2025, "first_weekend"] == "2025-03-01"
    m = mutant(D.weekend_sessions, "dy.dayofweek >= 5", "dy.dayofweek > 5")           # мутация: суббота не считается выходным днём
    assert m(dts).set_index("year").loc[2025, "weekend"] == 1 != w.loc[2025, "weekend"]


def _toy_pos(n=126):
    pos = np.zeros(n)
    pos[10:20], pos[50:60] = 1.0, -1.0
    gross = np.zeros(n)
    gross[10:20], gross[50:60] = 0.001, 0.002
    rows = [{"date": d, "strategy": s, "ticker": "SBER", "position": p, "daily_gross_return": g}
            for s in L.STRATS for d, p, g in zip(pd.bdate_range("2022-01-03", periods=n), pos, gross)]
    return pd.DataFrame(rows)


def test_calendar_year_table_known_answer_and_scale_mutation_caught():
    """126 строк = 0,5 «года» кода; Σnet = 20·0,001·… = 0,028 (комиссия на 4 переключениях); 2 входа. На календарный год (1 год): 2,8 % и 2 входа; по шкале кода: 5,6 % и 4,0."""
    t = D.calendar_year_table(_toy_pos(), years=1).set_index("strategy")
    assert t.loc["S3", "ret_calendar_pct"] == pytest.approx(2.8) and t.loc["S3", "tpy_calendar"] == pytest.approx(2.0)
    assert t.loc["S3", "ret_code_pct"] == pytest.approx(5.6) and t.loc["S3", "tpy_code"] == pytest.approx(4.0)
    assert t.loc["S3", "code_years_mean"] == pytest.approx(0.5) and t.loc["S3", "n_rows_min"] == 126
    m = mutant(D.calendar_year_table, "net.sum() * 100 / years", "net.sum() * 100 / (len(net) / A.BPY)")     # мутация: делим на n/252, как код
    mut = m(_toy_pos(), years=1).set_index("strategy").loc["S3", "ret_calendar_pct"]
    assert mut == pytest.approx(5.6) and mut != pytest.approx(2.8)                                           # мутант даёт не календарное значение
    m2 = mutant(D.calendar_year_table, "tc.append(entries / years)", "tc.append(entries)")                    # мутация: годы не учтены
    assert m2(_toy_pos(), years=2).set_index("strategy").loc["S3", "tpy_calendar"] == 2.0 != D.calendar_year_table(_toy_pos(), years=2).set_index("strategy").loc["S3", "tpy_calendar"]


def test_calendar_year_row_real_equals_code_scale_times_ratio(real):
    c = real[0]["na_kalendarnyj_god"].set_index("strategy")
    ratio = c["code_years_mean"] / c["calendar_years"]
    assert list(c["calendar_years"]) == [4, 4] and 4.2 < c.loc["S3", "code_years_mean"] < 4.22 and c.loc["S3", "n_rows_min"] == 1052
    assert (c["ret_calendar_pct"] / (c["ret_code_pct"] * ratio) - 1).abs().max() < 1e-3          # деление на 4 вместо n/252, масштаб по числу строк бумаги
    assert (c["tpy_calendar"] / (c["tpy_code"] * ratio) - 1).abs().max() < 1e-2                  # у кода входы в год округлены до 0,1 по бумаге
    assert (c["ret_calendar_pct"] > c["ret_code_pct"]).all() and (c["tpy_calendar"] > c["tpy_code"]).all()


def test_last_bar_zero_return_and_oos_note():
    pos = pd.DataFrame({"date": pd.to_datetime(["2026-02-02", "2026-02-03"] * 2), "daily_gross_return": [0.01, 0.0, -0.02, 0.0]})
    lb = D.last_bar(pos)
    assert lb["max_abs_gross"] == 0.0 and lb["rows"] == 2
    assert "содержательных — 26" in " ".join(D.notes_oos(27, lb)) and "03.02.2026" in " ".join(D.notes_oos(27, lb))
    lb2 = D.last_bar(pos.assign(daily_gross_return=[0.01, 0.002, -0.02, 0.0]))
    assert "содержательных" not in " ".join(D.notes_oos(27, lb2))                               # ненулевая последняя сессия — вывода о нулевой нет


def test_document_has_l11_sections(real):
    csv, ctx = real
    doc = I.render(csv, ctx, "2026-12-04 00:00:00 MSK")
    assert "**(а) 318 сессий в 2025.**" in doc and "65 — суббота/воскресенье" in doc and "во всей выборке 2022–2025 — 68" in doc
    assert "(:374)" in doc and "(:387)" in doc and "`w_equal` (:421-422)" in doc and "**(б) 2022 одинаков у напечатанного варианта и ALL/EW**" in doc
    assert "на календарный год (справочно)" in doc and "напечатано — по шкале кода n/252" in doc
    assert "содержательных — 26" in doc and doc.count("содержательных — 26") == 2           # блок «Вне выборки» и раздел второго периода
    assert "| доходность, %/год |" in doc and "входов за период" in doc and "**DC<N>**" in doc and "a_sprav/baza/params.csv" in doc
    assert "## 9. Что править в тексте и рисунках диссертации" in doc and "`fig_4_1_4_2.py:4, 102`" in doc and "`fig_4_3_4_4.py:4, 147`" in doc and "`v4_data_42.py:67–74`" in doc
