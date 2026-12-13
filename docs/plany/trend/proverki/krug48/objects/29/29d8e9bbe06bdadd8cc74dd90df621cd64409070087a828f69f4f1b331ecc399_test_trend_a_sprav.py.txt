"""Л9: заплаты кода c22a4b367, сравнение параметров, опыт с порчей цен, метрики — известные ответы и мутации.

Быстрые тесты не считают A на реальных данных; тяжёлое — под TREND_SLOW=1.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
import a_sprav as CLI  # noqa: E402
import a_sprav_lib as A  # noqa: E402
import a_sprav_opyt as O  # noqa: E402

LINES = {"capture_decl": 118, "capture_pass": 544, "capture_top10": 607, "train_before_Y": 494, "comm_005": 115}
SRC = A.source_at_commit()


def _line(src, old):
    return src[:src.index(old)].count("\n") + 1


# ───────────── заплаты ─────────────
def test_patches_hit_expected_lines_exactly_once():
    for nm, (old, _new) in A.PATCHES.items():
        assert SRC.count(old) == 1, nm
        assert _line(SRC, old) == LINES[nm], nm


def test_patch_refuses_when_source_differs():
    for nm in A.PATCHES:
        old = A.PATCHES[nm][0]
        with pytest.raises(SystemExit):
            A.apply_patches(SRC.replace(old, "# изменено\n"), [nm])      # заплаты нет в тексте
        with pytest.raises(SystemExit):
            A.apply_patches(SRC + old, [nm])                                # два вхождения


def test_honest_variants_verify_and_hit_same_lines_as_diff():
    for v in A.VARIANTS:
        src = A.patched_source(v)
        assert A.comm_value(src) == A.COMM_SEL[v]
        assert ("train_end, _ = _year_bounds(dates, test_year)" in src) == ("train_before_Y" in A.VARIANTS[v])
        assert "_, train_end = _year_bounds(dates, test_year)" not in src or "train_before_Y" not in A.VARIANTS[v]
    d = A.make_diff("do_goda_Y")
    assert "-        _, train_end = _year_bounds(dates, test_year)" in d and "COMM_DAILY" not in d
    assert "-COMM_DAILY  = 0.0040" in A.make_diff("kom_005") and "train_end, _" not in A.make_diff("kom_005")


def test_mutation_do_goda_Y_named_applied_but_patch_missing():
    wrong = A.apply_patches(SRC, A.CAP)                    # только запись параметров
    with pytest.raises(SystemExit, match="train_before_Y"):
        A.verify_variant(wrong, "do_goda_Y")


def test_mutation_kom_005_keeps_commission_040():
    wrong = A.apply_patches(SRC, A.CAP)
    assert A.comm_value(wrong) == 0.0040
    with pytest.raises(SystemExit):
        A.verify_variant(wrong, "kom_005")
    only_value = A.apply_patches(SRC, A.CAP + ("comm_005",)) + "\nCOMM_DAILY = 0.0040\n"   # заплата на месте, но действует 0,40 %
    with pytest.raises(SystemExit, match="комиссия"):
        A.verify_variant(only_value, "kom_005")


def test_mutation_extra_patch_in_baza_is_refused():
    with pytest.raises(SystemExit, match="лишняя"):
        A.verify_variant(A.apply_patches(SRC, A.VARIANTS["do_goda_Y"]), "baza")


def test_saved_diffs_equal_regenerated():
    for v in A.VARIANTS:
        f = A.OUT / v / "kod.diff"
        if f.exists():
            assert f.read_text() == A.make_diff(v)


# ───────────── сравнение параметров ─────────────
def _rec(vals, crit):
    return [({"w": w}, {"r": 1}, {"e": 0}, c) for w, c in zip(vals, crit)]


def test_compare_recs_known_answers():
    base = _rec([10, 15, 20], [0.3, 0.2, 0.1])
    assert A.compare_recs(base, _rec([10, 15, 20], [0.3, 0.2, 0.1])) == {"params_changed": False, "set_changed": False, "criterion_changed": False}
    assert A.compare_recs(base, _rec([10, 15, 20], [0.3, 0.2, 0.11])) == {"params_changed": False, "set_changed": False, "criterion_changed": True}
    assert A.compare_recs(base, _rec([15, 10, 20], [0.3, 0.2, 0.1])) == {"params_changed": True, "set_changed": False, "criterion_changed": False}
    assert A.compare_recs(base, _rec([10, 15, 25], [0.3, 0.2, 0.1]))["set_changed"] is True


def test_param_changes_known_answer():
    def frame(w3):
        rows = [{"strategy": "S3_Donchian", "ticker": "T", "test_year": 2022, "rank": k, "sp_dc_window": w} for k, w in enumerate([10, 15], 1)]
        rows += [{"strategy": "S3_Donchian", "ticker": "T", "test_year": 2023, "rank": k, "sp_dc_window": w} for k, w in enumerate(w3, 1)]
        return pd.DataFrame(rows)
    b, v = frame([10, 15]), frame([15, 10])
    cols = [c for c in A.PARAM_COLS if c.startswith(("sp_", "rm_", "ep_"))]
    for c in cols:
        b[c] = b.get(c, np.nan)
        v[c] = v.get(c, np.nan)
    ch = A.param_changes(b, v).set_index("test_year")
    assert not ch.loc[2022, "set_changed"] and not ch.loc[2022, "top1_changed"]
    assert not ch.loc[2023, "set_changed"] and ch.loc[2023, "top1_changed"]       # тот же набор, другой ранг 1


def test_pos_share_same_known_answer():
    k = {"strategy": "S", "ticker": "T", "test_year": 2022}
    base = pd.DataFrame([{**k, "date": pd.Timestamp("2022-01-0%d" % d), "position": p} for d, p in zip(range(3, 7), [0, 1, 1, 0])])
    var = base.copy()
    var.loc[1, "position"] = 0.0
    assert A.pos_share_same(base, var) == (0.75, 0)
    assert A.pos_share_same(base, base.iloc[:3])[1] == 1


def test_exact_equal_is_bitwise():
    def frame(p):
        return pd.DataFrame({"strategy": "S", "approach": "A", "ticker": "T", "date": pd.date_range("2022-01-03", periods=3),
                             "test_year": 2022, "position": p, "daily_gross_return": [0.01, 0.0, -0.01]})
    ok, _ = CLI.exact_equal(frame([0.0, 1.0, 1.0]), frame([0.0, 1.0, 1.0]))
    assert ok
    ok2, info = CLI.exact_equal(frame([0.0, 1.0, 1.0 + 1e-12]), frame([0.0, 1.0, 1.0]))
    assert not ok2 and info["diff_pos"] == 1                                     # допуска нет
    assert not CLI.exact_equal(frame([0.0, 1.0, 1.0]).iloc[:2], frame([0.0, 1.0, 1.0]))[0]


# ───────────── порча цен и вердикт ─────────────
def _daily():
    d = pd.date_range("2023-01-02", "2024-12-31", freq="B")
    p = 100 + np.arange(len(d), dtype=float)
    f = pd.DataFrame({"ticker": "AAA", "date": d, "open": p, "high": p + 1, "low": p - 1, "close": p, "volume": 1})
    g = f.copy()
    g["ticker"] = "BBB"
    return pd.concat([f, g], ignore_index=True)


def test_corrupt_only_window_ticker_and_keeps_order():
    d = _daily()
    lo, hi = pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01")
    c, n = O.corrupt(d, "AAA", lo, hi, seed=1, sigma=0.15)
    m = (d["ticker"] == "AAA") & (d["date"] >= lo) & (d["date"] < hi)
    assert n == int(m.sum()) > 100 and not c.equals(d)
    assert (c.loc[~m] == d.loc[~m]).all().all()                                  # вне окна и у другой бумаги — без изменений
    assert (c.loc[m, "high"] >= c.loc[m, "low"]).all() and (c.loc[m, "close"] != d.loc[m, "close"]).all()
    assert (c.loc[m, "volume"] == d.loc[m, "volume"]).all()
    c2, _ = O.corrupt(d, "AAA", lo, hi, seed=1, sigma=0.15)
    assert c.equals(c2) and not O.corrupt(d, "AAA", lo, hi, seed=2)[0].equals(c)  # seed фиксирует порчу
    assert d["close"].iloc[0] == 100.0                                           # исходная таблица не тронута


def test_windows_known_answer():
    d = _daily()
    ts = pd.Timestamp
    assert O.window(d, "AAA", 2023, "corrupt_Y") == (ts("2023-07-01"), ts("2024-01-01"))
    assert O.window(d, "AAA", 2023, "control_Y1") == (ts("2024-07-01"), ts("2025-01-01"))
    assert O.window(d, "AAA", 2023, "boundary_Y1") == (ts("2024-01-01"), ts("2024-01-02"))
    assert O.window(d, "AAA", 2023, "boundary_Y") == (ts("2023-01-02"), ts("2023-01-03"))
    assert O.window(d, "AAA", 2023, "clean") is None


def _toy_select(close, train_end):
    """Игрушечный отбор окна w по доходности обучения [0, train_end) — как approach_a_v4 берёт train_end."""
    best = []
    for w in (5, 10, 20, 40):
        sm = pd.Series(close).rolling(w).mean().to_numpy()
        pos = np.where(close[:train_end] > sm[:train_end], 1.0, -1.0)
        r = np.diff(np.log(close[:train_end + 1]))[: train_end - 1]
        best.append(({"w": w}, {"r": 1}, {"e": 0}, float(np.nansum(pos[:-1] * r[: len(pos) - 1]))))
    return sorted(best, key=lambda t: -t[3])


def test_toy_selection_detects_year_inclusion_and_control():
    rng = np.random.default_rng(0)
    n = 750                                                  # три «года» по 250 баров, Y = второй
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    start_y, end_y = 250, 500

    def bad(arr, lo, hi):
        a = arr.copy()
        a[lo:hi] *= np.exp(0.15 * np.random.default_rng(7).standard_normal(hi - lo))
        return a
    for train_end, expect_corrupt_y, expect_control in ((end_y, True, False), (start_y, False, False), (n, True, True)):
        base = _toy_select(close, train_end)
        c_y = A.compare_recs(base, _toy_select(bad(close, 375, end_y), train_end))
        c_y1 = A.compare_recs(base, _toy_select(bad(close, 625, n), train_end))
        assert (c_y["criterion_changed"], c_y1["criterion_changed"]) == (expect_corrupt_y, expect_control), train_end
    # train_end = n — мутация «обучение видит Y+1»: контроль обязан поймать


def test_verdict_known_answer_and_mutations():
    def ops(by):
        rows = []
        for (v, m), (p, c) in by.items():
            for i in range(12):
                rows.append({"variant": v, "mode": m, "params_changed": i < p, "set_changed": i < p, "criterion_changed": i < c,
                             "clean_equals_full": True})
        return pd.DataFrame(rows)
    honest = {("baza", "corrupt_Y"): (11, 12), ("baza", "control_Y1"): (0, 0), ("do_goda_Y", "corrupt_Y"): (0, 0)}
    assert A.verdict(A._opyt_agg(ops(honest)))[0] is True
    assert A.verdict(A._opyt_agg(ops({**honest, ("baza", "control_Y1"): (0, 1)})))[0] is False   # порча Y+1 меняет Y
    assert A.verdict(A._opyt_agg(ops({**honest, ("do_goda_Y", "corrupt_Y"): (0, 2)})))[0] is False  # do_goda_Y не изолирован
    assert A.verdict(A._opyt_agg(ops({**honest, ("baza", "corrupt_Y"): (0, 11)})))[0] is False       # год Y не входит


# ───────────── метрики ─────────────
def _pos_frame(n=1000):
    d = pd.bdate_range("2022-01-03", periods=n)
    d = d[d <= "2025-12-31"]
    rng = np.random.default_rng(3)
    pos = np.where(rng.random(len(d)) < 0.5, 1.0, 0.0)
    pos[0] = 1.0
    gross = pos * rng.normal(0.0005, 0.01, len(d))
    return pd.DataFrame({"date": d, "strategy": "S3_Donchian", "tf": "daily", "ticker": "T", "approach": "A",
                         "test_year": d.year, "position": pos, "daily_gross_return": gross})


def test_metrics_known_answers_zero_rate():
    pos = _pos_frame()
    kr = pd.Series(0.0, index=pd.bdate_range("2021-01-01", "2026-02-27"))
    m = A.metrics(pos, "S3_Donchian", kr)
    net = pos["daily_gross_return"].to_numpy() - np.abs(np.diff(pos["position"].to_numpy(), prepend=0.0)) * 0.0005
    exp = float(net.mean() / net.std(ddof=1) * np.sqrt(252))
    assert m["sharpe_trading"] == pytest.approx(exp, rel=1e-12)
    assert m["sharpe_excess"] == pytest.approx(exp, rel=1e-9)                    # ставка 0: избыточный = торговый
    assert m["ret_pct"] == pytest.approx(net.mean() * 252 * 100, rel=1e-12)
    assert m["expo_pct"] == pytest.approx(pos["position"].mean() * 100, rel=1e-12)
    assert m["n_tickers"] == 1 and set(m["by_year"]) == {2022, 2023, 2024, 2025}
    y = pos["date"].dt.year.to_numpy() == 2023                                   # год: |Δпозиции| по всей истории, не заново на срезе
    assert m["by_year"][2023][0] == pytest.approx(net[y].mean() / net[y].std(ddof=1) * np.sqrt(252), rel=1e-12)
    assert m["by_year"][2023][1] == pytest.approx(m["by_year"][2023][0], rel=1e-9)


def test_metrics_excess_drops_with_rate_and_commission_sign():
    pos = _pos_frame()
    k0 = pd.Series(0.0, index=pd.bdate_range("2021-01-01", "2026-02-27"))
    k1 = k0 + 0.15
    a, b = A.metrics(pos, "S3_Donchian", k0), A.metrics(pos, "S3_Donchian", k1)
    assert b["sharpe_excess"] != a["sharpe_excess"] and b["sharpe_trading"] == a["sharpe_trading"]
    assert A.metrics(pos, "S3_Donchian", k0, comm=0.0)["sharpe_trading"] > a["sharpe_trading"]   # комиссия уменьшает Шарп


def test_trades_per_year_main_is_code_definition_second_is_cells_Л10():
    """Основная колонка — `compute_per_ticker_stats` (вход из нуля со 2-й строки, округление 0,1 по бумаге); второе определение — серии в ячейках бумага×год."""
    pos = _pos_frame()
    kr = pd.Series(0.0, index=pd.bdate_range("2021-01-01", "2026-02-27"))
    m = A.metrics(pos, "S3_Donchian", kr)
    p = pos["position"].to_numpy()
    entries = int(np.sum((np.abs(p[1:]) > 0) & (np.abs(p[:-1]) == 0)))
    assert m["trades_per_year"] == round(entries / (len(p) / 252), 1)
    assert m["trades_per_year_cells"] != m["trades_per_year"]                   # второе определение — другое число, оно подписывается отдельно
    mut = A.AI.ticker_stats
    A.AI.ticker_stats = lambda *a, **k: {**mut(*a, **k), "trades_yr": 0.0}      # мутация: основная колонка не из кода диссертации
    try:
        assert A.metrics(pos, "S3_Donchian", kr)["trades_per_year"] == 0.0
    finally:
        A.AI.ticker_stats = mut
    assert A.metrics(pos, "S3_Donchian", kr)["trades_per_year"] == m["trades_per_year"]


def test_trading_sharpe_after_commission_below_gross_and_equal_without_commission_Л10():
    """В stage5c `sharpe_trading` — по валовой доходности (до комиссии); Л9 — по net: расхождение 1,084 против 1,055 — комиссия."""
    pos = _pos_frame()
    kr = pd.Series(0.0, index=pd.bdate_range("2021-01-01", "2026-02-27"))
    a, z = A.metrics(pos, "S3_Donchian", kr), A.metrics(pos, "S3_Donchian", kr, comm=0.0)
    assert z["sharpe_trading"] == pytest.approx(z["sharpe_trading_gross"], rel=1e-12)
    assert a["sharpe_trading_gross"] == pytest.approx(z["sharpe_trading"], rel=1e-12)       # валовой не зависит от ставки комиссии
    assert a["sharpe_trading"] < a["sharpe_trading_gross"]


def test_reserve_counts_real_outputs_if_present_Л10():
    if not (A.OUT / "baza" / "params.csv").exists():
        pytest.skip("нет выходов")
    got = {}
    for v in A.VARIANTS:
        info = A.AI.top10_info(pd.read_csv(A.OUT / v / "params.csv", float_precision="round_trip"))
        for s in ("S3", "S4"):
            x = [i for (ss, _, _), i in info.items() if ss == s]
            got[(v, s)] = (sum(i["pass"] == "reserve" for i in x), len(x))
    assert got[("baza", "S3")] == (60, 68) and got[("baza", "S4")] == (27, 68)
    assert got[("do_goda_Y", "S3")] == (57, 68) and got[("do_goda_Y", "S4")] == (25, 68)
    assert got[("kom_005", "S3")] == (31, 68) and got[("do_goda_Y_kom_005", "S4")] == (3, 68)


# ───────────── на реальных выходах и данных ─────────────
def test_real_outputs_if_present():
    f = A.OUT / "baza" / "daily_positions.parquet"
    if not f.exists():
        pytest.skip("нет выходов")
    ok, info = CLI.exact_equal(pd.read_parquet(f), CLI.saved_a())
    assert ok, info
    for v in A.VARIANTS:
        p = pd.read_csv(A.OUT / v / "params.csv")
        last = p[p["rank"] == 1].groupby("test_year")["train_last_date"].max()
        for y, d in last.items():
            assert (pd.Timestamp(d).year == y) == ("do_goda_Y" not in v)           # база: конец года Y; do_goda_Y: конец Y−1


@pytest.mark.skipif(os.environ.get("TREND_SLOW") != "1", reason="тяжёлое: TREND_SLOW=1")
def test_slow_real_corruption_baza_changes_do_goda_does_not():
    import perezapusk_lib as PL
    daily = A.load_daily()
    res = {}
    for v in ("baza", "do_goda_Y"):
        swf, v4 = PL.load_modules(A.scripts_dir(v))
        _, clean = A.run_a(swf, v4, daily, "SBER", years=(2023,))
        d2, _ = O.corrupt(daily, "SBER", pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01"))
        _, bad = A.run_a(swf, v4, d2, "SBER", years=(2023,))
        res[v] = [A.compare_recs(c[5], b[5]) for c, b in zip(clean, bad)]
        for m in sys.modules.copy():
            if m in ("strategies_walkforward", "strategies_walkforward_v4"):
                del sys.modules[m]
    assert all(r["criterion_changed"] for r in res["baza"])
    assert not any(r["criterion_changed"] or r["params_changed"] for r in res["do_goda_Y"])


# ───────────── Л11: цены позже границы до счёта не доходят ─────────────
def test_load_daily_drops_prices_after_cutoff_and_mutation_without_filter_is_caught(tmp_path, monkeypatch):
    """Синтетические цены: 26.02 и 27.02.2026 остаются, 02.03 и 05.03.2026 — нет (данные с 02.03.2026 не читаются). Мутация: фильтр `date <= CUTOFF` снят."""
    import inspect
    d = pd.DataFrame({"ticker": "SBER", "date": pd.to_datetime(["2026-02-26", "2026-02-27", "2026-03-02", "2026-03-05"]),
                      "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0})
    d.to_parquet(tmp_path / "ohlcv_daily_full.parquet")
    monkeypatch.setattr(A, "DATA", tmp_path)
    got = A.load_daily()
    assert list(got["date"]) == list(pd.to_datetime(["2026-02-26", "2026-02-27"])) and got["date"].max() == A.PL.CUTOFF
    src = inspect.getsource(A.load_daily)
    flt = ', filters=[("date", "<=", PL.CUTOFF)]'
    assert flt in src
    g = dict(vars(A))
    exec(src.replace(flt, ""), g)                                       # копия функции с подложенной ошибкой
    assert g["load_daily"]()["date"].max() == pd.Timestamp("2026-03-05")   # мутация: строка после границы дошла до счёта — тест выше её ловит
