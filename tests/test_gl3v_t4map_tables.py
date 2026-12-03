"""Р11-MAP, G4 и G6: разложение Δ по клеткам против независимого пересчёта; мутации № 1, № 15, № 160, Д7 и «шок не исключён».

Мутант — подмена внутренней функции; детектор обязан его поймать (честная версия проходит). Мутанты — подменой в процессе теста, не в копии дерева.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import fixrel
from models_v2.gl3v.t4map import frames as Fr, inputs as In, regime as Rg, tables as Tb

TK = [f"T{i:02d}" for i in range(17)]


def synth(seed: int = 5) -> pd.DataFrame:
    """17 бумаг, годы t⁺ 2017–2021, разное число строк в клетке; потери гибрида и пяти соперников; режимы — случайные классы."""
    rs = np.random.RandomState(seed)
    rows = []
    for k, t in enumerate(TK):
        for yi, y in enumerate(range(2017, 2022)):
            n = 3 + (k + 2 * yi) % 5
            days = pd.Timestamp(y, 1, 5) + pd.to_timedelta(np.sort(rs.choice(300, n, replace=False)), unit="D")
            for d in days:
                rows.append((d, t, d + pd.Timedelta(days=7), y))
    L = pd.DataFrame(rows, columns=["date", "ticker", "tp", "year"])
    L["y"] = 1.0
    for c in ("F", *Fr.NAMES):
        L[c] = rs.rand(len(L)) * 0.5 + 0.1
    for v, k in (("sig3", 3), ("jsh3", 3), ("spike", 2), ("mk3", 3)):
        L[v] = rs.randint(0, k, len(L))
    return L


def brute_m17(L, col, mask):
    """Независимый расчёт: словари и циклы, без groupby."""
    s, n = {}, {}
    for t, v, m in zip(L["ticker"], L[col], mask):
        if m:
            s[t], n[t] = s.get(t, 0.0) + v, n.get(t, 0) + 1
    return sum(s[t] / n[t] for t in s) / len(s)


def brute_cells(L, S, mask):
    """{(ticker, year): вклад} по определению: 100/(17·L_F)·(n_ty/n_t)·(Q_F,ty − Q_S,ty)."""
    sums, cnt, nt = {}, {}, {}
    for t, y, f, s, m in zip(L["ticker"], L["year"], L["F"], L[S], mask):
        if m:
            a = sums.setdefault((t, y), [0.0, 0.0])
            a[0], a[1] = a[0] + f, a[1] + s
            cnt[(t, y)], nt[t] = cnt.get((t, y), 0) + 1, nt.get(t, 0) + 1
    lf = brute_m17(L, "F", mask)
    return {k: 100.0 / (17 * lf) * (cnt[k] / nt[k[0]]) * (v[0] - v[1]) / cnt[k] for k, v in sums.items()}


def test_m17_and_delta_known_answer():
    L = synth()
    M = Tb.masks(L)["dev"]
    for c in ("F", *Fr.NAMES):
        assert Tb.m17(L, c, M) == pytest.approx(brute_m17(L, c, M), abs=1e-14)
    lf, ls, d = Tb.total(L, M, "GRU")
    assert d == pytest.approx(100 * (brute_m17(L, "F", M) - brute_m17(L, "GRU", M)) / brute_m17(L, "F", M), abs=1e-12)


def test_cells_equal_independent_brute_force_and_sum_to_delta():
    L = synth()
    M = Tb.masks(L)["main"]
    for S in Fr.NAMES:
        got = Tb.cells(L, M, S, ["year"])
        ref = brute_cells(L, S, M)
        assert len(got) == len(ref) == 85
        for r in got.itertuples():
            assert r.contrib == pytest.approx(ref[(r.ticker, r.year)], abs=1e-12)
        assert sum(ref.values()) == pytest.approx(Tb.total(L, M, S)[2], abs=1e-12)


def test_identity_over_all_tables_and_best():
    L = synth()
    for key in ("dev", "main", "a", "b"):
        assert Tb.identity(5, L, Tb.masks(L)[key], Rg.VARS) < 1e-12


def test_best_in_cell_is_never_worse_than_any_opponent():
    L = synth()
    M = Tb.masks(L)["dev"]
    best = Tb.total(L, M, Tb.BEST, ["year"])[2]
    assert all(best >= Tb.total(L, M, S, [])[2] - 1e-12 for S in Fr.NAMES)


def test_tables_shape_and_regime_totals():
    L = synth()
    M = Tb.masks(L)["main"]
    assert len(Tb.tick_table(5, L, M)) == 17 * 6 and len(Tb.year_table(5, L, M)) == 5 * 6 and len(Tb.cell_table(5, L, M)) == 85 * 6
    R = Tb.regime_table(5, L, M, Rg.LABELS)
    for (v, S), g in R.groupby(["var", "S"]):
        assert g["contrib_pct"].sum() == pytest.approx(g["total_delta_pct"].iloc[0], abs=1e-12)
        assert g["share_rows"].sum() == pytest.approx(1.0, abs=1e-12)


# ---- мутации ----
def _caught(L, M, S="GRU") -> bool:
    """Детектор: М17 и Δ модуля равны независимому расчёту."""
    ref = 100 * (brute_m17(L, "F", M) - brute_m17(L, S, M)) / brute_m17(L, "F", M)
    try:
        return abs(Tb.total(L, M, S)[2] - ref) > 1e-9
    except Exception:  # noqa: BLE001 — отказ тоже «поймано»
        return True


def test_honest_is_not_flagged():
    L = synth()
    assert not _caught(L, Tb.masks(L)["main"])


def test_mutation_qlike_mean_of_annual_means_is_caught_160():
    """№ 160: потеря окна как среднее годовых значений вместо среднего по строкам бумаги."""
    def m17_annual(L, col, mask):
        sub = L.loc[mask]
        return float(sub.groupby(["ticker", "year"])[col].mean().groupby("ticker").mean().mean())
    L, orig = synth(), Tb.m17
    try:
        Tb.m17 = m17_annual
        assert _caught(L, Tb.masks(L)["main"])
    finally:
        Tb.m17 = orig


def test_mutation_pooled_rows_instead_of_per_ticker_is_caught_d7():
    """Д7: одно определение — пул строк (D2) вместо среднего средних бумаг дал бы другую L."""
    L, orig = synth(), Tb.m17
    try:
        Tb.m17 = lambda L_, col, mask: float(L_.loc[mask, col].mean())
        assert _caught(L, Tb.masks(L)["main"])
    finally:
        Tb.m17 = orig


def test_mutation_ticker_weights_ddof_like_is_caught_d7():
    """Д7: вес бумаги ∝ числу строк (вместо 1/17) — тождество разложения и Δ расходятся."""
    L, orig = synth(), Tb.m17
    try:
        Tb.m17 = lambda L_, col, mask: float(L_.loc[mask].groupby("ticker")[col].sum().sum() / mask.sum())
        assert _caught(L, Tb.masks(L)["main"])
    finally:
        Tb.m17 = orig


def test_shock_rows_are_excluded_and_mutation_is_caught():
    L = synth()
    d = pd.bdate_range("2020-01-02", "2020-06-30")
    X = pd.DataFrame({"date": np.repeat(d.values, 17), "ticker": TK * len(d)})
    X["tp"], X["year"] = X["date"] + pd.Timedelta(days=7), 2020
    X["y"] = 1.0
    for c in ("F", *Fr.NAMES):
        X[c] = 0.3
    M = Tb.masks(X)
    inw = (d >= "2020-02-01") & (d <= "2020-04-30")
    assert X.loc[~M["main"], "date"].nunique() == int(inw.sum())
    assert X.loc[M["main"], "date"].between("2020-02-01", "2020-04-30").sum() == 0
    assert X.loc[~M["a"], "date"].nunique() >= 1 and (M["b"] <= M["main"]).all()  # (б) строже основного
    want = set(d[inw])

    def wrong(L_):  # детектор: исключённые даты ≠ датам окна шока
        return set(L_.loc[~Tb.masks(L_)["main"], "date"]) != want

    assert not wrong(X)
    orig = Tb.masks
    try:
        Tb.masks = lambda L_: {**orig(L_), "main": pd.Series(True, index=L_.index)}  # мутант: шок не исключён
        assert wrong(X)
        Tb.masks = lambda L_: {**orig(L_), "main": ~L_["tp"].between(*Tb.SHOCK)}  # мутант: окно по t⁺ вместо d
        assert wrong(X)
    finally:
        Tb.masks = orig


def test_shock_table_has_all_windows_and_two_sensitivities():
    L = synth()
    L.loc[L.groupby("ticker").head(2).index, "date"] = pd.Timestamp("2020-03-02")  # по две строки каждой бумаги в окне шока
    S = Tb.shock_table(5, L)
    assert set(S["window"]) == {"dev", "main", "a", "b", "shock"} and len(S) == 5 * 5


# ---- кадры ----
def _frames(n=6):
    dates = pd.bdate_range("2019-01-02", periods=n)
    y = np.arange(1, n + 1) * 1e-4
    hyb = pd.DataFrame({"date": dates, "ticker": "AAA", "tp": dates + pd.Timedelta(days=7), "y": y, "lnf": np.log(y * 2)})
    opp = pd.DataFrame({"date": dates, "ticker": "AAA", "rv": y, "f": y})  # оракул: f = y, потеря 0
    return hyb, opp


def test_build_known_answer_oracle_has_zero_loss_and_hybrid_known_loss():
    hyb, opp = _frames()
    L = Fr.build(hyb, {"HAR-J": [opp]})
    assert np.allclose(L["HAR-J"], 0.0, atol=1e-14)
    assert np.allclose(L["F"], 0.5 - np.log(0.5) - 1.0)  # r = rv/F = 1/2


def test_build_averages_seed_losses_not_forecasts():
    hyb, opp = _frames()
    a, b = opp.assign(f=opp["f"] * 2), opp.assign(f=opp["f"] / 2)  # r = 1/2 и 2
    L = Fr.build(hyb, {"X": [a, b]})
    want = (0.5 - np.log(0.5) - 1 + 2 - np.log(2) - 1) / 2
    assert np.allclose(L["X"], want)


def test_mutation_forecast_shifted_plus_one_day_is_caught_1():
    """№ 1: прогноз соперника дня d подменён прогнозом дня d+1."""
    hyb, opp = _frames()
    orig = Fr._join

    def shifted(key, f):
        g = f.assign(f=f.groupby("ticker")["f"].shift(-1))
        return key.merge(g[["date", "ticker", "rv", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")

    try:
        Fr._join = shifted
        with pytest.raises(SystemExit):
            Fr.build(hyb, {"HAR-J": [opp]})
    finally:
        Fr._join = orig
    assert np.allclose(Fr.build(hyb, {"HAR-J": [opp]})["HAR-J"], 0.0, atol=1e-14)


def test_build_refuses_missing_keys_and_rv_mismatch():
    hyb, opp = _frames()
    with pytest.raises(SystemExit):
        Fr.build(hyb, {"X": [opp.iloc[:-1]]})
    with pytest.raises(SystemExit):
        Fr.build(hyb, {"X": [opp.assign(rv=opp["rv"] * (1 + 1e-6))]})
    with pytest.raises(SystemExit):
        Fr.build(hyb, {"X": [opp.assign(f=-opp["f"])]})


def _fake_root(tmp_path, tps, archive=True, release=12, live=True):
    """Фальшивый корень. Манифест R12 — АРХИВ `FIX/arhiv/FIX_h5_ac7437be.json` (`release` 12, коммит `93f1170d…`; так его ждёт `fixrel`, Л21-К);
    живой `FIX/FIX_h5.json` — другой (имитация R15: чужой id канала, несуществующий файл ряда): читать его нельзя."""
    fix = tmp_path / "docs/otchety/gl3v/FIX"
    (fix / "arhiv").mkdir(parents=True)
    hyb = {"hybrid": {"id": "T4C9H5.F", "frame": {"file": "hyb.parquet", "forecast": "lnf", "log": True}}}
    if archive:
        (fix / "arhiv" / "FIX_h5_ac7437be.json").write_text(json.dumps({"release": release, "commit": "93f1170d2bf5" + "0" * 28} | hyb), encoding="utf-8")
    if live:
        (fix / "FIX_h5.json").write_text(json.dumps({"release": 15, "commit": "15" * 20, "hybrid": {"id": "T4C9H5.F.R15", "frame": {"file": "net_takogo.parquet", "forecast": "lnf", "log": True}}}), encoding="utf-8")
    n = len(tps)
    pd.DataFrame({"date": pd.bdate_range("2021-12-01", periods=n), "ticker": "AAA", "tp": pd.to_datetime(tps), "y": 1e-4, "lnf": np.log(1e-4)}).to_parquet(tmp_path / "hyb.parquet")
    return tmp_path


def test_hybrid_dev_keeps_only_tplus_up_to_2021(tmp_path):
    root = _fake_root(tmp_path, ["2021-12-20", "2021-12-31", "2022-01-03", "2022-01-10"])
    d = Fr.hybrid_dev(5, root)
    assert len(d) == 2 and d["tp"].max() == pd.Timestamp("2021-12-31")


def test_hybrid_dev_reads_archive_not_live_and_refuses_without_archive_or_other_release(tmp_path):
    """Л21-К: канал гибрида — из архива R12; живой манифест (R15) не читается; нет архива или в нём иной выпуск — отказ, а не живой."""
    tps = ["2021-12-20", "2021-12-31"]
    assert len(Fr.hybrid_dev(5, _fake_root(tmp_path / "a", tps))) == 2
    with pytest.raises(fixrel.NoRelease):
        Fr.hybrid_dev(5, _fake_root(tmp_path / "b", tps, archive=False))
    with pytest.raises(fixrel.NoRelease):
        Fr.hybrid_dev(5, _fake_root(tmp_path / "c", tps, release=13))


def test_mutation_target_beyond_2021_is_caught_15(tmp_path, monkeypatch):
    """№ 15: чтение без фильтра по t⁺ даёт цели 2022 в dev — отказ."""
    root = _fake_root(tmp_path, ["2021-12-20", "2022-01-03", "2022-01-10", "2022-02-01"])
    real = pd.read_parquet
    monkeypatch.setattr(Fr.pd, "read_parquet", lambda p, **kw: real(p, **{k: v for k, v in kw.items() if k != "filters"}))
    with pytest.raises(SystemExit):
        Fr.hybrid_dev(5, root)


def test_lock_problems_flags_dates_after_dev():
    ok = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")], "tp": [pd.Timestamp("2021-12-31")]})
    bad = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")], "tp": [pd.Timestamp("2026-03-02")]})
    assert In.lock_problems({"a": ok}) == [] and len(In.lock_problems({"b": bad})) == 1
    assert In.forbidden("data/fwd_x/a.csv") and In.forbidden("data/dre_fwd/a") and In.forbidden("a/test_locked/b") and not In.forbidden("data/regen/gl3v/T4/a.parquet")
