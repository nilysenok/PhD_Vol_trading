"""Тесты листа В21-CLOCK (H22-80, H22-81, H22-82; контроли C80, C81). Синтетика — всегда; проверки на настоящих рядах dev — с skipif, если корня данных нет. Мутанты — подмена: инвариант обязан упасть
(`MUTANT-CAUGHT`). «Значение дня d+1» и «окно вперёд» ловятся тестом усечения: значение признака на дне d не меняется, если ряд после d отрезан. В сеть тесты не ходят; окно после 2021 не читается.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22k import closure as CL
from models_v2.gl3v.lgbm_h22k.clock import __main__ as CLI, define as D, known, matrix as M, score as SC, store as ST
from models_v2.gl3v.lgbm_h22s import score as SC0, store as S0

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
need_data = pytest.mark.skipif(not (R / "data/regen/features_pit_v3.parquet").exists(), reason="нет корня данных")
CLOSURE_SHA = "9e70721a5efe8ad22bcfb6794c15e7204f7f4a38a7ff54e3b86a0ab108a3e5ab"  # sha замыкания ворот lgbm_h22k до листа (замер 05.12.2026 16:16)


def inputs(n=400, seed=0):
    idx = pd.bdate_range("2015-01-01", periods=n)
    g = np.random.default_rng(seed)
    close = pd.Series(1000 * np.exp(np.cumsum(g.normal(0, 0.01, n))), index=idx)
    im = pd.DataFrame({"close": close, "high": close * np.exp(g.uniform(0.002, 0.02, n)), "low": close * np.exp(-g.uniform(0.002, 0.02, n))})
    rvi = pd.Series(25 * np.exp(np.cumsum(g.normal(0, 0.03, n))), index=idx)
    kr = pd.Series(np.round(8 + np.cumsum(g.choice([0, 0, 0, 0.25, -0.25], n)), 2), index=idx)
    return rvi, im, kr


def blk(rvi, im, kr, cal):
    return D.block(rvi, im, kr, cal)


def leaks(fn, rvi, im, kr, dates) -> bool:
    """Признак на d зависит от рядов после d: значение на рядах, усечённых по d, отличается от значения на полных."""
    full = fn(rvi, im, kr, rvi.index)
    return any(not np.allclose(fn(rvi.loc[:d], im.loc[:d], kr.loc[:d], rvi.index[rvi.index <= d]).loc[d].to_numpy(), full.loc[d].to_numpy(), equal_nan=True) for d in dates)


def test_time_index_known_answer_monotone_and_ticker_independent():
    cal = pd.bdate_range("2016-01-01", periods=50)
    ti = D.time_index(pd.DatetimeIndex(np.repeat(cal.to_numpy(), 3)))  # три бумаги на дату
    assert np.array_equal(ti.to_numpy(), np.arange(50.0)) and ti.index.is_monotonic_increasing and ti.index.equals(cal)
    assert D.time_index(cal[:10]).loc[cal[9]] == 9 == ti.loc[cal[9]]  # значение на d не зависит от дат после d
    assert D.time_index(cal[:21].append(cal[22:])).loc[cal[30]] == 29  # дыра в календаре — номер сессии, не календарный день


def test_time_index_truncation_and_forward_mutants_caught():
    cal = pd.bdate_range("2016-01-01", periods=120)
    full = D.time_index(cal)
    assert all(D.time_index(cal[cal <= d]).loc[d] == full.loc[d] for d in cal[[5, 40, 80, 119]])
    fwd = full.shift(-1)  # MUTANT: значение дня d+1
    assert any(D.time_index(cal[cal <= d]).loc[d] != fwd.loc[d] for d in cal[[5, 40, 80]])  # MUTANT-CAUGHT


def test_shuffled_time_index_same_values_deterministic_and_breaks_order():
    ti = D.time_index(pd.bdate_range("2016-01-01", periods=300))
    s = D.shuffled(ti)
    assert sorted(s.to_numpy()) == sorted(ti.to_numpy()) and not np.array_equal(s.to_numpy(), ti.to_numpy()) and s.index.equals(ti.index)
    assert np.array_equal(s.to_numpy(), D.shuffled(ti).to_numpy()) and not np.array_equal(s.to_numpy(), D.shuffled(ti, 8).to_numpy())
    assert abs(np.corrcoef(s.to_numpy(), ti.to_numpy())[0, 1]) < 0.2  # привязка ко времени разрушена (у настоящего индекса — 1)


def test_block_known_answers():
    idx = pd.bdate_range("2015-01-01", periods=120)
    rvi = pd.Series(20 * np.exp(0.01 * np.arange(120)), index=idx)
    a = 0.02
    c = pd.Series(1000 * np.exp(0.002 * np.arange(120)), index=idx)
    im = pd.DataFrame({"close": c, "high": c * np.exp(a / 2), "low": c * np.exp(-a / 2)})  # ln(H/L) = a каждый день
    kr = pd.Series(7.5, index=idx)
    kr.iloc[70:] = 8.0
    b = blk(rvi, im, kr, idx)
    assert np.allclose(b["mk_lnrvi"], np.log(20) + 0.01 * np.arange(120))
    assert b["mk_d5_lnrvi"].iloc[:5].isna().all() and np.allclose(b["mk_d5_lnrvi"].iloc[5:], 0.05) and np.allclose(b["mk_d22_lnrvi"].iloc[22:], 0.22)
    sd = np.log(a / np.sqrt(4 * np.log(2)) + 1e-10)  # оценка Паркинсона при постоянном ln(H/L) = a
    assert np.allclose(b["mk_rvp1"], sd) and np.allclose(b["mk_rvp5"].iloc[4:], sd) and b["mk_rvp5"].iloc[:4].isna().all() and b["mk_rvp22"].iloc[:21].isna().all() and np.allclose(b["mk_rvp22"].iloc[21:], sd)
    assert np.allclose(b["mk_ret22"].iloc[22:], 0.002 * 22) and b["mk_ret22"].iloc[:22].isna().all()
    assert (b["mk_kr"].iloc[:70] == 7.5).all() and (b["mk_kr"].iloc[70:] == 8.0).all() and b["mk_dkr66"].iloc[:66].isna().all() and np.isclose(b["mk_dkr66"].iloc[70], 0.5) and np.isclose(b["mk_dkr66"].iloc[66], 0.0)
    assert list(b.columns) == list(D.BLOCK) and len(D.BLOCK) == 9


def test_block_key_rate_is_level_in_force_on_weekend_calendar_day():
    idx = pd.bdate_range("2015-01-01", periods=80)
    cal = idx.insert(10, pd.Timestamp("2015-01-17"))  # суббота — рабочий день биржи, строки таблицы нет: действует пятничная ставка
    kr = pd.Series(np.arange(80, dtype=float), index=idx)
    rvi, im, _ = inputs(80)
    b = blk(rvi, im, kr, cal)
    sat = pd.Timestamp("2015-01-17")
    assert b.loc[sat, "mk_kr"] == kr.loc[:sat].iloc[-1] and not np.isnan(b.loc[sat, "mk_kr"])


def test_block_pit_truncation_and_mutants_caught():
    rvi, im, kr = inputs()
    dates = list(rvi.index[[30, 70, 130, 200, 260, 299, 350, 399]])
    assert not leaks(blk, rvi, im, kr, dates)  # настоящий код: значение на d не зависит от рядов после d

    def fwd5(rv, i, k, cal):
        b = blk(rv, i, k, cal)
        b["mk_d5_lnrvi"] = np.log(rv).shift(-5).reindex(cal) - np.log(rv).reindex(cal)
        return b
    mutants = {"окно вперёд": fwd5, "значение дня d+1": lambda rv, i, k, cal: blk(rv, i, k, cal).shift(-1),
               "ставка по строке d+1": lambda rv, i, k, cal: blk(rv, i, k.shift(-1), cal), "окно по всему ряду": lambda rv, i, k, cal: blk(rv, i, k, cal).assign(mk_lnrvi=np.log(rv).mean())}
    for name, fn in mutants.items():
        assert leaks(fn, rvi, im, kr, dates), name  # MUTANT-CAUGHT


def test_lagged_control_is_older_data_only():
    rvi, im, kr = inputs(500)
    cal = rvi.index
    b, c = blk(rvi, im, kr, cal), D.lagged(blk(rvi, im, kr, cal))
    assert c.iloc[:252].isna().all().all() and np.allclose(c.iloc[252:].to_numpy(), b.iloc[:-252].to_numpy(), equal_nan=True)
    assert not leaks(lambda rv, i, k, cl: D.lagged(blk(rv, i, k, cl)), rvi, im, kr, list(cal[[260, 300, 400, 499]]))  # контроль — тоже PIT
    assert D.LAG == 252


def test_reader_predicate_stops_at_2021_and_before_2026_03_02(tmp_path, monkeypatch):
    rows = ["date,key_rate_percent"] + [f"{d.date()},7.5" for d in pd.bdate_range("2021-11-01", "2021-12-31")] + [f"{d.date()},9.0" for d in pd.bdate_range("2022-01-03", "2026-03-10")]
    (tmp_path / M.KR_FILE).write_text("\n".join(rows))
    monkeypatch.setattr(M.V, "EXT", tmp_path)
    s = M.read_keyrate()
    assert s.index.max() == pd.Timestamp("2021-12-31") and (s == 7.5).all()  # ничего после 2021 и ничего ≥ 2026-03-02 в память не попало


def test_cache_key_and_code_sha_depend_on_inputs_and_own_files(tmp_path, monkeypatch):
    k0 = S0.key_of("H22-80", "F3", 2020, 42, 3, "d", "m", "c")
    variants = [("H22-81", "F3", 2020, 42, 3, "d", "m", "c"), ("C80", "F3", 2020, 42, 3, "d", "m", "c"), ("H22-80", "MON", 2020, 42, 3, "d", "m", "c"), ("H22-80", "F3", 2021, 42, 3, "d", "m", "c"),
                ("H22-80", "F3", 2020, 43, 3, "d", "m", "c"), ("H22-80", "F3", 2020, 42, 4, "d", "m", "c"), ("H22-80", "F3", 2020, 42, 3, "d2", "m", "c"), ("H22-80", "F3", 2020, 42, 3, "d", "m2", "c"),
                ("H22-80", "F3", 2020, 42, 3, "d", "m", "c2")]
    assert len({k0, *[S0.key_of(*v) for v in variants]}) == 10  # подмена любого входа — промах кэша
    base = ST.code_sha()
    for f in ("define.py", "matrix.py", "store.py"):
        shutil.copy(ST.HERE / f, tmp_path / f)
    (tmp_path / "define.py").write_text((tmp_path / "define.py").read_text() + "\n# изменено\n")
    monkeypatch.setattr(ST, "HERE", tmp_path)
    assert ST.code_sha() != base  # MUTANT-CAUGHT: правка define.py меняет ключ кода


def test_jobs_total_unique_and_scheme_is_h22_60():
    j = ST.jobs()
    assert len(j) == ST.TOTAL == 870 and len(set(j)) == 870
    per = {st: sum(1 for x in j if x[0] == st) for st in ST.ORDER}
    assert per == {"H22-80": 270, "H22-81": 270, "C80": 30, "C81": 30, "H22-82": 270}
    assert {b for st, *_, b in j if st in D.CONTROLS} == {0} and {b for st, *_, b in j if st in D.STAGES} == set(range(9)) and {m for _, m, *_ in j} == {"F3", "MON"}
    assert ST.train.fit_one.__module__.endswith("lgbm_h22bag.train") and DB.FRAC == 0.02 and ST.FAST + ST.SLOW == ST.ORDER and ST.SLOW == ("H22-82",)


def test_store_run_resumes_atomic_and_matrix_change_misses(tmp_path, monkeypatch):
    calls = []

    def stub(member, pr, X, y, cols, Y, seed, b, cut=None):
        calls.append((member, Y, seed, b))
        return {"raw": np.full(5, float(b)), "meta": {"member": member, "year": Y, "seed": seed, "b": b, "wall_s": 0.1, "max_tp_fit": "2015-12-30", "max_date_test": "2017-12-29"}}

    pr = pd.DataFrame({"ticker": ["A"] * 3, "date": pd.to_datetime(["2016-01-04", "2016-01-05", "2016-01-06"]), "y": [1.0, 2.0, 3.0]})
    mk = lambda scale: ST.Mats("root", build=lambda root, st: (pr, np.full((3, 2), scale), np.zeros(3), ["a", "b"]))  # noqa: E731
    monkeypatch.setattr(ST.train, "fit_one", stub)
    monkeypatch.setattr(ST.panel, "data_sha", lambda root: "dsha")
    done, total, _ = ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-80",))
    assert (done, total) == (3, 3) and len(calls) == 3 and len(list(tmp_path.glob("H22-80.*.npy"))) == 3 and not list(tmp_path.glob("*.tmp"))
    ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-80",))
    assert len(calls) == 3  # готовое не пересчитывается
    ST.run("root", 0, 90, 1e9, tmp_path, mk(2.0), ("H22-80",))  # MUTANT-CAUGHT: другая матрица — другой ключ, обучение заново
    assert len(calls) == 6
    ST.run("root", 0, 30, 1e9, tmp_path, mk(1.0), ("C80",))  # контроль: только b = 0 — 1 задание у процесса 0 из 30
    assert len(calls) == 7 and calls[-1][3] == 0
    m = {"member": "F3", "year": 2017, "seed": 42, "b": 0}
    key = S0.key_of("H22-80", "F3", 2017, 42, 0, "dsha", mk(1.0).get("H22-80")[4], ST.code_sha())
    with pytest.raises(FileExistsError):
        S0.save("H22-80", {"raw": np.zeros(2), "meta": {**m, "wall_s": 1}}, key, {}, tmp_path)


def test_control_check_halves_and_sign():
    assert SC.ctrl_ok(2.0, 0.9) == "да" and SC.ctrl_ok(2.0, 1.0) == "нет" and SC.ctrl_ok(2.0, 1.5) == "нет"  # ровно половина — не проходит
    assert SC.ctrl_ok(0.0, -1.0).startswith("не применимо") and SC.ctrl_ok(-3.0, -5.0).startswith("не применимо")  # эффект ступени ≤ 0 — контроль не нужен
    assert SC.ctrl_ok(2.0, -9.0) == "да"
    assert SC.ctrl_ok(2.0, 1.1) != SC.ctrl_ok(2.0, 0.9)  # MUTANT-CAUGHT: порог ≠ ½


def test_rule_e_strict_and_soft_readings_differ():
    m = {"gain_pct": 2.0, "years_better": 4, "worst_year_pct": -1.0, "tickers_better": 12, "dm_nw_p1": 0.03, "seeds_all_better": True}
    r = SC0.rule(m, 0.020, 0.0103, 0.5)  # размах 0,020: мягкая читка (< 0,0315) да, строгая (< 0,0103) нет
    assert not r["е"] and SC.rule_soft({"range": 0.020}) and not SC.rule_soft({"range": 0.0316}) and SC.SOFT == 0.0315
    assert SC0.rule(m, 0.0090, 0.0103, 0.5)["е"] and not SC0.rule(m, 0.0103, 0.0103, 0.5)["е"]


def test_cli_refuses_gate_full_unknown_and_multiple_modes():
    for bad in (["--gate", "--known"], ["--full"], ["--zzz"], ["--known", "--status", "--data-root", "R"], ["--status"], ["--fit", "--data-root", "R", "--stages", "x"], ["--fit", "--data-root", "R", "--worker", "3", "--workers", "3"]):
        assert CLI.parse(bad)[0] is None and CLI.main(bad) == 2
    ok = CLI.parse(["--fit", "--data-root", "R", "--worker", "1", "--workers", "3", "--stages", "fast", "--budget", "5"])
    assert ok[0] == "--fit" and ok[2:] == (1, 3, 300.0, "fast")


def test_gate_closure_of_lgbm_h22k_not_changed_by_clock_subpackage():
    assert not any("/clock/" in f for f in CL.files()) and CL.code_sha() == CLOSURE_SHA  # подпакет листа не входит в замыкание ворот № 4


def test_cards_registry_matches():
    if not (known.DOC / "REGISTR.md").exists():
        pytest.skip("нет REGISTR.md")
    assert [b for b in known.cards_bad() if "старше регистрации" not in b] == []


@need_data
def test_real_stage_matrices_shapes_columns_rows_and_pit():
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_h22s import matrix as M0
    pr63, X63, y63, c63 = M0.build(R, "H22-63")
    mats = {st: M.build(R, st) for st in D.ALL}
    assert {st: len(m[3]) for st, m in mats.items()} == {"H22-80": 24, "H22-81": 33, "H22-82": 235, "C80": 24, "C81": 33}
    for st, (pr, X, y, cols) in mats.items():
        assert np.isfinite(X).all() and pr["tp"].max() <= pd.Timestamp("2021-12-31") and pr["date"].max() <= pd.Timestamp("2021-12-31") and M.rows_sha(pr) == M0.rows_sha(pr63) and np.array_equal(y, y63)
        if st != "H22-82":
            assert cols[:23] == c63 and np.array_equal(X[:, :23], X63)  # 23 собственных — побитно H22-63
    pr0, X0, _, c0 = panel.build_matrix(R)
    assert mats["H22-82"][3][:234] == c0 and np.array_equal(mats["H22-82"][1][:, :234], X0)  # действующие 234 — побитно
    ti, ti_c = mats["H22-80"][1][:, 23], mats["C80"][1][:, 23]
    assert np.array_equal(mats["H22-81"][1][:, 23], ti) and np.array_equal(mats["H22-82"][1][:, 234], ti) and ti.max() <= 1908 and ti.min() == 0
    assert set(np.unique(ti_c)) <= set(range(1909)) and ti_c.max() > ti.max() and abs(np.corrcoef(ti, ti_c)[0, 1]) < 0.2  # перемешан по датам панели: значения те же (0…1908), связь с временем разрушена
    order = np.argsort(mats["H22-80"][0]["date"].to_numpy(), kind="stable")
    assert (np.diff(ti[order]) >= 0).all()  # индекс времени не убывает с датой (номер сессии)


@need_data
def test_real_block_pit_and_control_is_year_old_block():
    from models_v2.gl3v.lgbm_h22n import panel
    rvi, im, kr = M.inputs()
    assert max(rvi.index.max(), im.index.max(), kr.index.max()) <= pd.Timestamp("2021-12-31")  # предикат чтения: ничего позже 2021
    cal = pd.DatetimeIndex(np.sort(panel.build_panel(R).date.unique()))
    full = D.block(rvi, im, kr, cal)
    assert not full.isna().any().any()  # покрытие блока на панели dev: 100 %
    pick = list(cal[np.random.default_rng(1).choice(np.arange(60, len(cal)), 40, replace=False)])
    assert all(np.allclose(D.block(rvi.loc[:d], im.loc[:d], kr.loc[:d], cal[cal <= d]).loc[d].to_numpy(), full.loc[d].to_numpy()) for d in pick)  # 40 дат: значение на d не зависит от рядов после d
    lag = M.new_columns("C81", cal, (rvi, im, kr))
    assert np.allclose(lag[list(D.BLOCK)].iloc[252:].to_numpy(), full.iloc[:-252].to_numpy()) and lag[list(D.BLOCK)].iloc[:252].isna().all().all()
