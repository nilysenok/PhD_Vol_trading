"""Тесты листа В18-STAC (H22-61…63). Синтетика — всегда; проверки на настоящих рядах dev — с skipif, если корня данных нет. Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`).
«Окно с будущим» ловится тестом усечения: значение признака на дне d не меняется, если ряд после d отрезан. В сеть тесты не ходят; окно после 2021 не читается.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22s import define as D, known, matrix as M, score as SC, store as ST

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
need_data = pytest.mark.skipif(not (R / "data/regen/features_pit_v3.parquet").exists(), reason="нет корня данных")
AUDIT = Path(__file__).resolve().parents[1] / "docs/plany/lgbm/proverka/PRIZN/PRIZNAKI_234.csv"


def series(n=400, seed=0, base=100.0):
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(base * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n))), index=idx)


def test_classification_complete_and_counts():
    ext = D.ext_cols()
    assert len(ext) == 211
    cnt = pd.Series([D.classify(c)[0] for c in ext]).value_counts().to_dict()
    assert cnt == {"S": 140, "D": 44, "L": 19, "R": 8}
    assert sum(D.flagged(c) for c in ext) == 16 and sum(D.excluded(c) for c in ext) == 12
    with pytest.raises(ValueError):
        D.classify("совсем_новый_столбец")
    assert D.classify("close_RVI")[0] == "S" and D.classify("close_RGBI")[0] == "L" and D.classify("wti")[0] == "R" and D.classify("yahoo_brent_ma5")[0] == "D"
    assert D.classify("fed_rate_diff22")[0] == "S" and D.classify("cpi_ru_lag1")[0] == "D" and D.classify("yahoo_vix_ma22")[0] == "S"


@pytest.mark.skipif(not AUDIT.exists(), reason="нет таблицы аудита")
def test_flagged_set_equals_audit_table():
    a = pd.read_csv(AUDIT)
    audit = set(a[(a["вердикт"] == "заглядывает") & a["группа"].str.startswith("индексы")]["признак"])
    assert audit == {c for c in D.ext_cols() if D.flagged(c)}
    eem_m2 = set(a[(a["вердикт"] == "заглядывает") & a["группа"].str.startswith("Yahoo")]["признак"]) | set(a[a["вердикт"] == "неясно"]["признак"])
    assert eem_m2 == {c for c in D.ext_cols() if D.excluded(c)}


def test_plan_counts_names_and_exclusions():
    cols = data.feature_cols()
    n = {s: D.plan(s, cols) for s in ("ID", *D.STAGES)}
    assert [len(n[s]) for s in ("ID", *D.STAGES)] == [234, 271, 256, 23]
    for s, p in n.items():
        assert len({o.name for o in p}) == len(p)  # имена выходных столбцов уникальны
    assert {o.name for o in n["H22-63"]} == set(data.OWN_FEATURES)
    names61, names62 = {o.name for o in n["H22-61"]}, {o.name for o in n["H22-62"]}
    assert "close_MOEXTL" not in names61 and "close_MOEXTL__dev252" in names61 and "yahoo_brent_ma5" not in names61 and "rv_RVI" in names61
    assert not any(c.startswith(("eem", "yahoo_eem_", "m2_ru")) for c in names62) and "rv_RVI" not in names62 and "rv_CNYRUB_TOM" not in names62
    assert "close_RVI__s1" in names62 and "close_CNYRUB_TOM__s1__d5" in names62 and "idx_RVI_rv_annualized_lag1" in names62 and "idx_RVI_rv_annualized_ret1" not in names62
    assert [o.name for o in n["H22-61"] if o.name in data.OWN_FEATURES] == [c for c in cols if c in data.OWN_FEATURES]


def test_level_feature_known_answers_and_nonpositive():
    idx = pd.bdate_range("2015-01-01", periods=300)
    x = pd.Series(100 * np.exp(0.01 * np.arange(300)), index=idx)
    for f, k in (("d5", 5), ("d22", 22), ("d66", 66)):
        v = D.level_feature(x, "L", f)
        assert v.iloc[:k].isna().all() and np.allclose(v.iloc[k:], 0.01 * k)
    dev = D.level_feature(x, "L", "dev252")
    assert dev.iloc[:21].isna().all() and np.isclose(dev.iloc[299], 0.01 * (251 / 2))  # u − среднее последних 252 значений
    lin = pd.Series(2.0 + 0.5 * np.arange(300), index=idx)
    assert np.allclose(D.level_feature(lin, "R", "d5").iloc[5:], 2.5)
    neg = pd.Series([1.0, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0], index=pd.bdate_range("2020-01-01", periods=7))
    v = D.level_feature(neg, "L", "d5")
    assert np.isfinite(v.dropna()).all() and v.isna().iloc[[0, 1, 2, 3, 4, 6]].all() and np.isclose(v.iloc[5], np.log(6.0))  # ln неположительного — NaN, не −inf
    assert np.isfinite(D.level_feature(neg, "R", "d5").dropna()).all()  # у ставки отрицательное значение допустимо


def leaks(fn, x: pd.Series, dates) -> bool:
    """Признак на дне d зависит от ряда после d: значение на ряде, усечённом по d, отличается от значения на полном."""
    full = fn(x)
    return any(not np.isclose(fn(x.loc[:d]).loc[d], full.loc[d], equal_nan=True) for d in dates)


def test_pit_truncation_all_kinds_and_mutants_caught():
    x = series()
    dates = list(x.index[[30, 70, 130, 200, 260, 299, 350, 399]])
    for kind in ("L", "R"):
        for feat in D.FEATS:
            for sh in (0, 1):
                assert not leaks(lambda s: D.derive(s, D.Out("t", "t", kind, sh, feat)), x, dates), (kind, feat, sh)
    mutants = {"окно вперёд": lambda s: np.log(s).shift(-5) - np.log(s), "центрированное окно": lambda s: np.log(s) - np.log(s).rolling(252, min_periods=22, center=True).mean(),
               "среднее по всему ряду": lambda s: np.log(s) - np.log(s).mean(), "сдвиг вперёд на 1": lambda s: s.shift(-1)}
    for name, fn in mutants.items():
        assert leaks(fn, x, dates), name  # MUTANT-CAUGHT


def test_mutant_in_module_code_is_caught_by_truncation_test(monkeypatch):
    x = series()
    dates = list(x.index[[30, 100, 200, 300]])
    fwd = lambda x_, kind, feat: np.log(x_) - np.log(x_).shift(-int(feat[1:] if feat != "dev252" else 5))  # noqa: E731  MUTANT: приращение «вперёд»
    monkeypatch.setattr(D, "level_feature", fwd)
    assert leaks(lambda s: D.derive(s, D.Out("t", "t", "L", 0, "d22")), x, dates)  # MUTANT-CAUGHT: подмена кода модуля
    monkeypatch.setattr(D, "level_feature", lambda x_, kind, feat: np.log(x_) - np.log(x_).rolling(252, min_periods=22, center=True).mean())
    assert leaks(lambda s: D.derive(s, D.Out("t", "t", "L", 0, "dev252")), x, dates)  # MUTANT-CAUGHT: центрированное окно


def test_shift_is_previous_session_and_clean_rule():
    x = series(60)
    v = D.derive(x, D.Out("c__s1", "c", "S", 1, "raw"))
    assert np.array_equal(v.iloc[1:].to_numpy(), x.iloc[:-1].to_numpy()) and np.isnan(v.iloc[0])
    lv = D.derive(x, D.Out("c__s1__d5", "c", "L", 1, "d5"))
    assert np.allclose(lv.iloc[6:].to_numpy(), D.level_feature(x, "L", "d5").iloc[5:-1].to_numpy())  # преобразование от ряда на 1 сессию раньше
    assert D.dup_of_lag1("rv_RVI") and not D.dup_of_lag1("close_RVI")


def synth_panel(same=True):
    dates = pd.bdate_range("2016-01-01", periods=300)
    base = series(300, base=50.0).to_numpy()
    rows = []
    for k, t in enumerate(("AFLT", "SBER")):
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "rv": 0.01 + 0.001 * k, "close_IMOEX": base * (1 if same or k == 0 else 1.1)}))
    return pd.concat(rows, ignore_index=True)


def test_apply_plan_date_level_mapping_and_inconsistent_dates_refused():
    p = synth_panel()
    outs = [D.Out("rv", "rv", "own", 0, "raw")] + [D.Out(f"close_IMOEX__{f}", "close_IMOEX", "L", 0, f) for f in D.FEATS]
    q = M.apply_plan(p, outs)
    dl = p[p["ticker"] == "AFLT"].set_index("date")["close_IMOEX"]
    for f in D.FEATS:  # значение строки = значение ряда даты, одно у обеих бумаг
        got = q[q["ticker"] == "SBER"].set_index("date")[f"close_IMOEX__{f}"]
        assert np.allclose(got.to_numpy(), D.level_feature(dl, "L", f).to_numpy(), equal_nan=True)
    with pytest.raises(SystemExit):  # MUTANT-CAUGHT: у бумаг одной даты разные значения внешнего ряда
        M.apply_plan(synth_panel(same=False), outs)


def test_jobs_total_unique_and_scheme_is_h22_60():
    j = ST.jobs()
    assert len(j) == ST.TOTAL == 810 and len(set(j)) == 810
    assert {b for *_, b in j} == set(range(9)) and {st for st, *_ in j} == set(D.STAGES) and {m for _, m, *_ in j} == {"F3", "MON"}
    assert ST.train.fit_one.__module__.endswith("lgbm_h22bag.train") and DB.FRAC == 0.02 and DB.gen_seed(8, 44) == 8044 and len(D.BS) == 9


def test_cache_key_depends_on_every_input():
    k0 = ST.key_of("H22-61", "F3", 2020, 42, 3, "d", "m", "c")
    assert k0 == ST.key_of("H22-61", "F3", 2020, 42, 3, "d", "m", "c")
    variants = [("H22-62", "F3", 2020, 42, 3, "d", "m", "c"), ("H22-61", "MON", 2020, 42, 3, "d", "m", "c"), ("H22-61", "F3", 2021, 42, 3, "d", "m", "c"), ("H22-61", "F3", 2020, 43, 3, "d", "m", "c"),
                ("H22-61", "F3", 2020, 42, 4, "d", "m", "c"), ("H22-61", "F3", 2020, 42, 3, "d2", "m", "c"), ("H22-61", "F3", 2020, 42, 3, "d", "m2", "c"), ("H22-61", "F3", 2020, 42, 3, "d", "m", "c2")]
    assert len({k0, *[ST.key_of(*v) for v in variants]}) == 9  # подмена любого входа — промах кэша
    assert M.matrix_sha(np.ones((3, 2)), np.ones(3), ["a", "b"]) != M.matrix_sha(np.ones((3, 2)), np.ones(3), ["a", "c"])
    x2 = np.ones((3, 2))
    x2[1, 1] = 1.0000001
    assert M.matrix_sha(np.ones((3, 2)), np.ones(3), ["a", "b"]) != M.matrix_sha(x2, np.ones(3), ["a", "b"])


def test_store_run_resumes_atomic_no_overwrite_and_matrix_change_misses(tmp_path, monkeypatch):
    calls = []

    def stub(member, pr, X, y, cols, Y, seed, b, cut=None):
        calls.append((member, Y, seed, b))
        return {"raw": np.full(5, float(b)), "meta": {"member": member, "year": Y, "seed": seed, "b": b, "wall_s": 0.1, "max_tp_fit": "2015-12-30", "max_date_test": "2017-12-29"}}

    pr = pd.DataFrame({"ticker": ["A"] * 3, "date": pd.to_datetime(["2016-01-04", "2016-01-05", "2016-01-06"]), "y": [1.0, 2.0, 3.0]})
    mk = lambda scale: ST.Mats("root", build=lambda root, st: (pr, np.full((3, 2), scale), np.zeros(3), ["a", "b"]))  # noqa: E731
    monkeypatch.setattr(ST.train, "fit_one", stub)
    monkeypatch.setattr(ST.panel, "data_sha", lambda root: "dsha")
    done, total, _ = ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-61",))  # 3 из 270 заданий ступени достаются процессу 0 из 90
    assert (done, total) == (3, 3) and len(calls) == 3 and len(list(tmp_path.glob("*.npy"))) == 3 and not list(tmp_path.glob("*.tmp"))
    ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-61",))
    assert len(calls) == 3  # готовое не пересчитывается
    ST.run("root", 0, 90, 1e9, tmp_path, mk(2.0), ("H22-61",))  # MUTANT-CAUGHT: другая матрица — другой ключ, обучение заново
    assert len(calls) == 6 and len(list(tmp_path.glob("*.npy"))) == 6
    m = {"member": "F3", "year": 2017, "seed": 42, "b": 0}
    key = ST.key_of("H22-61", "F3", 2017, 42, 0, "dsha", mk(1.0).get("H22-61")[4], ST.code_sha())
    with pytest.raises(FileExistsError):
        ST.save("H22-61", {"raw": np.zeros(2), "meta": {**m, "wall_s": 1}}, key, {}, tmp_path)


def mm(**k):
    base = {"gain_pct": 2.0, "years_better": 4, "worst_year_pct": -1.0, "tickers_better": 12, "dm_nw_p1": 0.03, "seeds_all_better": True}
    return {**base, **k}


def test_rule_a_to_zh_each_condition_flips_and_e_is_strict():
    ok = SC.rule(mm(), 0.010, 0.012, 0.5)
    assert all(ok.values())
    flips = {"а": mm(gain_pct=0.99), "б": mm(years_better=2), "в": mm(tickers_better=9), "г": mm(dm_nw_p1=0.10), "д": mm(seeds_all_better=False)}
    for k, m in flips.items():
        r = SC.rule(m, 0.010, 0.012, 0.5)
        assert not r[k] and sum(r.values()) == 6, k
    assert not SC.rule(mm(worst_year_pct=-5.01), 0.010, 0.012, 0.5)["б"]
    assert not SC.rule(mm(), 0.012, 0.012, 0.5)["е"] and not SC.rule(mm(), 0.010, 0.012, -0.0)["ж"] and not SC.rule(mm(), 0.010, 0.012, -0.3)["ж"]
    assert not SC.rule(mm(), 0.020, 0.015, 0.5)["е"]  # равное с равным: BAG на b = 1…8 уже 0,015 — размах 0,020 не проходит
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: сравнение только с 0,0315 пропустило бы такую ступень
        assert not (0.020 < SC.RANGE_BAG16)
    assert SC.rule(mm(), 0.0300, 0.0320, 0.5)["е"] and not SC.rule(mm(), 0.0320, 0.0400, 0.5)["е"]


def test_cards_registry_and_classification_file_match():
    if not (known.DOC / "REGISTR.md").exists():
        pytest.skip("нет REGISTR.md")
    assert known.classify(True) == 0
    bad = [b for b in known.cards_bad() if "старше регистрации" not in b]
    assert bad == []


@need_data
def test_real_matrix_identity_and_truncation_on_real_series():
    from models_v2.gl3v.lgbm_h22n import panel
    pr, X, y, cols = M.build(R, "ID")
    pr0, X0, y0, c0 = panel.build_matrix(R)
    assert cols == c0 and np.array_equal(X, X0) and np.array_equal(y, y0)  # известный ответ: тождество
    p = panel.build_panel(R)
    lev = [c for c in D.ext_cols() if D.classify(c)[0] in ("L", "R")]
    dl = M.date_level(p, lev)
    pick = list(dl.index[np.random.default_rng(1).choice(np.arange(300, len(dl)), 40, replace=False)])
    for c in lev:
        kind = D.classify(c)[0]
        for f in D.FEATS:
            o = D.Out("t", c, kind, 0, f)
            assert not leaks(lambda s: D.derive(s, o), dl[c], pick), (c, f)  # реальные ряды: значение на d не зависит от ряда после d


@need_data
def test_real_stage_matrices_shapes_rows_and_finite():
    pr0 = None
    for st, n in zip(D.STAGES, (271, 256, 23)):
        pr, X, y, cols = M.build(R, st)
        assert X.shape[1] == n and len(cols) == n and np.isfinite(X).all() and pr["tp"].max() <= pd.Timestamp("2021-12-31") and pr["date"].max() <= pd.Timestamp("2021-12-31")
        pr0 = pr if pr0 is None else pr0
        assert M.rows_sha(pr) == M.rows_sha(pr0)  # строки пар одни и те же у всех ступеней


@need_data
def test_real_clean_shift_equals_previous_session_value():
    from models_v2.gl3v.lgbm_h22n import panel
    p = panel.build_panel(R)
    outs = [o for o in D.plan("H22-62", data.feature_names("diss")) if o.name in ("close_RVI__s1", "close_CNYRUB_TOM__s1__d5")]
    q = M.apply_plan(p, outs)
    dl = M.date_level(p, ["close_RVI", "close_CNYRUB_TOM"])
    a = q.groupby("date")["close_RVI__s1"].first()
    assert np.allclose(a.to_numpy()[1:], dl["close_RVI"].to_numpy()[:-1], equal_nan=True) and np.isnan(a.iloc[0])
    b = q.groupby("date")["close_CNYRUB_TOM__s1__d5"].first()
    assert np.allclose(b.to_numpy(), D.level_feature(dl["close_CNYRUB_TOM"].shift(1), "L", "d5").to_numpy(), equal_nan=True)
