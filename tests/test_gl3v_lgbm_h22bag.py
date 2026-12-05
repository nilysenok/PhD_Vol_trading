"""Тесты листа В17-BAG (H22-60). Синтетика — всегда; проверки настоящих рядов dev (`data/regen/gl3v_lgbm/h22bag/`) — с skipif, если файлов нет. Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`).
Условие (4) правила приёма П10 — `test_mutant_leak_*`: строка с t⁺ после 31.12.(Y−2) в обучающем наборе, тест за пределами dev и пересечение обучения с тестом ловятся до обучения. В сеть тесты не ходят.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22bag import define as DF, known, score as SC, store, train
from models_v2.gl3v.lgbm_irao import probe as P

OUT = Path(__file__).resolve().parents[1] / "data/regen/gl3v_lgbm/h22bag"
need_art = pytest.mark.skipif(not list(OUT.glob("*.json")), reason="нет рядов листа")


def synth(n_tick=3, start="2014-01-01", end="2018-12-31", seed=0):
    days = pd.bdate_range(start, end)
    pr = pd.DataFrame({"ticker": np.repeat([f"T{i}" for i in range(n_tick)], len(days)), "date": np.tile(days, n_tick)})
    pr["tp"] = pr["date"] + pd.offsets.BDay(22)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(pr), 5))
    y = 0.7 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(0, 0.4, len(pr))
    pr["y"] = np.exp(y)
    return pr, X, y, ["rv", "x1", "x2", "x3", "x4"]


def test_jobs_total_and_unique():
    j = store.jobs()
    assert len(j) == store.TOTAL == 480 and len(set(j)) == 480
    assert {m for m, *_ in j} == {"F3", "MON"} and {b for *_, b in j} == set(range(1, 17))


def test_drop_rows_blocks_by_date_fraction_and_determinism():
    pr, *_ = synth()
    fit = np.arange(len(pr))
    dates = pr["date"].to_numpy("datetime64[ns]")
    d1 = DF.drop_rows(dates, fit, 1, 42)
    nd = len(np.unique(dates))
    assert np.array_equal(d1, DF.drop_rows(dates, fit, 1, 42)) and set(d1) <= set(fit)
    dropped_dates = np.unique(dates[d1])
    assert len(dropped_dates) == int(np.floor(0.02 * nd + 0.5))
    assert np.isin(dates, dropped_dates)[fit].sum() == len(d1)  # блок: выброшены ВСЕ строки выбранных дат
    assert abs(len(d1) / len(fit) - 0.02) < 0.004
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: случайные строки вместо блоков дат
        bad = np.random.default_rng(1042).choice(fit, len(d1), replace=False)
        assert np.isin(dates, np.unique(dates[bad]))[fit].sum() == len(bad)


def test_drop_rows_generator_seed_is_1000b_plus_seed():
    pr, *_ = synth()
    fit, dates = np.arange(len(pr)), pr["date"].to_numpy("datetime64[ns]")
    a, b = DF.drop_rows(dates, fit, 1, 43), DF.drop_rows(dates, fit, 2, 42)
    assert not np.array_equal(a, b)  # при зерне b + seed они бы совпали
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: зерно b + seed
        rng = lambda b_, s_: np.random.default_rng(b_ + s_)  # noqa: E731
        u = np.unique(dates)
        assert not np.array_equal(rng(1, 43).choice(len(u), 5, replace=False), rng(2, 42).choice(len(u), 5, replace=False))
    assert DF.gen_seed(3, 44) == 3044
    assert len({tuple(DF.drop_rows(dates, fit, k, 42)) for k in range(1, 17)}) == 16  # 16 разных наборов


def test_drop_rows_depends_only_on_fit_dates():
    pr, *_ = synth()
    dates = pr["date"].to_numpy("datetime64[ns]")
    fit = np.where(pr["tp"] <= "2015-12-31")[0]
    d = DF.drop_rows(dates, fit, 5, 43)
    assert (pr["tp"].to_numpy()[d] <= np.datetime64("2015-12-31")).all()  # выброшено только из обучающей части
    assert np.array_equal(d, DF.drop_rows(dates, fit, 5, 43))


def test_mutant_leak_check_use_catches_future_pair_and_test_outside_dev():
    pr, *_ = synth()
    Y = 2017
    fit, _, test = P.split(pr, Y)
    DF.check_use(pr, fit, test, Y)  # эталон проходит
    leak = np.where((pr["date"].dt.year == Y - 1) & (pr["tp"] > pd.Timestamp(Y - 2, 12, 31)))[0][:1]
    with pytest.raises(ValueError, match="после 31.12"):  # MUTANT-CAUGHT: пара, закрытая после d (t⁺ в году Y−1)
        DF.check_use(pr, np.append(fit, leak), test, Y)
    with pytest.raises(ValueError, match="пересекается"):  # MUTANT-CAUGHT: тестовая строка в обучении
        old_tp = pr.assign(tp=pr["tp"].where(pr.index != test[0], pd.Timestamp(Y - 3, 1, 1)))  # у строки теста «старая» t⁺ — обходит проверку границы, но не пересечения
        DF.check_use(old_tp, np.append(fit, test[:1]), test, Y)
    pr2 = pr.assign(tp=pr["tp"] + timedelta(days=1500))
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: окно после 2021
        DF.check_use(pr2, fit, test, Y)


def test_fit_one_refuses_leaky_split_before_training(monkeypatch):
    pr, X, y, cols = synth()
    Y = 2017
    fit, es, test = P.split(pr, Y)
    leak = np.where((pr["date"].dt.year == Y - 1) & (pr["tp"] > pd.Timestamp(Y - 2, 12, 31)))[0][:5]
    monkeypatch.setattr(P, "split", lambda pr_, Y_: (np.append(fit, leak), es, test))
    with pytest.raises(ValueError, match="после 31.12"):  # MUTANT-CAUGHT: утечка в обучающем наборе — отказ до обучения
        train.fit_one("F3", pr, X, y, cols, Y, 42, 1)


def test_fit_one_synthetic_drop_and_reproducibility():
    pr, X, y, cols = synth()
    Y = 2017
    a0 = train.fit_one("F3", pr, X, y, cols, Y, 42, 0)
    a1 = train.fit_one("F3", pr, X, y, cols, Y, 42, 1)
    a1b = train.fit_one("F3", pr, X, y, cols, Y, 42, 1)
    m1 = train.fit_one("MON", pr, X, y, cols, Y, 42, 1)
    assert a0["meta"]["n_drop"] == 0 and a1["meta"]["n_drop"] > 0 and a1["meta"]["n_use"] == a1["meta"]["n_fit_split"] - a1["meta"]["n_drop"]
    assert np.array_equal(a1["raw"], a1b["raw"])  # детерминизм
    assert not np.array_equal(a0["raw"], a1["raw"]) and a0["raw"].shape == a1["raw"].shape == (a1["meta"]["n_test"],)
    assert m1["meta"]["member"] == "MON" and m1["meta"]["max_tp_fit"] <= f"{Y - 2}-12-31" and m1["meta"]["max_date_test"] <= f"{Y}-12-31"
    with pytest.raises(ValueError):
        train.fit_one("F3", pr, X, y, cols, Y, 42, 17)  # b вне определения
    with pytest.raises(ValueError):
        train.fit_one("XYZ", pr, X, y, cols, Y, 42, 1)


def test_save_have_atomic_and_no_overwrite(tmp_path):
    res = {"raw": np.arange(5.0), "meta": {"member": "F3", "year": 2017, "seed": 42, "b": 1}}
    k = store.key_of("F3", 2017, 42, 1, "d" * 8, "c" * 8)
    assert not store.have("F3", 2017, 42, 1, k, tmp_path)
    store.save(res, k, "d" * 8, "c" * 8, tmp_path)
    assert store.have("F3", 2017, 42, 1, k, tmp_path) and not list(tmp_path.glob("*.tmp"))
    assert json.loads(store.path_of("F3", 2017, 42, 1, k, "json", tmp_path).read_text())["key"] == k
    with pytest.raises(FileExistsError):
        store.save(res, k, "d" * 8, "c" * 8, tmp_path)


def test_cache_key_changes_with_every_input():
    k = store.key_of("F3", 2017, 42, 1, "D", "C")
    others = [store.key_of("MON", 2017, 42, 1, "D", "C"), store.key_of("F3", 2018, 42, 1, "D", "C"), store.key_of("F3", 2017, 43, 1, "D", "C"), store.key_of("F3", 2017, 42, 2, "D", "C"),
              store.key_of("F3", 2017, 42, 1, "D2", "C"), store.key_of("F3", 2017, 42, 1, "D", "C2")]
    assert len({k, *others}) == 7  # подмена любого входа при том же ключе — промах кэша


def test_member_series_is_geometric_mean_of_models_and_seeds():
    keys = SimpleNamespace(pos=np.array([0, 1, 2]), years=(2017,))
    cache = {("F3", s, b): np.array([1.0, 2.0, 4.0]) * (2.0 ** (b - 1)) * (1.0 + s / 100.0) for s in DF.SEEDS for b in (1, 2)}
    f, per = SC.member_series(None, keys, cache, "F3", [1, 2])
    exp = np.exp(np.mean([np.log(cache[("F3", s, b)]) for s in DF.SEEDS for b in (1, 2)], axis=0))
    assert np.allclose(f, exp, rtol=1e-12) and set(per) == set(DF.SEEDS)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: арифметическое среднее вместо среднего ln
        assert np.allclose(np.mean([cache[("F3", s, b)] for s in DF.SEEDS for b in (1, 2)], axis=0), exp, rtol=1e-9)
    one, _ = SC.member_series(None, keys, cache, "F3", [2])
    assert np.allclose(one, np.exp(np.mean([np.log(cache[("F3", s, 2)]) for s in DF.SEEDS], axis=0)), rtol=1e-12)  # B = 1 — одиночная модель


def test_p10_rule_boundaries_and_signs():
    ok = SC.p10(0.45, 0.46, 0.450, 0.4544, -0.99)
    assert ok["1_не_хуже_медианы"] and ok["2_половины_≤1%"] and ok["3_без_2020_≥-1%"] and ok["разность_половин_%"] == pytest.approx(-100 * 0.0044 / 0.45)
    assert not SC.p10(0.47, 0.46, 0.45, 0.45, 0.0)["1_не_хуже_медианы"]  # BAG хуже медианы (QLIKE больше)
    assert not SC.p10(0.45, 0.46, 0.4546, 0.45, 0.0)["2_половины_≤1%"] and not SC.p10(0.45, 0.46, 0.45, 0.4546, 0.0)["2_половины_≤1%"]  # |·|: оба знака
    assert not SC.p10(0.45, 0.46, 0.45, 0.45, -1.01)["3_без_2020_≥-1%"] and SC.p10(0.45, 0.46, 0.45, 0.45, 5.0)["3_без_2020_≥-1%"]
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: перепутанный знак (BAG лучше медианы при большем QLIKE)
        assert SC.p10(0.47, 0.46, 0.45, 0.45, 0.0)["1_не_хуже_медианы"]


def test_cards_bad_detects_sha_and_stale_series(tmp_path):
    card = tmp_path / "card.md"
    card.write_text("x")
    import hashlib
    sha = hashlib.sha256(b"x").hexdigest()
    reg = tmp_path / "REGISTR.md"
    data = tmp_path / "data"
    data.mkdir()
    reg.write_text(f"REGISTERED_AT: 2026-12-05 12:00:00 MSK\n| H | `{card}` | {sha} | t |\n")
    assert known.cards_bad(tmp_path, data) == []
    card.write_text("y")  # MUTANT-CAUGHT: карточка изменена после регистрации
    assert known.cards_bad(tmp_path, data) != []
    card.write_text("x")
    old = data / "F3.y2017.s42.b01.k.json"
    old.write_text("{}")
    import os
    os.utime(old, (1.0, 1.0))  # MUTANT-CAUGHT: ряд старше регистрации
    assert known.cards_bad(tmp_path, data) != []


@need_art
def test_real_series_meta_pit_and_fraction():
    metas = [json.loads(p.read_text()) for p in OUT.glob("*.json")]
    assert metas
    for m in metas:
        assert m["max_tp_fit"] <= f"{m['year'] - 2}-12-31" and m["max_date_test"] <= f"{m['year']}-12-31" and m["max_date_test"] <= "2021-12-31"
        assert m["n_use"] == m["n_fit_split"] - m["n_drop"] and abs(m["frac_drop"] - 0.02) < 0.006
        assert m["n_trees"] > 0 and 1 <= m["b"] <= 16
