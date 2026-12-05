"""Тесты листа В15-H22T на синтетике (в сеть не ходят; реальные данные — только в одном тесте с skipif). Мутанты — подмена функции: инвариант обязан упасть (`MUTANT-CAUGHT`)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22t import karty_t, ocenka_t, rjady, shagi_t
from models_v2.gl3v.lgbm_h22t import reglam as rg
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c3 import fit as f3

TK = ("AAA", "BBB", "CCC")
LEVEL = {"AAA": 0.0, "BBB": 6.0, "CCC": 12.0}
COLS = ["rv", "x1", "x2", "x3", "x4", "x5"]


@pytest.fixture(autouse=True)
def small_noes(monkeypatch):
    """Общая модель в тестах — 12 деревьев (иначе 1471 дерево на синтетике долго); схема и разбиения — закрытые."""
    real = f3.noes_spec
    monkeypatch.setattr(f3, "noes_spec", lambda: {**real(), "ntrees": [12]})


def world(n_days: int = 1900, seed: int = 0) -> tuple:
    """Синтетическая панель: 3 бумаги, свой постоянный уровень ln RV, цель t⁺ = дата + 22 сессии, 6 признаков-шумов. (pr, X, y, cols, excl)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-06-02", periods=n_days)
    parts = []
    for t in TK:
        d = pd.DataFrame({"date": days[:-22], "tp": days[22:], "ticker": t})
        d["y"] = np.exp(LEVEL[t] + rng.normal(0, 0.1, len(d)))
        parts.append(d)
    pr = pd.concat(parts, ignore_index=True)
    pr = pr[pr["tp"] <= "2021-12-31"].sort_values(["ticker", "date"]).reset_index(drop=True)
    X = rng.normal(size=(len(pr), len(COLS)))
    return pr, X, np.log(pr["y"].to_numpy() + 1e-10), COLS, np.zeros(len(pr), bool)


def test_min_child_formula():
    assert [rg.min_child(n) for n in (10, 372, 400, 1382, 1341)] == [20, 20, 20, 70, 68]
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: округление вниз
        assert int(0.05 * 1382) == rg.min_child(1382)


def test_neighbor_alphabet():
    assert rg.neighbor({"B", "A", "C"}) == {"A": "B", "B": "C", "C": "A"}
    assert rg.neighbor({"X"}) == {"X": "X"}


def test_irao_pairs_file_and_sha(tmp_path):
    p = tmp_path / "pary.csv"
    p.write_text("бумага,дата_t,дата_цели,горизонт,причина,дефектный_день,k\nIRAO,2015-01-20,2015-01-21,1,a,2015-01-20,0\nIRAO,2015-01-20,2015-02-20,22,b,2015-01-20,0\nSBER,2015-01-21,2015-02-20,22,c,2015-01-20,1\n")
    d = rg.read_pairs(p, sha=None)  # только горизонт 22
    assert list(d["ticker"]) == ["IRAO", "SBER"]
    with pytest.raises(SystemExit):  # sha не совпал — строки не разбираются
        rg.read_pairs(p, sha="0" * 64)
    real = rg.PARY
    if real.exists():
        assert hashlib.sha256(real.read_bytes()).hexdigest() == rg.PARY_SHA and len(rg.read_pairs()) == rg.N_PAIRS == 23


def test_defect_mask_and_drop_only_fit():
    pr, X, y, cols, _ = world()
    pairs = pd.DataFrame({"ticker": ["BBB", "BBB", "AAA"], "date": pd.to_datetime(["2015-03-03", "2015-03-04", "2016-05-05"])})
    mask = rg.defect_mask(pr, pairs)
    assert int(mask.sum()) == 3 and set(pr.loc[mask, "ticker"]) == {"AAA", "BBB"}
    idx = np.arange(len(pr))
    assert len(rg.drop_defect(idx, mask)) == len(idx) - 3
    # модели: исключение только из обучения; блок остановки и тест не меняются
    base = shagi_t.ticker_step("H40", pr, X, y, cols, 2017, 42, np.zeros(len(pr), bool))["meta"]
    ex = shagi_t.ticker_step("H40", pr, X, y, cols, 2017, 42, mask)["meta"]
    b = {m["ticker"]: m for m in base["tickers"]}
    e = {m["ticker"]: m for m in ex["tickers"]}
    assert b["BBB"]["n_fit"] - e["BBB"]["n_fit"] == 2 and b["AAA"]["n_fit"] - e["AAA"]["n_fit"] == 0 and b["CCC"]["n_fit"] == e["CCC"]["n_fit"]
    assert all(b[t]["n_es"] == e[t]["n_es"] and b[t]["n_test"] == e[t]["n_test"] for t in TK)
    # исключённые строки лежат в обучающем наборе шага 2017 (иначе тест ничего не проверяет)
    assert mask[rg.split(pr, 2017, f3.noes_spec())[0]].sum() == 2


def test_defect_not_dropped_from_es_or_test_mutant(monkeypatch):
    pr, X, y, cols, _ = world()
    spec = f3.noes_spec()
    fit, es, test = rg.split(pr, 2018, spec)
    mask = np.zeros(len(pr), bool)
    mask[es[:5]] = True
    mask[test[:5]] = True
    assert len(rg.drop_defect(fit, mask)) == len(fit)  # fit не содержит строк es и test
    n_test = len(shagi_t.ticker_step("H40", pr, X, y, cols, 2018, 42, np.zeros(len(pr), bool))["test"])
    assert len(shagi_t.ticker_step("H40", pr, X, y, cols, 2018, 42, mask)["test"]) == n_test
    # MUTANT-CAUGHT: исключение применено и к тесту — число строк теста падает
    real = rg.split
    monkeypatch.setattr(rg, "split", lambda p, Y, s: (lambda f, e, t: (f, e, t[~mask[t]]))(*real(p, Y, s)))
    assert len(shagi_t.ticker_step("H40", pr, X, y, cols, 2018, 42, mask)["test"]) != n_test


def test_global_step_defect_and_known_kind():
    pr, X, y, cols, _ = world(n_days=1500)
    mask = np.zeros(len(pr), bool)
    fit = rg.split(pr, 2017, f3.noes_spec())[0]
    mask[fit[:4]] = True
    a = shagi_t.global_step("F3", pr, X, y, cols, 2017, 42, mask)["meta"]  # известный ответ: без исключения
    b = shagi_t.global_step("F3x", pr, X, y, cols, 2017, 42, mask)["meta"]
    assert a["n_fit"] - b["n_fit"] == 4 and b["n_defect_in_fit_split"] == 4 and a["n_defect_in_fit_split"] == 4
    c = shagi_t.global_step("MONx", pr, X, y, cols, 2017, 42, mask)
    assert np.isfinite(c["raw"]).all() and len(c["raw"]) == len(pr)


def test_own_ticker_only_and_pooling_mutant(monkeypatch):
    pr, X, y, cols, excl = world()
    r = shagi_t.ticker_step("H40", pr, X, y, cols, 2019, 42, excl)
    te = r["test"]
    lvl = te["ticker"].map(LEVEL).to_numpy()
    assert np.abs(np.log(te["f"].to_numpy()) - lvl).max() < 0.5  # модель бумаги знает уровень своей бумаги
    meta = {m["ticker"]: m for m in r["meta"]["tickers"]}
    fit = rg.drop_defect(rg.split(pr, 2019, f3.noes_spec())[0], excl)
    assert all(meta[t]["n_fit"] == int((pr["ticker"].to_numpy()[fit] == t).sum()) for t in TK)
    real = shagi_t._fit_one  # MUTANT-CAUGHT: обучение на пуле всех бумаг
    monkeypatch.setattr(shagi_t, "_fit_one", lambda p, X_, y_, f_t, e_t, init: real(p, X_, y_, fit, rg.split(pr, 2019, f3.noes_spec())[1], init))
    bad = shagi_t.ticker_step("H40", pr, X, y, cols, 2019, 42, excl)["test"]
    assert np.abs(np.log(bad["f"].to_numpy()) - bad["ticker"].map(LEVEL).to_numpy()).max() > 1.0


def test_alien_control_is_alphabetical_neighbor(monkeypatch):
    pr, X, y, cols, excl = world()
    te = shagi_t.ticker_step("H40", pr, X, y, cols, 2019, 42, excl)["test"]
    nb = rg.neighbor(TK)
    lvl = te["ticker"].map(lambda t: LEVEL[nb[t]]).to_numpy()
    assert np.abs(np.log(te["f_alien"].to_numpy()) - lvl).max() < 0.5  # ряд бумаги i — модель бумаги next(i)
    monkeypatch.setattr(rg, "neighbor", lambda t: {k: v for k, v in zip(sorted(t), sorted(t)[-1:] + sorted(t)[:-1])})  # MUTANT-CAUGHT: предыдущий вместо следующего
    bad = shagi_t.ticker_step("H40", pr, X, y, cols, 2019, 42, excl)["test"]
    assert np.abs(np.log(bad["f_alien"].to_numpy()) - bad["ticker"].map(lambda t: LEVEL[nb[t]]).to_numpy()).max() > 1.0


def test_pit_window_guard_and_leak_mutant(monkeypatch):
    pr, X, y, cols, excl = world()
    spec = f3.noes_spec()
    fit, es, test, _ = eng.make_split(pr, 2019, spec)
    rg.check_window(pr, fit, es, test, 2019)
    leak = np.concatenate([fit, es[:3]])  # в обучение попали пары года Y−1
    with pytest.raises(ValueError):
        rg.check_window(pr, leak, es, test, 2019)
    with pytest.raises(ValueError):  # блок остановки пересекается с обучением
        rg.check_window(pr, fit, np.concatenate([es, fit[:2]]), test, 2019)
    real = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda p, Y, s: (lambda f, e, t, r: (np.concatenate([f, e[:3]]), e, t, r))(*real(p, Y, s)))
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: год Y−1 в обучении шага
        shagi_t.ticker_step("H40", pr, X, y, cols, 2019, 42, excl)


def test_meta_windows_per_ticker():
    pr, X, y, cols, excl = world()
    for kind in ("H40", "H42"):
        m = shagi_t.ticker_step(kind, pr, X, y, cols, 2019, 42, excl)["meta"]
        assert m["n_models"] == 3 and all(pd.Timestamp(t["max_tp_fit"]) <= pd.Timestamp(2017, 12, 31) and pd.Timestamp(t["max_tp_es"]) <= pd.Timestamp(2018, 12, 31) for t in m["tickers"])
        assert all(t["min_child"] == rg.min_child(t["n_fit"]) and 1 <= t["n_trees"] <= rg.CAP[kind] for t in m["tickers"])


def test_init_score_applied_and_required():
    pr, X, y, cols, excl = world()
    with pytest.raises(ValueError):
        shagi_t.ticker_step("H41", pr, X, y, cols, 2019, 42, excl, None)
    with pytest.raises(ValueError):
        shagi_t.ticker_step("H40", pr, X, y, cols, 2019, 42, excl, np.zeros(len(pr)))
    init = np.full(len(pr), 100.0)
    te = shagi_t.ticker_step("H41", pr, X, y, cols, 2019, 42, excl, init)
    assert (np.log(te["test"]["f"].to_numpy()) > 99.0).all()  # init входит в прогноз теста и своего, и чужой бумаги
    assert (np.log(te["test"]["f_alien"].to_numpy()) > 99.0).all()
    assert max(t["n_trees"] for t in te["meta"]["tickers"]) <= rg.CAP["H41"] == 50


def test_init_comes_from_same_step_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(rjady, "OUT", tmp_path)
    for Y, v in ((2017, 1.0), (2018, 2.0)):
        k = rjady.key_of("F3x", 42, Y, "d", "c")
        pd.DataFrame({"a": [1]}).to_parquet(rjady.path_of("F3x", 42, Y, k, "parquet", tmp_path))
        (rjady.path_of("F3x", 42, Y, k, "json", tmp_path)).write_text("{}")
        np.save(rjady.path_of("F3x", 42, Y, k, "raw.npy", tmp_path), np.full(3, v))
    assert (rjady.load_raw(42, 2017, "d", "c", tmp_path) == 1.0).all() and (rjady.load_raw(42, 2018, "d", "c", tmp_path) == 2.0).all()  # MUTANT-CAUGHT: Y+1 дал бы 2.0
    with pytest.raises(SystemExit):
        rjady.load_raw(43, 2017, "d", "c", tmp_path)  # другое зерно — нет init
    assert rjady.full_key("H41", 42, 2017, "d", "c") != rjady.full_key("H41", 42, 2018, "d", "c")


def test_keys_change_with_inputs():
    k = rjady.key_of("H40", 42, 2017, "d", "c")
    assert len({k, rjady.key_of("H40", 43, 2017, "d", "c"), rjady.key_of("H40", 42, 2018, "d", "c"), rjady.key_of("H40", 42, 2017, "d2", "c"), rjady.key_of("H40", 42, 2017, "d", "c2"),
                rjady.key_of("H42", 42, 2017, "d", "c"), rjady.key_of("H41", 42, 2017, "d", "c", "i")}) == 7
    assert rjady.code_sha() == rjady.code_sha()


def test_store_resume_and_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(rjady, "data_sha", lambda root: "d")
    w = world()
    done, total, _ = rjady.run_kind("F3x", None, 600.0, (42,), tmp_path, w)
    assert (done, total) == (5, 5)
    stamp = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    done2, _, _ = rjady.run_kind("F3x", None, 600.0, (42,), tmp_path, w)  # возобновление: ничего не пересчитывается
    assert done2 == 5 and stamp == {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    k = rjady.key_of("F3x", 42, 2017, "d", rjady.code_sha())
    res = {"meta": {"kind": "F3x", "seed": 42, "year": 2017}, "test": pd.DataFrame({"a": [1]}), "raw": np.zeros(2)}
    with pytest.raises(FileExistsError):
        rjady.save(res, k, "d", rjady.code_sha(), tmp_path)
    done3, _, _ = rjady.run_kind("H41", None, 600.0, (42,), tmp_path, w)  # H41 берёт init из F3x того же шага
    assert done3 == 5


def test_cards_registry(tmp_path):
    cards = tmp_path / "cards"
    cards.mkdir()
    reg = cards / "REGISTR.md"
    rows = []
    for cid in karty_t.IDS:
        (cards / f"{cid}.md").write_text(f"карточка {cid}")
        rows.append(f"| {cid} | f | {hashlib.sha256((cards / f'{cid}.md').read_bytes()).hexdigest()} | 2026-12-05 11:00:00 MSK |")
    reg.write_text("\n".join(rows))
    out = tmp_path / "out"
    out.mkdir()
    assert karty_t.cards_ok(reg, cards, out) == []
    (cards / "H22-40.md").write_text("правка после регистрации")  # MUTANT-CAUGHT
    assert any("H22-40" in b for b in karty_t.cards_ok(reg, cards, out))
    (cards / "H22-40.md").write_text("карточка H22-40")
    f = out / "H40.h22.s42.y2017.abc.parquet"
    f.write_text("x")
    old = pd.Timestamp("2026-12-05 10:00:00", tz="Europe/Moscow").timestamp()
    os.utime(f, (old, old))
    assert any("раньше регистрации" in b for b in karty_t.cards_ok(reg, cards, out))


def test_verdict_uses_only_solo_and_member_rows():
    rows = [{"id": "H22-40|сама", "итог": "не принята"}, {"id": "H22-40|членом", "итог": "принята"}, {"id": "H22-40|контроль_членом", "итог": "принята"}, {"id": "H22-41|контроль_сама", "итог": "принята"}]
    assert ocenka_t.verdict_of(rows, "H40") == "принята по членом" and ocenka_t.verdict_of(rows, "H41") == "не принята"
    assert ocenka_t.verdict_of(rows[:1] + rows[2:3], "H40") == "не принята"  # MUTANT-CAUGHT: контрольная строка не принимает ступень


def test_cli_refuses_full_gate_unknown_and_multiple_modes():
    from models_v2.gl3v.lgbm_h22t import __main__ as cli
    for a in (["--data-root", "R", "--full"], ["--data-root", "R", "--gate"], ["--data-root", "R", "--base", "--whatever"], ["--data-root", "R", "--base", "--known"], ["--base"], ["--fit", "F3"]):
        assert cli.main(a) == 2
    assert cli.parse(["--data-root", "R", "--fit", "H41", "--seed", "43", "--budget", "2"]) == ("--fit", "H41", "R", 120.0, (43,))


DATA = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")


@pytest.mark.skipif(not (DATA / "moex_volatility/data/features/features_all.parquet").exists(), reason="нет data-root")
def test_base_known_answer_real_data():
    from models_v2.gl3v.lgbm_h22t import mir_t
    b = mir_t.base_line(DATA)
    assert abs(b["m17"] - 0.434424) < 5e-7 and b["dlnf_saved"] == 0.0 and b["bit_saved"] and b["dlnf_layers"] == 0.0
