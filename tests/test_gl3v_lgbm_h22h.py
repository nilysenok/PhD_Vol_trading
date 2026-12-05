"""Лист В15-H22H: HAR-опора и обучение с init_score на синтетической панели (без данных проекта): известный ответ МНК, PIT, исключение пар, запасное значение, чужая бумага,
правило задетых пар, init_score прибавляется к прогнозу, вход 235-м столбцом, ключи рядов, регистрация карточек. Число деревьев в тестах — 40 (фикстура `fast`). Мутанты печатают MUTANT-CAUGHT."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22h import har, members as M, outputs, score, store
from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

Y, NF = 2019, 40
BETA = {"T0": (-1.0, 0.4, 0.3, 0.2), "T1": (-0.5, 0.2, 0.5, 0.1), "T2": (-2.0, 0.6, 0.1, 0.25)}


def make_panel(noise: float = 0.0, seed: int = 0) -> tuple:
    """(pr, X, y): 3 бумаги, дни 2014-01-01 … 2021-12-30; ln-цель точно (при noise = 0) линейна по ln d0, ln w0, ln m0 с коэффициентами BETA бумаги."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", "2021-12-30")
    parts = []
    for tk, b in BETA.items():
        z = np.zeros(len(dates))
        for t in range(1, len(dates)):
            z[t] = 0.9 * z[t - 1] + rng.normal(0, 0.3)
        rv = pd.Series(np.exp(-8 + z))
        d = pd.DataFrame({"rv_d0": rv, "rv_w0": rv.rolling(5).mean(), "rv_m0": rv.rolling(22).mean()})
        ok = d.notna().all(axis=1).to_numpy()
        ln = np.full(len(d), np.nan)
        ln[ok] = b[0] + b[1] * np.log(d["rv_d0"][ok]) + b[2] * np.log(d["rv_w0"][ok]) + b[3] * np.log(d["rv_m0"][ok]) + noise * rng.normal(size=ok.sum())
        ln[~ok] = -8.0
        for k in range(NF):
            d[f"f{k}"] = z if k == 0 else rng.normal(size=len(d)) if k > 3 else np.roll(z, k)
        d["date"], d["ticker"], d["tp"], d["y"] = dates, tk, pd.Series(dates).shift(-22).to_numpy(), np.exp(ln)
        parts.append(d.iloc[:-22])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return pr, pr[[f"f{k}" for k in range(NF)]].to_numpy(float), np.log(pr["y"].to_numpy() + core.EPS)


@pytest.fixture(scope="module")
def world():
    return make_panel()


@pytest.fixture
def fast(monkeypatch):
    """40 деревьев вместо 1471 для скорости тестов."""
    orig = f3.noes_spec
    monkeypatch.setattr(f3, "noes_spec", lambda: {**orig(), "ntrees": [40]})


def use_rows(pr, Yr=Y):
    return np.flatnonzero((pr["tp"] <= pd.Timestamp(Yr - 2, 12, 31)).to_numpy())


def test_har_recovers_known_coefficients(world):
    pr, _, y = world
    use = use_rows(pr)
    fc = har.fit_coefs(pr, y, use)
    for tk, b in BETA.items():
        np.testing.assert_allclose(fc["coef"][tk][0], b, atol=1e-4)
    pred, test = har.own_pred(pr, fc), np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    ok = har.usable(pr)[test]
    np.testing.assert_allclose(pred[test][ok], y[test][ok], atol=1e-4)  # прогноз вне обучения = точная HAR


def test_har_ignores_rows_outside_training_set_pit(world):
    pr, _, y = world
    use = use_rows(pr)
    base = har.own_pred(pr, har.fit_coefs(pr, y, use))
    y2 = y.copy()
    y2[np.setdiff1d(np.arange(len(pr)), use)] += 50.0  # цели после 31.12.(Y−2) не должны влиять на коэффициенты
    assert np.array_equal(har.own_pred(pr, har.fit_coefs(pr, y2, use)), base)
    leaky = har.own_pred(pr, har.fit_coefs(pr, y2, np.arange(len(pr))))  # мутант: МНК по всем строкам, включая тест
    assert np.abs(leaky - base).max() > 1.0
    print("MUTANT-CAUGHT: МНК по строкам теста")


def test_excluded_pairs_leave_ols_and_missing_pair_refused(world):
    pr, _, y = world
    use = use_rows(pr)
    bad = use[100:123]
    y2 = y.copy()
    y2[bad] += 30.0  # задетые пары с абсурдной целью
    excl = np.zeros(len(pr), bool)
    excl[bad] = True
    clean = M.train_rows(pr, use, Y, excl, True)
    assert not excl[clean].any() and len(clean) == len(use) - 23
    ok = har.fit_coefs(pr, y2, clean)["coef"]
    np.testing.assert_allclose(ok[pr.loc[bad[0], "ticker"]][0], BETA[pr.loc[bad[0], "ticker"]], atol=1e-4)
    dirty = har.fit_coefs(pr, y2, use)["coef"][pr.loc[bad[0], "ticker"]][0]  # мутант: без исключения
    assert np.abs(dirty - np.array(BETA[pr.loc[bad[0], "ticker"]])).max() > 1e-3
    print("MUTANT-CAUGHT: пары не исключены из МНК")
    pary = {(pr.loc[i, "ticker"], pr.loc[i, "date"]) for i in bad} | {("T0", pd.Timestamp("1999-01-04"))}
    with pytest.raises(SystemExit):
        har.excluded(pr, pary)  # пара списка не найдена в панели
    with pytest.raises(ValueError):
        M.train_rows(pr, np.arange(len(pr)), Y, excl, True)  # обучение с парами после границы t⁺ ≤ 31.12.(Y−2)


def test_fallback_for_few_rows_and_unusable_rows(world):
    pr, _, y = world
    use = use_rows(pr)
    few = use[(pr.loc[use, "ticker"] == "T0").to_numpy()][:8]  # у T0 всего 8 строк, и те — без регрессоров (первые строки)
    fc = har.fit_coefs(pr, y, np.concatenate([few, use[(pr.loc[use, "ticker"] != "T0").to_numpy()]]))
    beta, fb = fc["coef"]["T0"]
    assert beta is None and np.isclose(fb, y[few].mean())
    pred = har.own_pred(pr, fc)
    assert np.allclose(pred[(pr["ticker"] == "T0").to_numpy()], fb)
    full = har.fit_coefs(pr, y, use)
    pred = har.own_pred(pr, full)
    bad = np.flatnonzero(~har.usable(pr))
    assert len(bad) > 0 and np.allclose(pred[bad], [full["coef"][t][1] for t in pr.loc[bad, "ticker"]])  # непригодные строки — запасное значение бумаги


def test_foreign_support_is_neighbor_and_missing_falls_back(world):
    pr, _, y = world
    assert [har.neighbor(t, list(BETA)) for t in ("T0", "T1", "T2")] == ["T1", "T2", "T0"]
    own, meta = har.support(pr, y, use_rows(pr), "own")
    fv, fm = har.support(pr, y, use_rows(pr), "foreign")
    i = int(pr.index[(pr["ticker"] == "T0") & (pr["date"] == pd.Timestamp("2019-06-05"))][0])
    j = int(pr.index[(pr["ticker"] == "T1") & (pr["date"] == pd.Timestamp("2019-06-05"))][0])
    assert fv[i] == own[j] and fv[i] != own[i] and fm["n_foreign_missing"] == 0
    pr2 = pr.drop(index=j).reset_index(drop=True)  # у чужой бумаги нет строки на дату
    own2, _ = har.support(pr2, np.delete(y, j), use_rows(pr2), "own")
    fv2, fm2 = har.support(pr2, np.delete(y, j), use_rows(pr2), "foreign")
    i2 = int(pr2.index[(pr2["ticker"] == "T0") & (pr2["date"] == pd.Timestamp("2019-06-05"))][0])
    assert fm2["n_foreign_missing"] >= 1 and fv2[i2] == har.fallback_vec(pr2, har.fit_coefs(pr2, np.delete(y, j), use_rows(pr2)))[i2]
    const, _ = har.support(pr, y, use_rows(pr), "const")
    assert np.allclose(const, y[use_rows(pr)].mean())


def test_rule_pairs_count_and_threshold():
    dates = pd.bdate_range("2015-01-01", "2015-12-31")
    close = np.full(len(dates), 100.0)
    close[120:] = 100.0 * 5.5  # скачок ×5,5 (> ln 5) на строке 120
    close[200:] = close[200:] * 4.0  # ×4 — не дефект
    panel = pd.DataFrame({"date": dates, "ticker": "X", "close": close})
    pairs = har.rule_pairs(panel)
    assert len(pairs) == 23 and {pd.Timestamp(dates[120 - 22]), pd.Timestamp(dates[120]), pd.Timestamp(dates[141])} <= {d for _, d in pairs}
    assert pd.Timestamp(dates[119]) not in {d for _, d in pairs if d < dates[98]} and pd.Timestamp(dates[142]) not in {d for _, d in pairs}
    assert len(har.rule_pairs(panel.assign(close=100.0))) == 0
    assert len(har.read_pary(har.PARY_PATH)) == 23 if har.PARY_PATH.exists() else True


def test_init_score_is_added_to_forecast(world, fast, monkeypatch):
    pr, X, y = world
    cols = [f"f{k}" for k in range(NF)]
    excl = np.zeros(len(pr), bool)
    r = M.fit_step("Fa", pr, X, y, cols, Y, 42, excl)
    te = r["test"]
    sup, _ = har.support(pr, y, M.train_rows(pr, M.eng.make_split(pr, Y, f3.noes_spec())[0], Y, excl, True), "own")
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    ok = har.usable(pr)[test]
    assert np.abs(np.log(te["f"].to_numpy())[ok] - sup[test][ok]).max() < 0.2  # данные — точная HAR (кроме первых строк без регрессоров): деревья добавляют ≤ 0,2 против ≈ 8 у мутанта
    assert r["meta"]["n_beta"] == 3 and r["meta"]["n_fit_pairs_dropped"] == 0
    import lightgbm as lgb
    orig = lgb.LGBMRegressor.fit
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda self, X_, y_, init_score=None, **kw: orig(self, X_, y_, **kw))  # мутант: init_score не передан модели
    r2 = M.fit_step("Fa", pr, X, y, cols, Y, 42, excl)
    assert np.abs(np.log(r2["test"]["f"].to_numpy())[ok] - sup[test][ok]).max() > 0.5
    print("MUTANT-CAUGHT: init_score не передан в обучение (опора учтена дважды)")


def test_plain_member_equals_direct_lightgbm_and_const_init_matches(world, fast):
    pr, X, y = world
    import lightgbm as lgb
    cols, excl = [f"f{k}" for k in range(NF)], np.zeros(len(pr), bool)
    fit, _, test, _ = M.eng.make_split(pr, Y, f3.noes_spec())
    m = lgb.LGBMRegressor(**M.params("F3k0", 42, Y, cols)).fit(X[fit], y[fit])
    direct = np.clip(np.exp(m.predict(X[test])), core.EPS, None)
    assert np.array_equal(M.fit_step("F3k0", pr, X, y, cols, Y, 42, excl)["test"]["f"].to_numpy(), direct)  # известный ответ в миниатюре
    c = M.fit_step("Fa_c", pr, X, y, cols, Y, 42, excl)["test"]["f"].to_numpy()
    assert np.abs(np.log(c) - np.log(direct)).max() < 1e-5  # константа = среднее цели ≈ boost_from_average


def test_input_mode_adds_235th_column_and_no_init(world, fast, monkeypatch):
    pr, X, y = world
    import lightgbm as lgb
    seen = {}
    orig = lgb.LGBMRegressor.fit

    def spy(self, X_, y_, init_score=None, **kw):
        seen["shape"], seen["init"] = X_.shape[1], init_score
        return orig(self, X_, y_, init_score=init_score, **kw)
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    M.fit_step("Fc", pr, X, y, [f"f{k}" for k in range(NF)], Y, 42, np.zeros(len(pr), bool))
    assert seen["shape"] == NF + 1 and seen["init"] is None
    M.fit_step("Fa", pr, X, y, [f"f{k}" for k in range(NF)], Y, 42, np.zeros(len(pr), bool))
    assert seen["shape"] == NF and seen["init"] is not None


def test_no_leak_from_future_targets_into_forecast(world, fast):
    """Цели после 31.12.(Y−2) (и сам тест) не влияют на прогноз года Y; мутант — граница на год позже — отказ."""
    pr, X, y = world
    cols, excl = [f"f{k}" for k in range(NF)], np.zeros(len(pr), bool)
    a = M.fit_step("Fa", pr, X, y, cols, Y, 42, excl)["test"]["f"].to_numpy()
    y2 = y.copy()
    y2[(pr["tp"] > pd.Timestamp(Y - 2, 12, 31)).to_numpy()] += 5.0
    b = M.fit_step("Fa", pr, X, y2, cols, Y, 42, excl)["test"]["f"].to_numpy()
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        M.train_rows(pr, np.flatnonzero((pr["tp"] <= pd.Timestamp(Y - 1, 12, 31)).to_numpy()), Y, excl, True)
    print("MUTANT-CAUGHT: год Y−1 в обучении")


def test_monotone_vector_only_for_mon_members():
    cols = ["rv", "rv_d", "x", "rv_annualized"]
    assert M.params("MONx", 42, Y, cols)["monotone_constraints"] == f7.mono_vector(cols) == [1, 1, 0, 1]
    assert "monotone_constraints" not in M.params("Fa", 42, Y, cols)
    assert M.SPEC["F3k0"][3] is False and all(M.SPEC[n][3] for n in M.SERIES)  # проверочные ряды без исключения, ряды счёта — с исключением
    assert len(M.SERIES) * M.TOTAL == 135


def test_controls_rule_strict_half_and_negative_gain():
    assert score.controls_ok(2.0, [0.9, 0.99]) and not score.controls_ok(2.0, [1.0]) and not score.controls_ok(2.0, [0.5, 1.2])
    assert not score.controls_ok(-1.0, [-3.0]) and not score.controls_ok(0.0, [-1.0]) and not score.controls_ok(2.0, [])
    assert score.controls_ok(2.0, [-4.0])  # контроль с минусом — лучше половины
    print("MUTANT-CAUGHT: контроль ≥ ½ эффекта и отрицательный эффект строки")


def test_store_key_misses_and_resume(tmp_path, world, fast, monkeypatch):
    pr, X, y = world
    cols, excl = [f"f{k}" for k in range(NF)], np.zeros(len(pr), bool)
    k1, k2 = store.key_of("Fa", 42, Y, "d" * 64, "c" * 64), store.key_of("Fa", 42, Y, "e" * 64, "c" * 64)
    assert k1 != k2 and k1 != store.key_of("Fa", 42, Y, "d" * 64, "x" * 64) and k1 != store.key_of("Fa_f", 42, Y, "d" * 64, "c" * 64) and k1 != store.key_of("Fa", 43, Y, "d" * 64, "c" * 64)
    monkeypatch.setattr(M, "SEEDS", (42,))
    monkeypatch.setattr(M, "YEARS", (Y,))
    monkeypatch.setattr(store, "data_sha", lambda root: "d" * 64)
    monkeypatch.setattr(store, "code_sha", lambda: "c" * 64)
    d1, tot, _ = store.run_member("Fa", None, 600.0, out=tmp_path, matrix=(pr, X, y, cols), excl=excl)
    assert (d1, tot) == (1, 1)
    t0 = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    d2, _, _ = store.run_member("Fa", None, 600.0, out=tmp_path, matrix=(pr, X, y, cols), excl=excl)
    assert d2 == 1 and t0 == {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}  # возобновление: готовый шаг не пересчитан
    res = M.fit_step("Fa", pr, X, y, cols, Y, 42, excl)
    with pytest.raises(FileExistsError):
        store.save(res, store.key_of("Fa", 42, Y, "d" * 64, "c" * 64), "d" * 64, "c" * 64, out=tmp_path)
    monkeypatch.setattr(store, "data_sha", lambda root: "e" * 64)  # подмена входа при том же коде — промах кэша
    assert not store.have("Fa", 42, Y, store.key_of("Fa", 42, Y, "e" * 64, "c" * 64), out=tmp_path)
    print("MUTANT-CAUGHT: подмена входа даёт промах кэша")


def test_cards_registry_detects_edit_and_early_series(tmp_path):
    cards, series = tmp_path / "c", tmp_path / "s"
    cards.mkdir(), series.mkdir()
    import hashlib
    rows = []
    for cid in outputs.CARD_IDS:
        (cards / f"{cid}.md").write_text(f"карточка {cid}")
        rows.append(f"| {cid} | `x` | {hashlib.sha256(f'карточка {cid}'.encode()).hexdigest()} | 2026-12-05 11:14:26 MSK |")
    reg = tmp_path / "REGISTR.md"
    reg.write_text("\n".join(rows))
    assert outputs.cards_ok(reg, cards, series) == []
    (series / "Fa.h22.s42.y2019.abc.parquet").write_bytes(b"x")  # ряд записан сейчас (позже регистрации)
    assert outputs.cards_ok(reg, cards, series) == []
    import os
    os.utime(series / "Fa.h22.s42.y2019.abc.parquet", (1.0e9, 1.0e9))  # мутант: ряд старше регистрации
    assert any("раньше регистрации" in b for b in outputs.cards_ok(reg, cards, series))
    (cards / "H22-45.md").write_text("правка после регистрации")
    assert any("H22-45" in b for b in outputs.cards_ok(reg, cards, series))
    print("MUTANT-CAUGHT: правка карточки после регистрации и ряд раньше регистрации")
