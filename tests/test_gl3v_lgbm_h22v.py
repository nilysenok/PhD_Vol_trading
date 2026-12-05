"""Лист В16-RVI22: внешние ряды и признаки на синтетике (без данных проекта): сдвиги и PIT, мутант-утечка, проверка сдвига Д1, слой уровня H22-53, контроли блока, ключи рядов, карточки, CLI.
Мутанты печатают MUTANT-CAUGHT."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22h import members as HM
from models_v2.gl3v.lgbm_h22v import __main__ as CLI, fits, layer, outputs, score, sdvig, vneshnie as V

CAL = pd.bdate_range("2014-01-01", "2015-12-31")


def series(seed: int, base: float, name_gap: bool = False) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = pd.Series(base * np.exp(np.cumsum(rng.normal(0, 0.02, len(CAL)))), index=CAL)
    return s.drop(CAL[[100, 101, 250]]) if name_gap else s


def fake_tables() -> dict:
    imoex = series(2, 1500.0)
    return {"RVI": pd.DataFrame({"close": series(1, 25.0)}), "IMOEX": pd.DataFrame({"close": imoex, "high": imoex * 1.01, "low": imoex * 0.99}),
            "USD_CB": pd.DataFrame({"rub_per_usd": series(3, 40.0, True)}), "VIX": pd.DataFrame({"value": series(4, 18.0, True)}),
            "OVX": pd.DataFrame({"value": series(5, 30.0, True)}), "BRENT": pd.DataFrame({"value": series(6, 70.0, True)})}


@pytest.fixture
def ext(monkeypatch):
    tabs = fake_tables()
    monkeypatch.setattr(V, "read_ext", lambda name: tabs[name].copy())
    return tabs


def mkt_series() -> pd.Series:
    return pd.Series(np.random.default_rng(7).normal(-8, 0.5, len(CAL)), index=CAL)


def test_lag0_exact_no_fill_and_lag1_strictly_before():
    s = pd.Series([1.0, 2.0, 4.0], index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-06"]))
    cal = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    x0, _ = V.on_calendar(s, cal, 0)
    assert x0.iloc[0] == 2.0 and np.isnan(x0.iloc[1]) and x0.iloc[2] == 4.0 and np.isnan(x0.iloc[3])  # нет строки даты — пропуск, не заполнение
    x1, stale = V.on_calendar(s, cal, 1)
    assert x1.tolist() == [1.0, 2.0, 2.0, 4.0]  # строго раньше d: на 2020-01-02 — значение 01-01
    assert stale.tolist() == [False, False, True, False]  # 01-06 берёт значение 01-02 при предыдущей сессии 01-03: устаревшая строка посчитана
    xa, _ = V.on_calendar(s, cal, "действует")
    assert xa.tolist() == [2.0, 2.0, 4.0, 4.0]  # вступившее в силу не позже d


def test_features_columns_and_premium_known_answer(ext):
    F, info = V.features(mkt_series())
    assert list(F.columns) == list(V.BLOCK_FULL) and F.index.equals(CAL)
    m22 = mkt_series().rolling(22).mean()
    want = np.log(ext["RVI"]["close"]) - (np.log(100.0) + 0.5 * np.log(252.0) + 0.5 * m22)
    assert np.allclose(F["prem"].dropna(), want.dropna()) and F["prem"].iloc[:21].isna().all() and info["VIX.value"]["lag"] == 1
    assert np.allclose(F["d5_lnrvi"].dropna(), (np.log(ext["RVI"]["close"]).diff(5)).dropna())


def test_pit_future_values_do_not_change_features(ext, monkeypatch):
    """Усечение входов: значения источников после даты d не меняют признаки на ≤ d (40 дат); значение дня d меняет RVI (сдвиг 0), но не VIX (сдвиг 1)."""
    F0, _ = V.features(mkt_series())
    for d in CAL[60:700:16]:
        tabs = {k: v.copy() for k, v in fake_tables().items()}
        for k in tabs:
            tabs[k] = tabs[k][tabs[k].index <= d]
        monkeypatch.setattr(V, "read_ext", lambda name, t=tabs: t[name].copy())
        F1, _ = V.features(mkt_series().loc[:d])
        assert np.allclose(F1.loc[:d].to_numpy(), F0.loc[:d].to_numpy(), equal_nan=True), f"признаки на {d.date()} зависят от будущего"
    d = CAL[300]
    tabs = fake_tables()
    tabs["RVI"].loc[d, "close"] *= 2.0
    tabs["VIX"].loc[d, "value"] *= 2.0
    monkeypatch.setattr(V, "read_ext", lambda name: tabs[name].copy())
    F2, _ = V.features(mkt_series())
    assert F2.loc[d, "lnrvi"] != F0.loc[d, "lnrvi"] and F2.loc[d, "lnvix"] == F0.loc[d, "lnvix"]  # VIX дня d на d не виден
    assert F2.loc[CAL[301], "lnvix"] != F0.loc[CAL[301], "lnvix"]


def test_mutant_vix_without_shift_is_caught(ext, monkeypatch):
    """Мутант: сдвиг 1 заменён на «≤ d» — значение VIX дня d видно на d; тест выше (VIX дня d не виден) обязан это заметить."""
    orig = V.on_calendar
    monkeypatch.setattr(V, "on_calendar", lambda s, cal, lag: orig(s, cal, "действует" if lag == 1 else lag))
    tabs = fake_tables()
    F0, _ = V.features(mkt_series())
    d = CAL[300]
    tabs["VIX"].loc[d, "value"] *= 2.0
    monkeypatch.setattr(V, "read_ext", lambda name: tabs[name].copy())
    F2, _ = V.features(mkt_series())
    caught = F2.loc[d, "lnvix"] != F0.loc[d, "lnvix"]
    print("MUTANT-CAUGHT" if caught else "MUTANT-MISSED")
    assert caught


def test_mutant_rvi_with_next_day_value_is_caught_by_truncation(ext, monkeypatch):
    """Мутант: вход RVI с датой d + 1 (значение следующей сессии на сессии d). Усечение источников по d меняет признак на d — тест усечения обязан это заметить."""
    orig = V.on_calendar

    def leaky(s, cal, lag):
        x, st = orig(s, cal, lag)
        return (x.shift(-1), st) if lag == 0 else (x, st)
    monkeypatch.setattr(V, "on_calendar", leaky)
    F0, _ = V.features(mkt_series())
    d, tabs = CAL[400], fake_tables()
    cut = {k: v[v.index <= d].copy() for k, v in tabs.items()}
    monkeypatch.setattr(V, "read_ext", lambda name: cut[name].copy())
    F1, _ = V.features(mkt_series().loc[:d])
    caught = not np.allclose(F1.loc[d].to_numpy(), F0.loc[d].to_numpy(), equal_nan=True)
    print("MUTANT-CAUGHT" if caught else "MUTANT-MISSED")
    assert caught


def test_sdvig_known_answers_and_future_mutant():
    rng = np.random.default_rng(1)
    m = pd.Series(np.cumsum(rng.normal(size=1500)) * 0.2 + rng.normal(size=1500), index=pd.bdate_range("2014-01-01", periods=1500))
    ok = sdvig.check(m + rng.normal(0, 0.3, len(m)), m, "S", "x", 0, "объявленный")
    assert all(r["argmax"] == 0 and r["вердикт"] == "пройден" for r in ok)
    fut = sdvig.check(m.shift(-1) + rng.normal(0, 0.3, len(m)), m, "S", "x(d) = m(d+1)", 0, "объявленный")  # мутант: признак знает завтрашнюю RV
    assert all(r["argmax"] == 1 and r["вердикт"].startswith("НЕ пройден") for r in fut)
    neg = sdvig.check(-m + rng.normal(0, 0.3, len(m)), m, "S", "−x", 0, "объявленный")  # отрицательная связь: максимум по модулю
    assert all(r["argmax"] == 0 for r in neg)
    print("MUTANT-CAUGHT")


def test_level_layer_pit_known_answer_and_min_rows():
    n = 400
    date = pd.bdate_range("2017-01-02", periods=n)
    tk = 17
    D = pd.DataFrame({"date": np.repeat(date, tk), "p": np.repeat(np.sin(np.arange(n) / 9.0), tk)})
    D["tp"] = D["date"] + pd.Timedelta(days=30)
    f = np.full(len(D), 0.001)
    rv = f * np.exp(0.3 * (D["p"].to_numpy() - 0.0))  # остаток точно линейный по p с наклоном 0,3
    f2, c = layer.level_layer(D["date"], D["tp"], rv, f, D["p"], lam=1.0)
    late = D["date"] > date[200]
    assert np.allclose(np.log(f2[late]), np.log(rv[late]), atol=0.05)  # наклон найден: поправка снимает остаток
    assert (c[D["date"] < date[20]] == 0).all()  # меньше 1020 закрытых строк — 0
    _, c3 = layer.level_layer(D["date"], D["tp"], rv, f, D["p"])  # λ = ½ по умолчанию
    assert layer.LAM == 0.5 and np.allclose(c3[late], 0.5 * c[late], rtol=1e-9)  # усадка — ровно половина поправки


def test_level_layer_future_rows_do_not_change_past_and_mutant():
    n = 300
    date = pd.bdate_range("2017-01-02", periods=n)
    D = pd.DataFrame({"date": np.repeat(date, 17), "p": np.repeat(np.cos(np.arange(n) / 7.0), 17)})
    D["tp"] = D["date"] + pd.Timedelta(days=30)
    f, rv = np.full(len(D), 0.001), 0.001 * np.exp(0.2 * D["p"].to_numpy())
    _, c = layer.level_layer(D["date"], D["tp"], rv, f, D["p"])
    d = date[150]
    rv2 = rv.copy()
    rv2[(D["tp"] > d).to_numpy()] *= 5.0  # меняем только строки, не закрытые к d
    _, c2 = layer.level_layer(D["date"], D["tp"], rv2, f, D["p"])
    assert np.array_equal(c[(D["date"] <= d).to_numpy()], c2[(D["date"] <= d).to_numpy()])
    _, cm = layer.level_layer(D["date"] + pd.Timedelta(days=40), D["tp"], rv2, f, D["p"])  # мутант: на d видны строки с t⁺ ≤ d + 40
    _, cm0 = layer.level_layer(D["date"] + pd.Timedelta(days=40), D["tp"], rv, f, D["p"])
    caught = not np.array_equal(cm[(D["date"] <= d).to_numpy()], cm0[(D["date"] <= d).to_numpy()])
    print("MUTANT-CAUGHT" if caught else "MUTANT-MISSED")
    assert caught


def test_controls_break_time_tie_but_keep_distribution(ext):
    F, _ = V.features(mkt_series())
    G = F[list(V.BLOCK_RVI)]
    s = V.shift_cyclic(G, 252)
    assert np.array_equal(s.iloc[252:].to_numpy(), G.iloc[:-252].to_numpy(), equal_nan=True) and np.array_equal(s.iloc[:252].to_numpy(), G.iloc[-252:].to_numpy(), equal_nan=True)
    p = V.permute_years(G)
    assert p.shape == G.shape and (p.index == G.index).all()
    y14, y15 = np.flatnonzero(G.index.year == 2014), np.flatnonzero(G.index.year == 2015)
    assert np.array_equal(p.to_numpy()[y14[:5]], G.to_numpy()[y14[:5]], equal_nan=True) is False  # год 2014 получил блок другого года (сдвиг 3 по кругу из двух лет: 2015)
    assert np.array_equal(p.to_numpy()[y14[:5]], G.to_numpy()[y15[:5]], equal_nan=True) and len(y15) > 0
    both = (np.sort(p["lnrvi"].dropna().to_numpy()), np.sort(G["lnrvi"].dropna().to_numpy()))
    assert len(both[0]) > 400 and abs(both[0].mean() - both[1].mean()) < 0.5  # распределение той же природы


def synthetic_inp():
    F, _ = V.features(mkt_series())
    pr = pd.DataFrame({"date": np.repeat(CAL[30:], 2), "ticker": ["A", "B"] * len(CAL[30:])})
    return {"pr": pr, "X0": np.arange(len(pr) * 3, dtype=float).reshape(len(pr), 3), "y": np.zeros(len(pr)), "cols0": ["a", "b", "c"], "F": F}


def test_matrix_appends_block_on_the_right_and_mon_zero_constraint(ext):
    inp = synthetic_inp()
    X, cols, sha = fits.matrix(inp, "Mr")
    assert X.shape == (len(inp["pr"]), 3 + 4) and cols == ["a", "b", "c", *V.BLOCK_RVI] and np.array_equal(X[:, :3], inp["X0"])
    Xk, colsk, _ = fits.matrix(inp, "K_F3")
    assert Xk.shape[1] == 3 and colsk == ["a", "b", "c"]  # известный ответ: код без блока
    _, _, sha_s = fits.matrix(inp, "Fr_s")
    _, _, sha_f = fits.matrix(inp, "Fr")
    assert sha_s != sha_f and sha == fits.matrix(inp, "Mr")[2]
    assert fits.matrix(inp, "Fv")[0].shape[1] == 3 + 11 and fits.matrix(inp, "Fv_p")[0].shape[1] == 3 + 11
    cols_full = [f"x{i}" for i in range(5)]
    assert HM.params("MONk0", 42, 2019, cols_full)["monotone_constraints"] == [0] * 5


def test_key_changes_with_block_input_and_code(ext):
    inp = synthetic_inp()
    _, cols, sha = fits.matrix(inp, "Fr")
    k0 = fits.key_of("Fr", 42, 2019, "d" * 64, sha, cols, "c" * 64)
    assert k0 != fits.key_of("Fr", 42, 2019, "d" * 64, "0" * 64, cols, "c" * 64)  # подмена блока — промах кэша (Д5)
    assert k0 != fits.key_of("Fr", 42, 2019, "e" * 64, sha, cols, "c" * 64) and k0 != fits.key_of("Fr", 42, 2019, "d" * 64, sha, cols, "x" * 64)
    assert k0 != fits.key_of("Mr", 42, 2019, "d" * 64, sha, cols, "c" * 64) and k0 != fits.key_of("Fr", 43, 2019, "d" * 64, sha, cols, "c" * 64)
    inp2 = {**inp, "F": inp["F"].assign(lnrvi=inp["F"]["lnrvi"] + 1e-9)}
    assert fits.matrix(inp2, "Fr")[2] != sha  # блок, изменённый в девятом знаке, даёт иной хэш


def test_conds_parser_and_accept_rule():
    row = {"условия": "(а)да (б)да (в)да (г)да (д)да (е)да (ж)н/п"}
    assert score.passes_ae(row) and score.conds(row)["ж"] == "н/п"
    assert not score.passes_ae({"условия": "(а)да (б)да (в)да (г)нет (д)да (е)да (ж)н/п"})
    assert not score.passes_ae({"условия": ""})  # мутант: пустая строка условий не проходит


def test_where_parts_sum_to_effect_and_sign():
    """Описательная таблица «где выигрыш»: части дают эффект строки (в % М17 базы), знак — плюс = лучше; ошибка знака ловится."""
    from types import SimpleNamespace

    from models_v2.gl3v.lgbm_h22n import ens as E
    rng = np.random.default_rng(3)
    n = 600
    D = pd.DataFrame({"date": np.tile(pd.bdate_range("2020-01-01", periods=n // 3), 3), "ticker": np.repeat(["A", "B", "C"], n // 3)})
    D["tp"] = D["date"] + pd.Timedelta(days=30)
    D["rv"] = np.exp(rng.normal(-8, 0.5, n))
    fb = D["rv"].to_numpy() * np.exp(rng.normal(0, 0.4, n))
    fc = D["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, n))
    e = SimpleNamespace(D=D)
    t = score.where(e, {"ENS.K": fb, "C": fc}, ["C"])
    want = 100.0 * (E.own_m17(D, fb) - E.own_m17(D, fc)) / E.own_m17(D, fb)
    r = t.iloc[0]
    assert abs(r["эффект_%"] - want) < 1e-9 and abs(r["в_1%_худших_п.п."] + r["в_остальных_п.п."] - want) < 1e-9 and abs(r["в_2020-02…04_п.п."] + r["вне_2020-02…04_п.п."] - want) < 1e-9
    assert want > 0 and r["строк_1%"] == 6 and 0 < r["доля_потери_базы_в_1%_худших_%"] < 100
    assert score.where(e, {"ENS.K": fc, "C": fb}, ["C"]).iloc[0]["эффект_%"] < 0  # перепутанный знак даёт обратный знак


def test_cli_refusals():
    assert CLI.parse(["--full", "--data-root", "x", "--base"])[0] is None
    assert CLI.parse(["--gate", "--data-root", "x", "--base"])[0] is None
    assert CLI.parse(["--data-root", "x", "--base", "--known"])[0] is None
    assert CLI.parse(["--data-root", "x", "--fit", "Fr", "--budget", "3"])[:3] == ("--fit", "Fr", "x")
    assert CLI.parse(["--data-root", "x", "--fit", "Zz"])[0] is None and CLI.parse(["--data-root", "x", "--bogus"])[0] is None
    assert CLI.main(["--full"]) == 2


def test_cards_registration_detects_change_and_early_series(tmp_path):
    import hashlib
    for cid in outputs.CARD_IDS:
        (tmp_path / f"{cid}.md").write_text(f"карточка {cid}")
    rows = "\n".join(f"| {c} | f | {hashlib.sha256((tmp_path / f'{c}.md').read_bytes()).hexdigest()} | 2026-12-05 12:00:00 MSK |" for c in outputs.CARD_IDS)
    reg = tmp_path / "REGISTR.md"
    reg.write_text(rows)
    sd = tmp_path / "series"
    sd.mkdir()
    assert outputs.cards_ok(reg, tmp_path, sd) == []
    (tmp_path / "H22-50.md").write_text("изменена")
    assert outputs.cards_ok(reg, tmp_path, sd) == ["H22-50: изменён или не зарегистрирован"]
    (tmp_path / "H22-50.md").write_text("карточка H22-50")
    pq = sd / "Fr.h22.s42.y2017.abc.parquet"
    pq.write_text("x")
    import os
    os.utime(pq, (1.0e9, 1.0e9))  # ряд старше регистрации
    assert len(outputs.cards_ok(reg, tmp_path, sd)) == 1


def test_read_ext_predicate_stops_at_cut(tmp_path, monkeypatch):
    f = tmp_path / "iss_RVI_history.csv"
    rows = ["tradedate,close"] + [f"{d.date()},{20 + i * 0.01}" for i, d in enumerate(pd.bdate_range("2021-11-01", "2022-03-31"))]
    f.write_text("\n".join(rows))
    monkeypatch.setattr(V, "EXT", tmp_path)
    t = V.read_ext("RVI")
    assert t.index.max() == pd.Timestamp("2021-12-31") and (t.index <= V.CUT).all()
