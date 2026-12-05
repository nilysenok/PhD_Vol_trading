"""Лист В15-S0 (`models_v2/gl3v/lgbm_s0`): синтетические тесты и подложенные ошибки; сеть и реальные данные не нужны (кроме проверки файлов-фикстур во временной папке)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_s0 import __main__ as CLI, audit, fit, raw

D = pd.Timestamp


def test_verdict_leak_when_truncation_changes_value() -> None:
    assert audit.verdict(1.0, 3, "данные")[0] == "заглядывает"
    assert audit.verdict(1.0, 0, "данные")[0] == "чист"


def test_verdict_unproven_date_is_unclear_not_clean() -> None:
    """Дата доступности не доказана данными — не «чист» (правило листа: без доказанной даты признак исключается)."""
    assert audit.verdict(1.0, 0, "нет")[0] == "неясно"
    assert audit.verdict(0.5, 0, "данные")[0] == "неясно"  # файл сборкой не воспроизведён — нельзя назвать чистым


def test_verdict_mutant_ignoring_truncation_is_caught() -> None:
    """Мутант: вердикт без учёта изменений при усечении пропустил бы заглядывание — тест выше падает на нём."""
    def mutant(repro, chg, proof):
        return ("чист", "") if repro >= 0.99 else ("неясно", "")
    assert mutant(1.0, 5, "данные")[0] == "чист"  # мутант пропускает утечку
    assert audit.verdict(1.0, 5, "данные")[0] != mutant(1.0, 5, "данные")[0]


def test_availability_rules_dates() -> None:
    lab = pd.Series([D("2021-01-01"), D("2021-02-15")])
    m30 = raw.avail_date("cpi_ru", lab)  # месяц метки + 30 дней
    assert m30.tolist() == [D("2021-03-02"), D("2021-03-30")]
    assert raw.avail_date("brent", lab).tolist() == [D("2021-01-02"), D("2021-02-16")]  # lt: метка + 1
    assert raw.avail_date("key_rate_cbr", lab).tolist() == lab.tolist()  # le: метка
    assert not (raw.avail_date("cpi_ru", lab) == lab).any()  # мутант «метка как есть» (метка начала периода) дал бы заглядывание


def _market(n: int = 300, seed: int = 7) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(size=n), index=pd.date_range("2018-01-01", periods=n, freq="B"))


def test_shift_corr_peak_at_plus_one_for_row_from_future() -> None:
    """Признак в строке t+1 несёт цель дня t (из будущего): Д1 даёт пик сдвига +1; обычный признак — 0."""
    tg = _market()
    same = pd.DataFrame({"a": tg.to_numpy() + np.random.default_rng(1).normal(scale=0.1, size=len(tg))}, index=tg.index)
    fut = pd.DataFrame({"a": tg.shift(1).fillna(0).to_numpy()}, index=tg.index)
    kinds = {"a": "ret1"}
    assert int(audit.shift_corr(same, tg, kinds).loc["a", "peak_s"]) == 0
    assert int(audit.shift_corr(fut, tg, kinds).loc["a", "peak_s"]) == 1


def test_shift_corr_mutant_sign_of_shift_swapped_is_caught() -> None:
    tg = _market()
    fut = pd.DataFrame({"a": tg.shift(1).fillna(0).to_numpy()}, index=tg.index)
    got = audit.shift_corr(fut, tg, {"a": "ret1"})
    assert abs(got.loc["a", "s1"]) > 0.9 > abs(got.loc["a", "s-1"])  # перепутанный знак сдвига дал бы обратное


def test_defect_flag_window_and_target() -> None:
    """Пара задета, если дефектна строка цели или одна из 22 строк окна, оканчивающегося днём t; 23-я строка назад — не задета."""
    n = 60
    close = np.ones(n)
    close[30:] = 10.0  # скачок ×10 на строке 30 — дефектный день
    p = pd.DataFrame({"ticker": "X", "close": close})
    f = fit.defect_flag(p, 5)
    assert f[25] and f[30:52].all()  # цель строки t+5 = 30 → t = 25; окно 22 строк, содержащее строку 30 → t = 30…51
    assert not f[:25].any() and not f[26:30].any() and not f[52:].any()
    assert int(f.sum()) == 23  # 1 + 22, как 23 пары IRAO на горизонт в PARY.csv


def test_defect_flag_mutant_window_21_changes_count() -> None:
    p = pd.DataFrame({"ticker": "X", "close": np.r_[np.ones(30), np.full(30, 10.0)]})
    assert fit.defect_flag(p, 5, window=21).sum() == 22 and fit.defect_flag(p, 5).sum() == 23


def test_defect_flag_ordinary_moves_and_other_tickers_untouched() -> None:
    c = np.r_[np.linspace(1, 2, 40), np.linspace(2, 1, 40)]  # движения < ×5
    p = pd.DataFrame({"ticker": ["A"] * 40 + ["B"] * 40, "close": c})
    assert not fit.defect_flag(p, 22).any()
    q = p.copy()
    q.loc[10, "close"] = 100.0  # скачок и возврат только у A
    f = fit.defect_flag(q, 5)
    assert f[:40].any() and not f[40:].any()


def test_check_window_refuses_future_and_overlap() -> None:
    pr = pd.DataFrame({"date": pd.to_datetime(["2016-01-04", "2017-03-01", "2018-02-01"]), "tp": pd.to_datetime(["2016-02-04", "2017-04-01", "2018-03-01"])})
    ok = np.array([0]), np.array([2])
    fit.check_window(pr, ok[0], ok[1], 2018, "P")  # t⁺ ≤ 31.12.2016
    with pytest.raises(ValueError):
        fit.check_window(pr, np.array([0, 1]), np.array([2]), 2018, "P")  # t⁺ 2017-04 > 31.12.2016
    with pytest.raises(ValueError):
        fit.check_window(pr, np.array([0]), np.array([0, 2]), 2018, "P")  # пересечение обучения и теста


def test_key_changes_with_features_scheme_and_data() -> None:
    a = fit.key_of("S0-1", 22, 42, 2019, "P", ["rv", "close"], "d1", "c1")
    assert a == fit.key_of("S0-1", 22, 42, 2019, "P", ["rv", "close"], "d1", "c1")
    for other in (fit.key_of("S0-1", 22, 42, 2019, "P", ["rv"], "d1", "c1"), fit.key_of("S0-1", 22, 42, 2019, "D", ["rv", "close"], "d1", "c1"),
                  fit.key_of("S0-1", 22, 42, 2019, "P", ["rv", "close"], "d2", "c1"), fit.key_of("S0-1", 22, 43, 2019, "P", ["rv", "close"], "d1", "c1"),
                  fit.key_of("S0-1", 22, 42, 2019, "P", ["rv", "close"], "d1", "c2")):
        assert other != a


def test_params_are_printed_dart_settings_and_one_thread() -> None:
    p = fit.params(22, 42, 2019, 1)
    assert p["boosting_type"] == "dart" and p["n_estimators"] == 1471 and p["num_leaves"] == 182 and p["n_jobs"] == 1
    assert fit.params(5, 42, 2019, 1)["n_estimators"] == 634 and fit.params(5, 42, 2019, 1)["num_leaves"] == 44


def test_read_dev_never_returns_rows_after_cut(tmp_path) -> None:
    t = pd.DataFrame({"date": pd.to_datetime(["2021-12-30", "2021-12-31", "2022-01-03", "2026-03-02"]), "x": [1, 2, 3, 4]})
    t.to_parquet(tmp_path / "a.parquet")
    got = raw.read_dev(tmp_path / "a.parquet")
    assert got["date"].max() == D("2021-12-31") and len(got) == 2


def _syn_raw():
    """Синтетическое сырьё: календарь 2020 (рабочие дни), Yahoo-ряд brent (метка = день закрытия США), месячный cpi_ru (метки — начала месяцев), пустая rv_moex."""
    from types import SimpleNamespace
    cal = pd.bdate_range("2020-01-01", "2020-04-30")
    y = pd.DataFrame({"date": cal, "close": np.arange(1.0, len(cal) + 1)})
    m = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-02-03", "2020-03-02"]), "value": [1.0, 2.0, 3.0]})
    return SimpleNamespace(cal=pd.DatetimeIndex(cal), yraw={"brent": y}, mraw={"cpi_ru": m}, rvm=pd.DataFrame({"date": cal}))


def _leaks(mode: str, d: pd.Timestamp, key: str, table) -> bool:
    """Значение на d из полного сырья ≠ значению из сырья, доступного на d (усечение `raw.cut_raw`): признак заглядывает."""
    full, cut = _syn_raw(), raw.cut_raw(_syn_raw(), d)
    a = table(full, mode).set_index("date").loc[d, key]
    b = table(cut, mode).set_index("date").loc[d, key]
    return not bool(audit.same([a], [b])[0])


def test_truncation_on_synthetic_clean_rule_and_leaking_mutant_no_one_day_shift() -> None:
    """Усечение входов по d на синтетике: правило (метка < d для Yahoo; конец месяца + 30 дней для месячной макро) не зависит от недоступного; мутант «без сдвига на 1 день» (fresh) — заглядывает."""
    dates = [D("2020-02-03"), D("2020-02-14"), D("2020-03-02"), D("2020-04-01"), D("2020-04-20")]
    for d in dates:
        assert not _leaks("rule", d, "brent", raw.yahoo_table)
        assert not _leaks("rule", d, "cpi_ru", raw.macro_table)
    assert all(_leaks("fresh", d, "brent", raw.yahoo_table) for d in dates)  # мутант: значение дня d использовано в d
    assert _leaks("fresh", D("2020-02-03"), "cpi_ru", raw.macro_table)  # мутант: метка начала месяца как дата публикации
    chg = sum(_leaks("fresh", d, "brent", raw.yahoo_table) for d in dates)
    assert audit.verdict(1.0, chg, "данные")[0] == "заглядывает" and audit.verdict(1.0, 0, "данные")[0] == "чист"


def test_rule_value_is_previous_session_close() -> None:
    t = raw.yahoo_table(_syn_raw(), "rule").set_index("date")["brent"]
    cal = _syn_raw().cal
    assert np.isnan(t.iloc[0]) and (t.iloc[1:].to_numpy() == np.arange(1.0, len(cal))).all()  # на d — закрытие предыдущей сессии, не d


def _pr_syn() -> pd.DataFrame:
    d = pd.bdate_range("2014-01-02", "2021-12-31")
    return pd.DataFrame({"date": d, "ticker": "A", "tp": d + pd.offsets.BDay(5)}).query("tp <= '2021-12-31'").reset_index(drop=True)


def test_h5_window_is_gf175_window_and_not_esy1() -> None:
    """Окно S0 h5 — окно GF175 (esy 2: t⁺ ≤ 31.12.(A−3)); `spec_for(5)` (esy 1) дало бы окно длиннее на год."""
    from models_v2.gl3v.lgbm_s0 import fit5
    from models_v2.gl3v.t3 import eng
    pr = _pr_syn()
    w = fit5.window(pr, 2021)
    assert pr.loc[w, "tp"].max() <= D("2018-12-31") and pr.loc[w, "tp"].max() > D("2018-12-01")
    assert (w == eng.make_split(pr, 2021, fit5.T5.gf_spec())[0]).all()
    assert pr.loc[eng.make_split(pr, 2021, fit.spec_for(5))[0], "tp"].max() > D("2019-12-01")  # мутант схемы esy 1 — другое окно


def test_h5_test_rows_cover_anchor_and_next_year() -> None:
    from models_v2.gl3v.lgbm_s0 import fit5
    pr = _pr_syn()
    assert set(pr.loc[fit5.test_rows(pr, 2019), "date"].dt.year) == {2019, 2020}
    assert set(pr.loc[fit5.test_rows(pr, 2017), "date"].dt.year) == {2017, 2018}
    assert set(pr.loc[fit5.test_rows(pr, 2021), "date"].dt.year) == {2021}  # 2022 вне dev


def test_h5_key_changes_with_variant_seed_anchor_and_code() -> None:
    from models_v2.gl3v.lgbm_s0 import fit5
    a = fit5.key_of("S0-1", 42, 2019, ["rv"], "d", "c")
    assert a == fit5.key_of("S0-1", 42, 2019, ["rv"], "d", "c")
    assert all(a != k for k in (fit5.key_of("S0-2", 42, 2019, ["rv"], "d", "c"), fit5.key_of("S0-1", 43, 2019, ["rv"], "d", "c"), fit5.key_of("S0-1", 42, 2021, ["rv"], "d", "c"),
                                fit5.key_of("S0-1", 42, 2019, ["rv"], "d", "c2"), fit5.key_of("S0-1", 42, 2019, ["rv", "close"], "d", "c")))


def test_pdel_m17_year_known_answer_and_orientation() -> None:
    from models_v2.gl3v.lgbm_s0 import pdel
    D2 = pd.DataFrame({"date": pd.to_datetime(["2019-05-06", "2020-05-06"] * 2), "ticker": ["A", "A", "B", "B"], "rv": [1.0, 1.0, 2.0, 2.0]})
    assert pdel.m17_year(D2, D2["rv"].to_numpy()) == pytest.approx(0.0, abs=1e-12)
    f = D2["rv"].to_numpy() * 2.0  # прогноз вдвое выше факта: r = 0,5 → r − ln r − 1
    assert pdel.m17_year(D2, f, 2019) == pytest.approx(0.5 + np.log(2.0) - 1.0)
    assert pdel.m17_year(D2, D2["rv"].to_numpy() / 2.0, 2019) == pytest.approx(2.0 - np.log(2.0) - 1.0)  # перепутанная ориентация даёт другое число


def test_half_ensemble_requires_identical_keys_and_is_geometric_mean() -> None:
    from models_v2.gl3v.lgbm_h5c import rows as HR
    b = pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2019-01-03"]), "ticker": "A", "rv": 1.0, "tp": pd.NaT, "f": [1.0, 4.0]})
    c = b.assign(f=[4.0, 1.0])
    assert HR.ens_raw([b], [c])[0]["f"].tolist() == [2.0, 2.0]
    with pytest.raises(ValueError):
        HR.ens_raw([b], [c.iloc[::-1].reset_index(drop=True)])


def test_cli_h5_modes() -> None:
    assert CLI.parse(["--data-root", "x", "--known-h5"])[0] == "--known-h5"
    assert CLI.parse(["--data-root", "x", "--noexcl"])[0] == "--noexcl"
    assert CLI.parse(["--data-root", "x", "--score", "5"])[1]["score"] == 5
    assert CLI.parse(["--data-root", "x", "--fit", "S0-1", "--h", "5"])[1]["h"] == 5


def test_cli_refuses_gate_full_and_unknown() -> None:
    for a in (["--gate", "--audit"], ["--full", "--data-root", "x", "--audit"], ["--data-root", "x", "--audit", "--zzz"], ["--audit"]):
        assert CLI.parse(a)[0] is None
    mode, o = CLI.parse(["--data-root", "x", "--fit", "S0-1", "--h", "22", "--seed", "43"])
    assert mode == "--fit" and o["variant"] == "S0-1" and o["seed"] == 43 and o["h"] == 22
