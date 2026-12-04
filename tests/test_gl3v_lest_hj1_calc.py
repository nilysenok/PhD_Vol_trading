"""LEST HJ1: расчёт ступеней на синтетике с известным ответом. Независимая реализация (numpy lstsq, окна и ln вручную) воспроизводит прогноз ступени; PIT — будущие цели не меняют прошлые прогнозы;
мутанты (подмена исходника): «закрыто + 1» (обучение на год позже), защита снята, J подменён нулём; граница окна 2025 — отказ при дате или цели позже."""
from __future__ import annotations

import inspect
import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lest_hj1 import calc, spec as S
from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1s7 import calc as C7


def mutate(module, *pairs):
    """Копия модуля с подменами (old, new) в исходнике (мутант); каждая подмена обязана найтись ровно один раз; относительные импорты работают через __package__."""
    src = inspect.getsource(module)
    for old, new in pairs:
        assert src.count(old) == 1, f"в исходнике {src.count(old)} вхождений {old!r}"
        src = src.replace(old, new)
    mod = types.ModuleType(module.__name__ + "_mut")
    mod.__package__, mod.__file__ = module.__package__, module.__file__
    exec(compile(src, module.__file__, "exec"), mod.__dict__)
    return mod


def synth_panel(seed: int = 0, tickers=("AAA", "BBB", "CCC"), end: str = "2023-06-30") -> pd.DataFrame:
    rng, dates, parts = np.random.default_rng(seed), pd.bdate_range("2013-03-01", end), []
    for t in tickers:
        ln = np.zeros(len(dates))
        for i in range(1, len(dates)):
            ln[i] = 0.7 * ln[i - 1] + rng.normal(0, 0.4)
        j = np.abs(rng.normal(0, 2e-5, len(dates))) + 1e-7
        df = pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(-8 + ln), "jump": j, "jump_annualized": 252 * j, "jump_lag1": np.roll(j, 1), "jump_lag5": np.roll(j, 5), "jump_lag22": np.roll(j, 22)})
        df["y1"], df["tp1"] = (df["rv"] * (df["jump"] / 1e-5) ** 0.3).shift(-1), df["date"].shift(-1)  # цель зависит от J_t: скачок несёт информацию (известный ответ)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def ref_forecast(p: pd.DataFrame, st: S.Step, anchor: int) -> pd.Series:
    """Независимый прогноз ln f на тестовых датах якоря: МНК numpy по парам с датой ≤ 31.12.(anchor − 2), окна d, w, m и ln J вручную, + σ̂²/2 с n − p."""
    g = p.groupby("ticker", sort=False)["rv"]
    d, w, m = p["rv"], g.transform(lambda x: x.rolling(5).mean()), g.transform(lambda x: x.rolling(22).mean())
    comp = {"d": np.log(d), "w": np.log(w), "m": np.log(m)}
    cols = [sum(comp[c] for c in grp) for grp in st.groups] + [np.log(p["jump"].clip(lower=1e-10))]
    X = np.column_stack(cols)
    ok = np.isfinite(np.column_stack(list(comp.values()))).all(axis=1) & p["y1"].notna().to_numpy()  # маска как у базы: полные окна d, w, m у любой ступени
    tr = ok & (p["date"] <= pd.Timestamp(anchor - 2, 12, 31)).to_numpy()
    y = np.log(p["y1"].to_numpy() + 1e-10)
    Z = np.column_stack([X[tr], np.ones(tr.sum())])
    b, *_ = np.linalg.lstsq(Z, y[tr], rcond=None)
    s2 = float(((y[tr] - Z @ b) ** 2).sum() / (tr.sum() - Z.shape[1]))
    te = ok & (p["date"].dt.year == anchor).to_numpy()
    return pd.Series(np.column_stack([X[te], np.ones(te.sum())]) @ b + s2 / 2, index=pd.MultiIndex.from_arrays([p.loc[te, "date"], p.loc[te, "ticker"]]))


@pytest.fixture(scope="module")
def panel():
    return synth_panel()


@pytest.mark.parametrize("name", ["DW", "E2", "DJ", "WM"])
def test_forecast_equals_independent_reference_known_answer(panel, name):
    st = S.by_name(name)
    fr = calc.forecast(panel, st, "dev")
    for anchor in (2017, 2019):  # 2017 — модель якоря 2017 прогнозирует 2017 и 2018; 2019 — своя модель
        mine = fr[fr["step"] == anchor].set_index(["date", "ticker"])["lnf"]
        ref = ref_forecast(panel, st, anchor)
        assert len(mine) == len(ref) > 500
        assert np.abs(mine.reindex(ref.index).to_numpy() - ref.to_numpy()).max() < 1e-9


def test_x_of_ewma_equals_pandas_and_last_column_is_ln_j(panel):
    st = S.by_name("G80")
    X, ok = calc.x_of(panel, st)
    e = panel.groupby("ticker", sort=False)["rv"].transform(lambda x: x.ewm(alpha=0.2, adjust=True).mean()).to_numpy()
    assert np.allclose(X[ok, 0], np.log(e[ok]), rtol=0, atol=1e-12)
    assert np.array_equal(X[:, -1], feat.lg(panel["jump"].to_numpy())) and X.shape[1] == 2


@pytest.mark.parametrize("name", [s.name for s in S.ALL])
def test_every_step_carries_jump_as_last_regressor(panel, name):
    """Скачок на каждой ступени (Ж-323, мутация № 227 а): последний столбец — ln J_t, число наклонов = групп + 1."""
    st = S.by_name(name)
    X, ok = calc.x_of(panel, st)
    assert np.array_equal(X[:, -1], feat.lg(panel["jump"].to_numpy())) and X.shape[1] == len(st.groups) + 1 and st.flags["J"] and st.params == X.shape[1] + 2


def test_x_of_e2_is_sum_of_three_logs_bitwise_with_t1s7(panel):
    from models_v2.gl3v.t1s7 import spec as S7
    X, ok = calc.x_of(panel, S.by_name("E2"))
    X7, ok7 = C7.x_of(panel, S7.Spec(1, "dwm_sum", None, "pool", 0, True, True, ("KL0",), 2))
    assert np.array_equal(X, X7) and np.array_equal(ok, ok7)


# ---- PIT: оценка шага использует только закрытые пары ---------------------------------------------------------------------------------------------------------------
def _perturbed(panel, from_date: str) -> pd.DataFrame:
    q = panel.copy()
    late = q["date"] >= pd.Timestamp(from_date)
    q.loc[late, "y1"] = q.loc[late, "y1"] * 3.0
    return q


def _lnf(module, p, name="DW"):
    fr = module.forecast(p, S.by_name(name), "dev")
    return fr.set_index(["date", "ticker"])["lnf"]


def test_future_targets_do_not_change_past_forecasts(panel):
    """Якорь 2017 (обучение — даты ≤ 31.12.2015): цели с датой ≥ 01.01.2016 меняются — прогнозы 2017–2018 те же побитно; прогнозы 2019+ (якорь 2019) меняются."""
    base, pert = _lnf(calc, panel), _lnf(calc, _perturbed(panel, "2016-01-01"))
    early = base.index.get_level_values("date") < pd.Timestamp(2019, 1, 1)
    assert np.array_equal(base[early].to_numpy(), pert[early].to_numpy())
    assert not np.allclose(base[~early].to_numpy(), pert[~early].to_numpy())


def test_mutant_closed_plus_one_is_caught_by_guard_and_by_perturbation(panel):
    shift = ("return H11.train_rows(pr, cfg, a)", "return H11.train_rows(pr, cfg, a + 1)")
    plus1 = mutate(calc, shift)
    with pytest.raises(Exception, match="не раньше 1 января"):  # защита: цель обучающей пары в январе года якоря
        plus1.forecast(panel, S.by_name("DW"), "dev")
    both = mutate(calc, shift, (">= pd.Timestamp(a, 1, 1)", ">= pd.Timestamp(a + 9, 1, 1)"))  # и защита снята — ловит перестановка будущих целей
    base, pert = _lnf(both, panel), _lnf(both, _perturbed(panel, "2016-01-01"))
    early = base.index.get_level_values("date") < pd.Timestamp(2019, 1, 1)
    assert not np.array_equal(base[early].to_numpy(), pert[early].to_numpy())


def test_mutant_j_replaced_by_zero_is_caught(panel):
    zero = mutate(calc, ("return np.column_stack(cols + [X[:, 3]]), ok", "return np.column_stack(cols + [np.zeros(len(X))]), ok"))
    st = S.by_name("DW")
    ref = ref_forecast(panel, st, 2017)
    mine = _lnf(zero, panel)
    mine = mine[mine.index.get_level_values("date").year == 2017].reindex(ref.index)
    assert np.abs(mine.to_numpy() - ref.to_numpy()).max() > 1e-3  # вложение: при подмене J нулём прогноз расходится с эталоном
    honest = _lnf(calc, panel)
    honest = honest[honest.index.get_level_values("date").year == 2017].reindex(ref.index)
    assert np.abs(honest.to_numpy() - ref.to_numpy()).max() < 1e-9


# ---- окно: 2026 не открывается ---------------------------------------------------------------------------------------------------------------------------------------
def test_check_window_refuses_date_or_target_after_2025():
    ok = pd.DataFrame({"date": pd.to_datetime(["2025-12-30"]), "tp": pd.to_datetime(["2025-12-31"])})
    calc.check_window(ok, "full")
    with pytest.raises(calc.WindowError):
        calc.check_window(ok.assign(date=pd.to_datetime(["2026-01-02"])), "full")
    with pytest.raises(calc.WindowError):
        calc.check_window(ok.assign(tp=pd.to_datetime(["2026-01-05"])), "full")
    with pytest.raises(calc.WindowError):
        calc.check_window(ok.assign(date=pd.to_datetime(["2022-01-03"])), "dev")


def test_load_panel_refuses_panel_with_2026_rows(monkeypatch):
    bad = synth_panel(end="2026-02-27")
    monkeypatch.setattr(calc, "_PANELS", {})
    monkeypatch.setattr(calc.data, "load", lambda *a, **k: bad)
    with pytest.raises(calc.WindowError):
        calc.load_panel("full")


def test_mutant_without_window_check_lets_2026_through(monkeypatch):
    nocheck = mutate(calc, ('check_window(p, scope, ("date", "tp1", "tp5", "tp22"))', "pass"))
    bad = synth_panel(end="2026-02-27")
    monkeypatch.setattr(nocheck, "_PANELS", {})
    monkeypatch.setattr(nocheck.data, "load", lambda *a, **k: bad)
    assert nocheck.load_panel("full")["date"].max() > pd.Timestamp("2025-12-31")  # без проверки 2026 прошёл бы — тест выше это ловит


def test_series_of_dev_ends_2021_and_target_after_cut_is_refused(panel):
    out = calc.series_of(S.by_name("E2"), "dev", synth_panel(end="2021-12-31"))
    with pytest.raises(calc.WindowError):  # панель длиннее окна: цель последней строки 2021 лежит в 2022 — отказ, а не молчаливая обрезка
        calc.series_of(S.by_name("E2"), "dev", panel)
    assert pd.to_datetime(out["date"]).dt.year.min() == 2017 and pd.to_datetime(out["date"]).max() <= pd.Timestamp("2021-12-31")
    assert list(out.columns) == ["date", "ticker", "rv", "f", "tp"] and (out["f"] > 0).all()
