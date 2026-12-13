"""Р2-TST: ревизия тестов Р2-M7 (`test_gl3v_m7z_*.py`, писал автор) — основной GJR закрытия (`m7z/gjr_close_fit.py`): мутанты, которых авторские тесты не ловят.

Авторские тесты закрывают заморозку и дневной GJR; у основного ряда pytest нет совсем — только самопроверка `gjr_close --check-known` (её запуск включён сюда).
Синтетика: бары 10 минут с известной сезонностью слотов, обучение — настоящий `arch`, 1 поток. Реальные ряды не читаются.
Таблица «мутант → кто ловит» — `docs/otchety/gl3v/TEST_K2.md`.
"""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.m7 import gjr
from models_v2.gl3v.m7z import gjr_close as GC, gjr_close_fit as F, nn_close_known as NK

SLOTS = ["10:10", "10:20", "10:30", "10:40"]
SEAS = {"G": 2.0, "10:10": 1.0, "10:20": 0.5, "10:30": 0.5, "10:40": 1.5}   # множитель дисперсии слота (профиль не плоский)


# ---------- самопроверки авторов: запуск в pytest ----------
def test_check_known_gjr_close_rc0():
    assert GC.check_known() == 0


def test_check_known_nn_close_rc0():
    assert NK.check_known() == 0


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ (NN_CLOSE.md разд. 7, класс № 214, Д5): ключ кэша нейросетей M7 `run.cache_path` — только имя файла; смена spec.EPOCHS 50 → 100 "
                                       "не даёт промаха кэша — `run_nn` берёт устаревший файл. `m7/run.py` закрыт и не правился; тест станет XPASS при исправлении ключа")
def test_nn_cache_key_changes_with_epochs():
    from models_v2.gl3v.m7z import nn_close_acc as A
    r = A.repro_cache_key()
    assert r["новых запусков после EPOCHS = 100"] == r["запусков обучения при EPOCHS = 50"] and not r["путь кэша совпал"], r


# ---------- judge: каждая причина отказа отдельно, границы включены ----------
GOOD = pd.Series({"omega": 1.0, "alpha[1]": 0.1, "gamma[1]": 0.05, "beta[1]": 0.8})
START = np.array([1.0, 0.1, 0.05, 0.8]) * 1.1
VAR = 100.0


def _judge(mod, **over):
    p = GOOD.copy()
    for k, v in over.items():
        p[k.replace("_1", "[1]")] = v
    return mod.judge(p, START, VAR, 0)


def _judge_cases(mod, mp):
    assert _judge(mod) == ""
    assert _judge(mod, omega=mod.OMEGA_REL * VAR) == "параметр на границе", "ω на границе OMEGA_REL·var (≤)"
    assert _judge(mod, omega=mod.OMEGA_REL * VAR * 1.01) == ""
    assert _judge(mod, alpha_1=mod.B_PAR) == "параметр на границе", "α на границе B_PAR (≤)"
    assert _judge(mod, alpha_1=0.05, gamma_1=-0.05) == "параметр на границе", "α + γ ≤ B_PAR при α > B_PAR: отдельное условие"
    assert _judge(mod, alpha_1=0.05, gamma_1=-0.04) == ""
    assert _judge(mod, beta_1=mod.B_PAR) == "параметр на границе", "β на границе B_PAR (≤)"
    mp.setattr(mod, "PI_MAX", gjr.persistence(GOOD))
    assert mod.judge(GOOD, START, VAR, 0) == "π на границе", "π = PI_MAX — граница (≥)"
    mp.setattr(mod, "PI_MAX", gjr.persistence(GOOD) + 1e-9)
    assert mod.judge(GOOD, START, VAR, 0) == ""
    rel = float(np.max(np.abs(GOOD.values - START) / (np.abs(START) + 1e-12)))
    mp.setattr(mod, "MOVED", rel)
    assert mod.judge(GOOD, START, VAR, 0) == "решение = старту", "наибольшее относительное отличие = MOVED — «решение = старту» (≤)"
    bad = GOOD.copy()
    bad["omega"] = np.nan
    assert mod.judge(bad, START, VAR, 0) == "не сошлась", "NaN в параметрах — не сходимость"
    assert mod.judge(GOOD, START, VAR, 1) == "не сошлась"


def test_judge_every_rejection_reason_and_boundary(monkeypatch):
    _judge_cases(F, monkeypatch)


# ---------- профиль и типовые слоты: границы ----------
def _profile_boundary(mod):
    n = mod.MIN_SLOT_OBS
    tr = pd.DataFrame({"slot": ["A"] * n + ["B"] * (n - 1) + ["C"] * 400, "r": [3.0, -3.0] * (n // 2) + [4.0] * (n - 1) + [1.0] * 400})
    s = mod.profile(tr)
    m2 = float((tr["r"] ** 2).mean())
    assert abs(s["A"] - 9.0 / m2) < 1e-12, "слот ровно с MIN_SLOT_OBS барами — профиль считается (≥)"
    assert s["B"] == 1.0, "слот с MIN_SLOT_OBS − 1 баром — s = 1"
    assert abs(s["C"] - 1.0 / m2) < 1e-12


def _typical_boundary(mod):
    days = pd.date_range("2016-01-01", periods=10)
    bars = pd.concat([pd.DataFrame({"date": days, "slot": mod.FIRST}), pd.DataFrame({"date": days[:5], "slot": "10:10"})])
    assert mod.typical_slots(bars, 2016) == [mod.FIRST, "10:10"], "слот ровно в половине сессий — типовой (≥)"


def test_profile_and_typical_slots_boundaries():
    _profile_boundary(F)
    _typical_boundary(F)


# ---------- load: слот первого бара даты ----------
def _slots_known(mod, mp):
    b = pd.DataFrame({"begin": pd.to_datetime(["2020-01-02 10:00", "2020-01-02 10:10", "2020-01-02 10:20", "2020-01-03 10:10", "2020-01-03 10:20"])})
    b["date"], b["r"] = b["begin"].dt.normalize(), 1.0
    mp.setattr(mod.gjr, "load_bars", lambda tk, sc: b.copy())
    assert list(mod.load("X", "dev")["slot"]) == [mod.FIRST, "10:10", "10:20", mod.FIRST, "10:20"], "первый бар даты — FIRST (в т.ч. при позднем старте), прочие — ЧЧ:ММ"


def test_slot_of_first_bar_of_date_is_G_even_when_session_starts_late(monkeypatch):
    _slots_known(F, monkeypatch)


# ---------- step_rows: PIT, последний бар, масштаб, типовые слоты ----------
def _bars(seed=11, y0="2014-06-02", years=6, drop_last_slot_in=None):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(y0, periods=250 * years)
    rows, s2 = [], 15.0 ** 2
    for d in days:
        for k, sl in enumerate(["G"] + SLOTS):
            if sl == "10:40" and drop_last_slot_in is not None and d.year == drop_last_slot_in:
                continue
            x = np.sqrt(s2 * SEAS[sl]) * rng.standard_normal()
            rows.append((d, sl, x))
            s2 = 6.0 + (0.06 + 0.08 * (x < 0)) * x ** 2 / SEAS[sl] + 0.85 * s2
    b = pd.DataFrame(rows, columns=["date", "slot", "r"])
    return b


def _alt(b, t0):
    r = b["r"].to_numpy().copy()
    late = (b["date"] > t0).to_numpy()
    r[late & (b["slot"] == "10:20").to_numpy()] *= 4.0     # слот-специфичная правка после t0 меняет профиль, если он видит будущее
    r[late] *= 1.5
    return b.assign(r=r)


def _rev_year(b, Y):
    r = b["r"].to_numpy().copy()
    m = (b["date"].dt.year >= Y).to_numpy()
    r[m] = r[m][::-1]
    return b.assign(r=r)


PAR = ("omega", "alpha[1]", "gamma[1]", "beta[1]", "pi", "K")


def _step_checks(mod, Y=2018, t0="2018-06-15"):
    b = _bars()
    base, flag, last_p = mod.step_rows(b, "T", Y)
    assert flag["status"] == "ok" and flag["n_fit"] == int((b["date"] <= f"{Y - 1}-12-31").sum())
    alt, _, _ = mod.step_rows(_alt(b, pd.Timestamp(t0)), "T", Y)
    keep = base["date"] <= pd.Timestamp(t0)
    for h in (1, 5, 22):
        assert np.array_equal(base.loc[keep, f"f{h}"], alt.loc[alt["date"] <= pd.Timestamp(t0), f"f{h}"]), f"f{h} даты ≤ t0 зависит от баров после t0"
    _, flag3, _ = mod.step_rows(_rev_year(b, Y), "T", Y)
    assert all(flag[k] == flag3[k] for k in PAR), "профиль / параметры / типовые слоты шага зависят от данных года шага"
    d0 = pd.Timestamp(t0)
    b2 = b.copy()
    i = b2.index[b2["date"] == d0][-1]
    b2.loc[i, "r"] *= 6.0                                  # последний бар даты t0
    chg, _, _ = mod.step_rows(b2, "T", Y)
    assert chg.loc[chg["date"] == d0, "f1"].iloc[0] != base.loc[base["date"] == d0, "f1"].iloc[0], "прогноз даты t не зависит от последнего бара t"
    day = b[b["date"].dt.year == Y].assign(q=lambda x: x["r"] ** 2).groupby("date")["q"].sum() / gjr.SCALE ** 2
    ratio = float(base["f1"].mean() / day.reindex(base["date"]).mean())   # процесс сгенерирован той же моделью: средний прогноз ≈ средняя реализация (seed 11: 0,94)
    assert 0.8 < ratio < 1.2, f"масштаб прогноза: mean f1 / mean Σr²/SCALE² = {ratio:.3g} (деление на SCALE², нормировка r/√s)"


def test_step_rows_pit_last_bar_and_scale_on_synthetic_gjr():
    _step_checks(F)


def _k_known(mod):
    b = _bars(drop_last_slot_in=2018)
    _, flag, _ = mod.step_rows(b, "T", 2018)
    assert flag["status"] == "ok" and flag["K"] == 5, f"типовые слоты — по году Y−1 (5 слотов), не по году шага (там 4): K = {flag['K']}"


def test_typical_slots_taken_from_previous_year_not_step_year():
    _k_known(F)
