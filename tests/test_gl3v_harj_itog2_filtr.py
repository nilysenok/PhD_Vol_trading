"""HARJ-ITOG2: варианты «без фильтра» при λ = 0.625 — известный ответ на руках и на синтетике движка; мутанты: замены ниже минимума остаются в «без фильтра», F = ŷ² вместо ŷ^(1/λ).
Мутант — копия модуля с одной подложенной правкой в памяти (`harj_h1.kit.load_mutant`): проверка на нём обязана упасть, на честном коде — пройти. Сети и боевых данных нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1.kit import load_mutant
from models_v2.gl3v.harj_itog.it_filtr import CATS, category
from models_v2.gl3v.harj_itog2 import i2_dannye as Dn, i2_filtr as F, i2_spec as S
from models_v2.gl3v.harj_pod import pd_dvizhok as E
from tests.s_harj_pod_kit import cell, panel

LAM, POW, EPS = 0.625, 1.0 / 0.625, 1e-10
FILTR = "models_v2.gl3v.harj_itog2.i2_filtr"


def killed(check, *args) -> bool:
    try:
        check(*args)
    except Exception:  # noqa: BLE001 — любой отказ проверки = мутант пойман
        return True
    return False


def hand() -> pd.DataFrame:
    """Бумага A: строка 0 в границах (F = 0.15^1.6), затем ŷ = 0.03 (ниже lo = 0.05), 0.3 (выше hi = 0.2), −0.1 (ŷ ≤ 0), не конечный; среднее цели 0.1 → F замены 0.1^1.6.
    Бумага B: первая же строка с заменой (предыдущего прогноза нет → значение фильтра)."""
    y = [0.15, 0.03, 0.3, -0.1, np.nan, 0.01]
    n = len(y)
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"] * 1 + ["2020-01-02"]), "ticker": ["A"] * 5 + ["B"], "rv": 0.02, "yhat": y,
                      "lo": 0.05, "hi": 0.2, "mean": 0.1})
    d["tp"] = d["date"] + pd.Timedelta(days=1)
    d["repl"] = [False, True, True, True, True, True]
    d["f"] = np.where(d["repl"], 0.1 ** POW, 0.15 ** POW)
    assert n == len(d)
    return d.assign(cat=category(d))


def check_hand(mod) -> None:
    d = hand()
    assert list(d["cat"]) == [CATS[0], CATS[2], CATS[1], CATS[3], CATS[4], CATS[2]]
    v = mod.variants(d, LAM)
    f0, m = 0.15 ** POW, 0.1 ** POW
    assert np.allclose(v["с"]["f"], d["f"])
    assert np.allclose(v["А"]["f"], [f0, 0.03 ** POW, 0.3 ** POW, m, m, 0.01 ** POW], rtol=1e-12, atol=0)  # ниже минимума и выше максимума — ŷ^(1/λ) без замены; ŷ ≤ 0 и не конечный — среднее
    assert np.allclose(v["Б"]["f"], [f0, 0.03 ** POW, 0.3 ** POW, EPS, m, 0.01 ** POW], rtol=1e-12, atol=0)  # ŷ ≤ 0 → пол 1e-10, не конечный → среднее
    assert np.allclose(v["О"]["f"], [f0, 0.05 ** POW, 0.2 ** POW, 0.05 ** POW, m, 0.05 ** POW], rtol=1e-12, atol=0)  # до ближайшей границы; ŷ ≤ 0 → lo; не конечный → среднее
    assert np.allclose(v["П"]["f"], [f0, f0, f0, f0, f0, m], rtol=1e-12, atol=0)  # последний не заменённый прогноз бумаги; у B его нет → значение фильтра


def test_variants_known_answer_lambda_0625():
    check_hand(F)


MUT = {
    "без_фильтра_оставляет_замены_ниже_минимума": ('"А": d[cols].assign(f=np.where(np.isfinite(y) & (y > 0), sq, base))', '"А": d[cols].assign(f=np.where(np.isfinite(y) & (y >= d["lo"].to_numpy()), sq, base))'),
    "F_равно_ŷ_в_квадрате": ("sq = E.to_f(np.where(np.isfinite(y), y, 0.0), lam)", "sq = np.clip(np.where(np.isfinite(y), y, 0.0) ** 2, 1e-10, None)"),
    "предыдущий_прогноз_с_заменённым": ('np.where(bad & np.isfinite(good), good, base)', 'np.where(bad & np.isfinite(good), np.roll(base, 1), base)'),
}


@pytest.mark.parametrize("tag", list(MUT))
def test_mutants_are_killed(tag):
    old, new = MUT[tag]
    assert killed(check_hand, load_mutant(FILTR, old, new, tag))


@pytest.fixture(scope="module")
def engine_rows():
    """Синтетика с известным ответом для клетки K11.Jl15-подобной (λ = 0.625, J, лаги 1 и 5): всплеск RV у AFLT; кадр движка с ŷ до фильтра."""
    c = cell(LAM, "J,lag1,lag5", "per", "5.5", "12", "T.Jl15")
    p = panel(LAM, ("jump", "jump_lag1", "jump_lag5"), end="2019-12-31", spike=("AFLT", "2019-05-02"))
    d, _ = Dn.capture(lambda: E.forecast(p, c, 5, "full"), p["date"].to_numpy())
    return d


def test_engine_variants_consistent_with_engine_series(engine_rows):
    d = engine_rows
    v = F.variants(d, LAM)
    assert d["repl"].sum() > 0, "синтетика обязана давать замены фильтром"
    assert np.allclose(v["А"]["f"], d["f_nof"], rtol=1e-12, atol=0)  # вариант «А» = ряд `f_nof` движка
    keep = ~d["repl"].to_numpy()
    assert np.allclose(E.to_f(d["yhat"].to_numpy()[keep], LAM), d["f"].to_numpy()[keep], rtol=1e-12, atol=0)  # без замены F = ŷ^(1/λ)
    assert np.allclose(v["Б"]["f"].to_numpy()[keep], d["f"].to_numpy()[keep]) and np.allclose(v["О"]["f"].to_numpy()[keep], d["f"].to_numpy()[keep])
    row = d[d["repl"]].iloc[0]
    assert row["f"] == pytest.approx(float(E.to_f(np.array([row["mean"]]), LAM)[0]), rel=1e-12)  # замена — среднее цели в шкале формы, затем ^(1/λ)


def test_counts_by_cause_sum_to_replacements(engine_rows):
    c = F.counts(engine_rows)
    assert c["замен"] == int(engine_rows["repl"].sum()) == c["выше максимума"] + c["ниже минимума (ŷ > 0)"] + c["ŷ ≤ 0"] + c["не конечен"]
    z = F.zameny_table({("full", h): engine_rows for h in S.HORIZONS} | {("dev", h): engine_rows.iloc[:0] for h in S.HORIZONS} | {("test", h): engine_rows.iloc[:0] for h in S.HORIZONS})
    assert int(z[z["окно"] == "full"].groupby("h")["замен"].sum().iloc[0]) == c["замен"]
