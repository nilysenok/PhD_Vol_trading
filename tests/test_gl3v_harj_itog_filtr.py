"""HARJ-ITOG: «без фильтра» действительно без замен; варианты А и Б; причины замен; на синтетике с известным ответом."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog import it_filtr as F, it_spec as S, it_synth as SY
from models_v2.gl3v.harj_k3 import k3_dvizhok as D


def hand() -> pd.DataFrame:
    """Четыре строки: ŷ = −0.1 (замена, ŷ ≤ 0), 0.0, 0.3 (выше максимума, замена), nan; среднее цели 0.1 → F замены 0.01."""
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"] * 4), "ticker": list("ABCD"), "rv": [0.02] * 4, "tp": pd.to_datetime(["2020-01-03"] * 4),
                      "yhat": [-0.1, 0.0, 0.3, np.nan], "lo": [0.05] * 4, "hi": [0.2] * 4})
    d["repl"] = [True, True, True, True]
    d["f"] = 0.1 ** 2
    d["cat"] = F.category(d)
    return d


def test_categories_and_variants_known_answer():
    d = hand()
    assert list(d["cat"]) == [F.CATS[3], F.CATS[3], F.CATS[1], F.CATS[4]]
    v = F.variants(d)
    assert np.allclose(v["с"]["f"], 0.01)
    assert np.allclose(v["А"]["f"], [0.01, 0.01, 0.09, 0.01])  # ŷ ≤ 0 и nan — среднее; ŷ = 0.3 — без замены
    assert np.allclose(v["Б"]["f"], [0.01, S_EPS, 0.09, 0.01])  # ŷ = −0.1 → ŷ² = 0.01 (без замены), ŷ = 0 → пол, nan — единственная замена


S_EPS = 1e-10


def test_mutant_filter_left_in_variant():
    """Мутант «вариант без фильтра на деле с фильтром» ловится: на строке выше максимума F обязан быть ŷ², а не среднее."""
    d = hand()
    mutant = d["f"].to_numpy()
    assert not np.isclose(mutant[2], 0.3 ** 2) and np.isclose(F.variants(d)["Б"]["f"].iloc[2], 0.3 ** 2)


def test_synthetic_engine_variants():
    """Панель известного закона: одна строка 2019 года с выбросом признака даёт ŷ > hi: фильтр заменяет, вариант Б — нет; остальные строки совпадают."""
    p = SY.panel()
    i = p.index[(p["ticker"] == "AFLT") & (p["date"] == "2019-06-14")][0]
    p.loc[i, "rv"] = p.loc[i, "rv"] * 400.0  # день t: выброс в d (и в w, m следующих дней)
    d = F.raw_forecast(p, S.SELECTED, 1, "full")
    assert d["repl"].sum() >= 1 and (d["cat"] != F.CATS[0]).sum() == d["repl"].sum()
    v = F.variants(d)
    hit = d["repl"].to_numpy() & (d["cat"] == F.CATS[1]).to_numpy()
    assert hit.any()
    assert np.allclose(v["Б"]["f"].to_numpy()[hit], np.clip(d["yhat"].to_numpy()[hit] ** 2, 1e-10, None))
    assert not np.allclose(v["с"]["f"].to_numpy()[hit], v["Б"]["f"].to_numpy()[hit])
    assert np.allclose(v["Б"]["f"].to_numpy()[~d["repl"].to_numpy()], v["с"]["f"].to_numpy()[~d["repl"].to_numpy()])
    # движок не изменён обёрткой: ряд равен прямому вызову
    fr, _ = D.forecast(p, S.SELECTED, 1, "full")
    assert np.array_equal(fr["f"].to_numpy(), d["f"].to_numpy()) and np.array_equal(fr["repl"].to_numpy(), d["repl"].to_numpy())


def test_counts_by_year_sum_equals_repl():
    d = hand().assign(date=pd.to_datetime(["2019-05-01", "2019-06-01", "2021-01-04", "2025-12-30"]))
    c = F.counts(d)
    assert int(c.loc[2019, "замен"]) == 2 and int(c["замен"].sum()) == int(d["repl"].sum())
    assert list(c.index) == list(S.YEARS)
    with pytest.raises(AssertionError):
        assert int(c["замен"].sum()) == int(d["repl"].sum()) - 1
