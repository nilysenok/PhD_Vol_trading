"""HARJ-ITOG, два мутанта по существу (числом, не сверкой с сохранёнными файлами) на синтетике с известным ответом; сети и боевых данных нет.
1) «число теста 2019 в таблице = срез общего ряда вместо отдельного прогона» (`it_tabl2.t2019`): на панели закона A/B отдельный прогон 2019 даёт ≈ 0, срез общего ряда (якорь 2019 учится на парах с целью в 2018) —
   заметно больше; таблица обязана нести число отдельного прогона, заново посчитанное тестом.
2) «замены ниже минимума (ŷ > 0) остаются в вариантах без фильтра А и Б» (`it_filtr.variants`): на строке с 0 < ŷ < lo оба варианта обязаны вернуть ŷ² (с фильтром — среднее), а не замену.
Каждый мутант — копия модуля с одной подложенной правкой в памяти (`harj_h1.kit.load_mutant`): проверка на нём обязана упасть, на честном коде — пройти."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1.kit import load_mutant
from models_v2.gl3v.harj_itog import it_filtr as F, it_metr as M, it_spec as S, it_synth as SY, it_t2019 as T, it_tabl2 as T2
from models_v2.gl3v.harj_k3 import k3_dvizhok as D

TABL2, FILTR = "models_v2.gl3v.harj_itog.it_tabl2", "models_v2.gl3v.harj_itog.it_filtr"
EPS = 1e-10
LABEL = {"sel": "выбранная", "f26": "формула 2.6 по тикерам"}
SPEC = {"sel": S.SELECTED, "f26": S.FORMULA26}


def killed(check, *args) -> bool:
    try:
        check(*args)
    except Exception:  # noqa: BLE001 — любой отказ проверки (AssertionError или ошибка расчёта на мутанте) = мутант пойман
        return True
    return False


# ---------- мутант 1: тест 2019 в таблице ----------

@pytest.fixture(scope="module")
def panel():
    return SY.panel()


@pytest.fixture(scope="module")
def common(panel):
    """Общие ряды full трёх версий (`ex` — тот же ряд выбранной: отдельного прогона у точной версии нет)."""
    z = {(n, h, "full"): D.forecast(panel, st, h, "full")[0] for n, st in SPEC.items() for h in S.HORIZONS}
    z.update({("ex", h, "full"): z[("sel", h, "full")] for h in S.HORIZONS})
    return z


def check_t2019_table(mod, p, Z) -> None:
    """Число теста 2019 в таблице и в `res` = М17 отдельного прогона (считает тест сам через `it_t2019.run`); общий ряд — справочно, и он другой."""
    tab, res, _, frames = mod.t2019(p, Z)
    for name, st in SPEC.items():
        for h in S.HORIZONS:
            sep_fr, _ = T.run(p, st, h)
            sep = M.m17_of(sep_fr, years=[S.TEST_YEAR])
            com = M.m17_of(T.slice_of_common(Z[(name, h, "full")]), years=[S.TEST_YEAR])
            assert sep < 1e-3 and 2.0 * sep < com, "синтетика не различает отдельный прогон и срез общего ряда"
            r = tab[(tab["версия"] == LABEL[name]) & (tab["h"] == h)].iloc[0]
            assert r["М17_2019_отдельный_прогон"] == pytest.approx(sep, rel=1e-9, abs=0.0)
            assert r["М17_2019_общий_ряд_справочно"] == pytest.approx(com, rel=1e-9, abs=0.0)
            assert res[(name, h)]["test"] == pytest.approx(sep, rel=1e-9, abs=0.0)
            assert r["разность_с_общим_рядом_%"] == pytest.approx(100.0 * (sep / com - 1.0), rel=1e-9)
            assert r["разность_с_общим_рядом_%"] < -50.0 and not r["гипотеза_в_пределах_1%"]
            pd.testing.assert_frame_equal(frames[(name, h)], sep_fr)  # кадр — отдельный прогон (2018 и 2019), не срез общего ряда
            assert set(pd.to_datetime(frames[(name, h)]["date"]).dt.year) == {S.VAL_YEAR, S.TEST_YEAR}


def test_t2019_table_carries_separate_run_number(panel, common):
    check_t2019_table(T2, panel, common)


MUT1 = {
    "число_общего_ряда": ("tst, val = M.m17_of(fr, years=[S.TEST_YEAR]), M.m17_of(fr, years=[S.VAL_YEAR])", "tst, val = com, M.m17_of(fr, years=[S.VAL_YEAR])"),
    "кадр_срезом": ("                fr, info = T.run(p, SPECS[name], h)", "                fr, info = T.run(p, SPECS[name], h)\n                fr = T.slice_of_common(Z[(name, h, 'full')])"),
}


@pytest.mark.parametrize("tag", list(MUT1))
def test_mutant_t2019_is_slice_of_common_series(panel, common, tag):
    old, new = MUT1[tag]
    assert killed(check_t2019_table, load_mutant(TABL2, old, new, tag), panel, common)


# ---------- мутант 2: замены ниже минимума в вариантах без фильтра ----------

def hand_below_min() -> pd.DataFrame:
    """ŷ = 0.03 и 0.001 (0 < ŷ < lo = 0.05: замена фильтром), 0.3 (выше hi = 0.2), −0.1 (ŷ ≤ 0); среднее цели 0.2 → F замены 0.04."""
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"] * 4), "ticker": list("ABCD"), "rv": [0.02] * 4, "tp": pd.to_datetime(["2020-01-03"] * 4),
                      "yhat": [0.03, 0.001, 0.3, -0.1], "lo": [0.05] * 4, "hi": [0.2] * 4, "repl": [True] * 4, "f": 0.2 ** 2})
    return d.assign(cat=F.category(d))


def check_hand(mod) -> None:
    d = hand_below_min()
    assert list(d["cat"]) == [F.CATS[2], F.CATS[2], F.CATS[1], F.CATS[3]]
    v = mod.variants(d)
    assert np.allclose(v["с"]["f"], 0.04)
    assert np.allclose(v["А"]["f"], [0.03 ** 2, 0.001 ** 2, 0.3 ** 2, 0.04])  # ниже минимума и выше максимума — ŷ², без замены; ŷ ≤ 0 — среднее
    assert np.allclose(v["Б"]["f"], [0.03 ** 2, 0.001 ** 2, 0.3 ** 2, 0.1 ** 2])  # без замен совсем: и ŷ = −0.1 → ŷ²


@pytest.fixture(scope="module")
def engine_rows(panel):
    """Панель с провалом RV на 11 недель у одной бумаги: признаки ниже всего обучения → ŷ > 0, но ниже lo (замена фильтром). Строки движка по h = 1, 22."""
    p, m = panel.copy(), (panel["ticker"] == "AFLT") & (panel["date"] >= "2019-05-01") & (panel["date"] <= "2019-07-15")
    p.loc[m, "rv"] = p.loc[m, "rv"] * 1e-3
    return {h: F.raw_forecast(p, S.SELECTED, h, "full") for h in (1, 22)}


def check_engine(mod, d: pd.DataFrame, h: int) -> None:
    low = (d["cat"] == F.CATS[2]).to_numpy()
    assert low.sum() > 50 and d["repl"].to_numpy()[low].all() and (d["yhat"].to_numpy()[low] > 0).all()
    v = mod.variants(d)
    sq = np.clip(d["yhat"].to_numpy() ** 2, EPS, None)
    for k in ("А", "Б"):
        assert np.allclose(v[k]["f"].to_numpy()[low], sq[low], rtol=1e-12, atol=0.0), f"вариант {k}: на строках ниже минимума F обязан быть ŷ²"
        assert not np.allclose(v[k]["f"].to_numpy()[low], d["f"].to_numpy()[low])  # а не замена фильтра
    # число: М17 варианта А = М17 кадра, где F = ŷ² на всех строках с ŷ > 0 (считает тест сам), и оно отличается от М17 «с фильтром»
    y = d["yhat"].to_numpy()
    own = d[["date", "ticker", "rv", "tp"]].assign(f=np.where(np.isfinite(y) & (y > 0), sq, d["f"].to_numpy()))
    want, got = M.m17_of(own, "full"), M.m17_of(v["А"], "full")
    assert got == pytest.approx(want, rel=1e-12, abs=0.0) and got != pytest.approx(M.m17_of(v["с"], "full"), rel=1e-9)


def test_variants_return_squared_forecast_below_minimum(engine_rows):
    check_hand(F)
    for h, d in engine_rows.items():
        check_engine(F, d, h)


LO = 'd["lo"].to_numpy()'
MUT2 = {
    "А": ("np.where(np.isfinite(y) & (y > 0), sq, base)", f"np.where(np.isfinite(y) & (y > 0) & (y >= {LO}), sq, base)"),
    "Б": ("np.where(np.isfinite(y), sq, base)", f"np.where(np.isfinite(y) & (y >= {LO}), sq, base)"),
}


@pytest.mark.parametrize("tag", list(MUT2))
def test_mutant_below_minimum_replacements_stay_in_variants(engine_rows, tag):
    old, new = MUT2[tag]
    mut = load_mutant(FILTR, old, new, "bm" + tag)
    assert killed(check_hand, mut), "ловит ручная строка 0 < ŷ < lo"
    assert all(killed(check_engine, mut, d, h) for h, d in engine_rows.items()), "ловит и ряд движка на синтетической панели"
