"""LEST HJ5: «закрыто + 1» в переоценке. Модель якоря a обучается на парах с целью, закрытой до 1 января года a (дата ≤ 31.12.(a − 2)); цели пар позже границы прогнозы не меняют.
Мутант «закрыто + 1» (обучение по датам года a − 1, их t⁺ уже в году a) ловится `calc.pit_problems` и сверкой прогнозов. Тесты считают только записанные ступени (S1, DW), не новые."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lest_hj5 import calc, spec as S
from models_v2.gl3v.upr11 import harj as H11


@pytest.fixture(scope="module")
def panel_dev():
    return H11.panel("dev")


@pytest.fixture(scope="module")
def panel_full():
    return calc.Engine().panel("full")


def mutant_rows(pr, cfg, a):
    """Мутант: обучение — все пары с датой раньше года a (последний год включён: его цели частично в году a)."""
    return pr.index[pr["date"].dt.year < a].to_numpy(), pd.Timestamp(a - 1, 12, 31)


@pytest.mark.parametrize("k", [1, 2])
def test_honest_training_has_no_problems_on_dev_and_full(panel_dev, panel_full, k):
    assert calc.pit_problems(panel_dev, k) == [] and calc.pit_problems(panel_full, k) == []


@pytest.mark.parametrize("k", [1, 2])
def test_mutant_closed_plus_one_is_caught_by_pit_check(panel_dev, k, monkeypatch):
    monkeypatch.setattr(H11, "train_rows", mutant_rows)
    bad = calc.pit_problems(panel_dev, k)
    assert bad and all("граница — 1 января" in b for b in bad)


def test_pit_check_is_on_the_real_forecast_path(panel_dev, monkeypatch):
    """Расчёт сырого ряда с мутантом обучения отказывает до счёта (`Engine.raw`), а не молча считает."""
    eng = calc.Engine()
    eng.panels["dev"] = panel_dev
    monkeypatch.setattr(H11, "train_rows", mutant_rows)
    with pytest.raises(SystemExit, match="закрыто \\+ 1"):
        eng.raw("DW", "dev")


def forecast_by_year(panel, cfg):
    s = H11.series_of(cfg, "dev", p=panel)
    return s.groupby(s["date"].dt.year)["f"].apply(lambda x: x.to_numpy()).to_dict()


@pytest.mark.parametrize("group", ["S1", "DW"])
def test_future_targets_do_not_change_earlier_forecasts_and_mutant_is_caught(panel_dev, group, monkeypatch):
    """Цели пар с датой ≥ 2018 искажены: прогнозы 2017–2020 (якоря на данных до 2018) не меняются, год 2021 меняется (контроль действия). Мутант «закрыто + 1» меняет безопасные годы."""
    cfg = S.cfg_of(group)
    p2 = panel_dev.copy()
    late = (p2["date"] >= pd.Timestamp(2018, 1, 1)).to_numpy()
    p2.loc[late, f"y{S.H}"] = p2.loc[late, f"y{S.H}"] * 3.0
    a, b = forecast_by_year(panel_dev, cfg), forecast_by_year(p2, cfg)
    safe = (2017, 2018, 2019, 2020) if cfg.k == 2 else (2017, 2018, 2019)
    for y in safe:
        assert np.array_equal(a[y], b[y]), (group, y)
    assert not np.array_equal(a[2021], b[2021])
    monkeypatch.setattr(H11, "train_rows", mutant_rows)
    am, bm = forecast_by_year(panel_dev, cfg), forecast_by_year(p2, cfg)
    assert any(not np.array_equal(am[y], bm[y]) for y in safe), "мутант «закрыто + 1» не пойман"


def test_training_targets_closed_before_first_test_day(panel_dev):
    pr = data.pairs(panel_dev, S.H)
    cfg = calc._cfg()
    for a in (2017, 2019, 2021):
        tr, _ = H11.train_rows(pr, cfg, a)
        assert pr.loc[tr, "tp"].max() < pd.Timestamp(a, 1, 1) and pr.loc[tr, "date"].max() <= pd.Timestamp(a - 2, 12, 31)


def test_new_steps_use_declared_anchors():
    assert H11.anchors_in(2, S.DEV_YEARS) == [2017, 2019, 2021] and H11.anchors_in(2, S.FULL_YEARS) == [2017, 2019, 2021, 2023, 2025]
