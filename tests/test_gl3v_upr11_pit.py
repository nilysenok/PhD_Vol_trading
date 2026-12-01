"""UPR11 G5: «закрыто + 1» в переоценке. Модель якоря a обучается на парах, чьи цели закрыты до первого дня теста года a; цели пар позже границы обучения прогноз не меняют.
Мутант: обучение по парам года a − 1 (их t⁺ уже в году a) — тест обязан упасть (на утверждении о границе и на сверке прогнозов)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.upr11 import harj, spec as S

CFG = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})


@pytest.fixture(scope="module")
def panel_dev():
    return harj.panel("dev")


def mutant_rows(pr, cfg, a):
    """Мутант: обучение — все пары с датой раньше года a (последний год включён, его t⁺ частично в году a)."""
    return pr.index[pr["date"].dt.year < a].to_numpy(), pd.Timestamp(a - 1, 12, 31)


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("a", [2017, 2018, 2019, 2020, 2021])
def test_training_targets_closed_before_first_test_day(panel_dev, h, a):
    pr = data.pairs(panel_dev, h)
    tr, _ = harj.train_rows(pr, CFG, a)
    assert len(tr) and pr.loc[tr, "tp"].max() < pd.Timestamp(a, 1, 1) and pr.loc[tr, "date"].max() < pd.Timestamp(a - 1, 1, 1)


@pytest.mark.parametrize("h", [1, 5])
def test_mutation_closed_plus_one_breaks_the_boundary(panel_dev, h):
    pr = data.pairs(panel_dev, h)
    tr, _ = mutant_rows(pr, CFG, 2019)
    assert pr.loc[tr, "tp"].max() >= pd.Timestamp(2019, 1, 1)  # мутация действует: есть пары с целью в тестовом году


def forecast_by_year(panel, cell, cfg):
    s = harj.series_of(cfg, "dev", p=panel)
    return s.groupby(s["date"].dt.year)["f"].apply(lambda x: x.to_numpy()).to_dict()


@pytest.mark.parametrize("cell", ["HJ1", "HJ5"])
def test_future_targets_do_not_change_earlier_forecasts_and_closed_plus_one_mutant_is_caught(panel_dev, cell, monkeypatch):
    """Цели пар с датой ≥ 2018 искажены: прогнозы лет, чей якорь обучается на парах до 2018 (2017, 2018 для k = 2 и k = 1; для k = 1 — также 2019), не меняются; год 2021 меняется (контроль действия)."""
    h, cfg = S.cell_h(cell), S.BASE[cell]
    p2 = panel_dev.copy()
    late = (p2["date"] >= pd.Timestamp(2018, 1, 1)).to_numpy()
    p2.loc[late, f"y{h}"] = p2.loc[late, f"y{h}"] * 3.0
    a, b = forecast_by_year(panel_dev, cell, cfg), forecast_by_year(p2, cell, cfg)
    safe = (2017, 2018, 2019) if cfg.k == 1 else (2017, 2018, 2019, 2020)  # якорь a обучается на датах года < a − 1: k = 1 — год y; k = 2 — якоря 2017 и 2019 (оба обучены на датах до 2018)
    for y in safe:
        assert np.array_equal(a[y], b[y]), (cell, y)
    assert not np.array_equal(a[2021], b[2021])  # искажение достигает прогнозов, когда обучение его видит
    monkeypatch.setattr(harj, "train_rows", mutant_rows)
    am, bm = forecast_by_year(panel_dev, cell, cfg), forecast_by_year(p2, cell, cfg)
    assert any(not np.array_equal(am[y], bm[y]) for y in safe), "мутант «закрыто + 1» не пойман: прогнозы безопасных лет не изменились"


def test_anchor_schedule_is_declared_and_dev_reestimations():
    assert harj.anchors_in(2, S.DEV_YEARS) == [2017, 2019, 2021] and harj.anchors_in(1, S.DEV_YEARS) == [2017, 2018, 2019, 2020, 2021]
    assert harj.anchors_in(3, S.DEV_YEARS) == [2017, 2020] and harj.anchors_in(9, S.DEV_YEARS) == [2017] and harj.anchors_in(9, S.FULL_YEARS) == [2017]
