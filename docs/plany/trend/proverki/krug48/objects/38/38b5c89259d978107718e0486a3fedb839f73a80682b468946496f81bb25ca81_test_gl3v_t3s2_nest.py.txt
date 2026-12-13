"""Р5-SIMPLGB: вложение и механика кандидатов. Состояние без упрощений даёт побитно прогноз `US.L4`; подмножество признаков и расписание
переобучения действуют; блок ранней остановки не входит в обучение. Читает панель, в сеть и в боевой реестр не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import fit as F, spec as S


@pytest.fixture(scope="module")
def l4():
    d = pd.read_parquet(S.paths("L4", "dev")[0])
    return d[d["date"].dt.year.isin([2018, 2019])].sort_values(["date", "ticker"]).reset_index(drop=True)


def test_state_without_simplification_equals_l4_bitwise(l4):
    fc, meta, cols = F.forecast(S.state_dict(), 42, (2018, 2019))
    fc = fc.sort_values(["date", "ticker"]).reset_index(drop=True)
    assert len(cols) == 23 and [m["model_year"] for m in meta] == [2018, 2019]
    assert (fc[["date", "ticker"]].to_numpy() == l4[["date", "ticker"]].to_numpy()).all()
    assert np.array_equal(fc["f"].to_numpy(), l4["f"].to_numpy()), "вложение нарушено: состояние L4 ≠ US.L4 побитно"


def test_subset_of_features_is_used_and_changes_forecast(l4):
    names = S.groups_from_card()["G8"]
    fc, _, cols = F.forecast(S.state_dict({"feat": "G8"}), 42, (2018,))
    assert sorted(cols) == sorted(names) and len(cols) == 8
    old = l4[l4["date"].dt.year == 2018].sort_values(["date", "ticker"])["f"].to_numpy()
    assert not np.array_equal(fc.sort_values(["date", "ticker"])["f"].to_numpy(), old)


def test_retrain_schedule_is_absolute_and_reuses_model():
    assert [F.model_year(y, 2) for y in (2017, 2018, 2019, 2021, 2022)] == [2017, 2017, 2019, 2021, 2021]
    assert [F.model_year(y, 4) for y in (2017, 2020, 2021, 2024, 2025)] == [2017, 2017, 2021, 2021, 2025]
    assert all(F.model_year(y, 1) == y for y in range(2017, 2026))
    _, meta, _ = F.forecast(S.state_dict({"retr": 2}), 42, (2018, 2019))
    assert [m["model_year"] for m in meta] == [2017, 2019]


def test_early_stopping_block_not_in_training():
    spec, _, _ = S.spec_of(S.state_dict())
    pr, X, y, cols = eng.matrix(S.H, spec["feat"], "full")
    fit, es, test, _ = eng.make_split(pr, 2021, spec)
    assert not set(fit) & set(es) and pr.loc[fit, "tp"].max() <= pd.Timestamp(2018, 12, 31)
    assert pr.loc[es, "tp"].max() <= pd.Timestamp(2020, 12, 31) and pr.loc[test, "date"].dt.year.eq(2021).all()
