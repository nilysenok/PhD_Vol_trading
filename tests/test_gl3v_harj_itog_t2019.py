"""HARJ-ITOG: отдельный прогон 2019 на синтетике с известным ответом и мутанты (в обучение попал 2018; цель обучения закрыта позже 31.12.2017; тест взят срезом общего ряда)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq
from models_v2.gl3v.harj_itog import it_spec as S, it_synth as SY, it_t2019 as T
from models_v2.gl3v.harj_k3 import k3_dvizhok as D

END = np.datetime64(pd.Timestamp(S.TRAIN_END))


@pytest.fixture(scope="module")
def p():
    return SY.panel()


def worst(fr: pd.DataFrame, year: int) -> float:
    """Наибольший QLIKE строк года без замен фильтром."""
    d = fr[(pd.to_datetime(fr["date"]).dt.year == year) & ~fr["repl"]]
    return float(evalq.qlike(d["rv"], d["f"]).max())


@pytest.mark.parametrize("h", S.HORIZONS)
def test_known_answer(p, h):
    fr, info = T.run(p, S.SELECTED, h)
    assert worst(fr, 2019) < 1e-9
    assert worst(fr, 2018) > 1e-3  # 2018 живёт по закону B и в оценку не входит
    assert info["_train"]["max_date"] <= "2017-12-31" and info["_train"]["max_tp"] <= "2017-12-31"
    assert set(pd.to_datetime(fr["date"]).dt.year) == {2018, 2019}


@pytest.mark.parametrize("h", S.HORIZONS)
def test_mutant_2018_in_training(p, h):
    def mask(date, tp, base):  # в обучение попал 2018
        return base & (date >= np.datetime64(pd.Timestamp(S.TRAIN_START))) & (date <= np.datetime64(pd.Timestamp("2018-12-31")))

    with pytest.raises(T.SplitError):
        T.run(p, S.SELECTED, h, mask_fn=mask)


@pytest.mark.parametrize("h", S.HORIZONS)
def test_mutant_target_closed_later(p, h, monkeypatch):
    """Маска пропускает пары с датой ≤ 31.12.2017 и целью в 2018: независимая проверка границ обязана отказать; без неё прогноз 2019 ломается."""
    def mask(date, tp, base):
        return base & (date >= np.datetime64(pd.Timestamp(S.TRAIN_START))) & (date <= END)

    with pytest.raises(T.SplitError):
        T.run(p, S.SELECTED, h, mask_fn=mask)
    X, ok, yt, date, tp, tk, base = T._inputs(p, S.SELECTED, h)  # noqa: SLF001
    assert (mask(date, tp, base) & (tp > END)).any()  # мутант действительно добавляет пары
    monkeypatch.setattr(T, "split_check", lambda *a: {})
    fr, _ = T.run(p, S.SELECTED, h, mask_fn=mask)
    assert worst(fr, 2019) > 1e-6


@pytest.mark.parametrize("h", S.HORIZONS)
def test_slice_of_common_is_not_separate_run(p, h):
    """Срез общего ряда (якорь 2019 учится на парах с целью в 2018) не совпадает с отдельным прогоном: «тест срезом» ловится."""
    common, _ = D.forecast(p, S.SELECTED, h, "full")
    sl = T.slice_of_common(common)
    sep, _ = T.run(p, S.SELECTED, h)
    assert worst(sep, 2019) < 1e-9 < 1e-6 < worst(sl, 2019)
    diff = T.train_difference(p, S.SELECTED, h)
    assert (diff["только_в_общем_цель_2018"] > 0).all() and (diff["общий"] - diff["отдельный"] == diff["только_в_общем_цель_2018"] + diff["только_в_общем_дата_до_2014"]).all()
    assert (diff["отдельный_не_входит_в_общий"] == 0).all()
