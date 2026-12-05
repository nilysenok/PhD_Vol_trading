"""xgbtik st18 (круг 7, лист Л4): проверка на реальной матрице (только строки с датой ≤ 31.12.2021; без неё тест пропускается).

Столбцы скачков: `jump` — скачок дня t; `jump_lag1` и `jump_lag5` — скачки дней t−1 и t−5 по строкам той же бумаги (проверка по данным: совпадение 100 %, сдвиги 0, 2, 4, 6 — нет).
Опора Т20л на реальной бумаге: прогноз конечен, строк с заменой фильтром немного.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import consts, st18_har as R

pytestmark = pytest.mark.skipif(not consts.MATRIX.exists(), reason="нет матрицы (data/regen вне git)")


@pytest.fixture(scope="module")
def dev():
    p = pd.read_parquet(consts.MATRIX, columns=["ticker", "date", "rv", "jump", "jump_lag1", "jump_lag5", "y5", "tp5"])
    return p[p["date"] <= "2021-12-31"].sort_values(["ticker", "date"]).reset_index(drop=True)


def match(dev, col, lag) -> float:
    s = dev.groupby("ticker")["jump"].shift(lag)
    both = s.notna() & dev[col].notna()
    return float(np.isclose(s[both], dev[col][both]).mean())


def test_jump_columns_are_day_t_and_lags_1_and_5_by_ticker_rows(dev):
    assert R.JCOLS == ("jump", "jump_lag1", "jump_lag5")
    assert match(dev, "jump_lag1", 1) == 1.0 and match(dev, "jump_lag5", 5) == 1.0  # лаг 1 — день t−1, лаг 5 — день t−5
    for wrong in (0, 2, 4, 6, 22):
        assert match(dev, "jump_lag1", wrong) < 0.2 and match(dev, "jump_lag5", wrong) < 0.2  # иной сдвиг — не совпадает
    assert dev["jump"].notna().all() and (dev["jump"] >= 0).all() and (dev["rv"] > 0).all()  # J_t ≥ 0 и конечен; пропуски лагов — только начало истории бумаги
    assert dev["jump_lag1"].isna().sum() == dev["ticker"].nunique() and dev["jump_lag5"].isna().sum() == 5 * dev["ticker"].nunique()


# dev (2017–2021) QLIKE по бумагам HAR-J K11.Jl15, `git show gl3-v-harj:docs/plany/harj/ITOG2/ITOG.md`, разд. 2 (IRAO не сверяется: у HAR-J дефектные пары вне обучения, здесь нет)
ITOG_DEV = {5: {"AFLT": .4559, "ALRS": .3559, "HYDR": .3720, "LKOH": .3015, "LSRG": .4885, "MGNT": .3226, "MOEX": .3494, "MTLR": .6492, "MTSS": .4250,
                "NVTK": .2548, "OGKB": .3391, "PHOR": .3644, "RTKM": .4267, "SBER": .3322, "TATN": .2612, "VTBR": .4093},
            22: {"AFLT": .5779, "ALRS": .5173, "HYDR": .4937, "LKOH": .5274, "LSRG": .6665, "MGNT": .4152, "MOEX": .4427, "MTLR": .7553, "MTSS": .5417,
                 "NVTK": .4080, "OGKB": .4516, "PHOR": .4395, "RTKM": .5514, "SBER": .5034, "TATN": .5158, "VTBR": .5250}}


@pytest.mark.parametrize("h", [5, 22])
def test_power_support_with_harj_rules_reproduces_harj_k11_jl15_by_ticker(h):
    """Известный ответ из независимого источника: опора Т20л с правилами обучения HAR-J (эмбарго год, окно 5,5 года до 01.01.(Y−1)) даёт QLIKE dev HAR-J K11.Jl15 по 16 бумагам из 17."""
    from models_v2.gl3v.common import data, evalq, m17
    from models_v2.gl3v.xgbtik.st12_cell import _prep
    panel = pd.read_parquet(consts.MATRIX)
    parts = []
    for t in data.TICKERS:
        for y in range(2017, 2022):
            df, rv, ly, m = _prep(panel, t, h, y)
            first = pd.Timestamp(y - 1, 1, 1)  # эмбарго HAR-J: обучение до 01.01.(Y−1), окно считается от этой даты
            tr = (df["date"] < first).to_numpy() & (df[f"tp{h}"] < pd.Timestamp(y, 1, 1)).to_numpy() & R.window_mask(df["date"], first)
            te = m["test"]
            f = np.exp(R.predict(df[te], R.fit(df, rv, tr), float(np.mean(ly[tr]))))
            fr = pd.DataFrame({"date": df.loc[te, "date"].to_numpy(), "ticker": t, "rv": rv[te], "f": f, "tdate": df.loc[te, f"tp{h}"].to_numpy()})
            parts.append(fr[fr["tdate"] <= "2021-12-31"][["date", "ticker", "rv", "f"]])
    tab = m17.per_ticker(evalq.align({"x": pd.concat(parts, ignore_index=True)}), ["x"], list(range(2017, 2022)))
    diff = {t: abs(float(tab.loc[t, "x"]) - q) for t, q in ITOG_DEV[h].items()}
    assert max(diff.values()) < 0.0035, diff
    assert float(tab.loc["IRAO", "x"]) > 0.6  # без исключения дефектных пар IRAO не совпадает с HAR-J (известная причина: Т12-18гп12-д, Л7)


def test_jump_j0_is_not_a_leak_of_target(dev):
    """jump дня t известен на закрытии дня t: у строки с датой t он не совпадает с rv дня t+5 (цель)."""
    d = dev[dev["y5"].notna()]
    assert not np.allclose(d["jump"], d["y5"])
    assert (d["tp5"] > d["date"]).all()
