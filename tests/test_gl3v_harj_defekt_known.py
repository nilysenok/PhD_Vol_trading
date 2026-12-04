"""HARJ-DEFEKT, известный ответ на синтетике: правило находит подложенную консолидацию (цена ×107) и не находит общий рыночный обвал; список пар для h = 1, 5, 22 равен известному ответу
(цель + 22 дня окна = 23 пары), совпадает с `harj_k2.defect.bad_pairs` для h1, h5; на краях ряда пар меньше, чем 23, по определению; скан называет консолидацию дефектом, обвал — рыночным движением."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_defekt import rule, skan
from models_v2.gl3v.harj_k2 import defect as K2

TICKERS = [f"T{i:02d}" for i in range(10)]
N = 300
DAYS = pd.bdate_range("2015-01-05", periods=N)
J, CRASH = 100, 200  # строка консолидации (бумага T03), строка общего обвала всех бумаг


def synth(defect_at=J, crash=True, n_keep=N) -> pd.DataFrame:
    rng, rows = np.random.default_rng(5), []
    for t in TICKERS:
        r = 0.01 * rng.standard_normal(N)
        if crash:
            r[CRASH] = np.log(0.8)
        close = 10 * np.exp(np.cumsum(r))
        if defect_at is not None and t == "T03":
            close[defect_at:] *= 107.0
        rv = (0.01 * rng.standard_normal(N)) ** 2 + 1e-4
        rows.append(pd.DataFrame({"ticker": t, "date": DAYS, "close": close, "rv": rv}))
    df = pd.concat(rows, ignore_index=True)
    return df[df["date"] < DAYS[n_keep]] if n_keep < N else df


def expected(h: int, j: int = J, n: int = N) -> set:
    """Известный ответ: цель строки j (t = j − h) и окно t = j … j + 21; пара существует, если есть цель t + h."""
    ts = ([j - h] if j - h >= 0 else []) + [t for t in range(j, j + 22) if t + h < n]
    return set(ts)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return rule.sort_panel(synth())


def test_rule_finds_consolidation_not_crash(panel):
    d = rule.defect_days(panel)
    assert list(d["ticker"]) == ["T03"] and list(d["date"]) == [DAYS[J]]
    m = rule.moves(panel)  # обвал есть во всех бумагах, но правилом не ловится
    assert (m[m["date"] == DAYS[CRASH]]["lnr"].abs() > 0.2).all()


@pytest.mark.parametrize("h", [1, 5, 22])
def test_pairs_equal_known_answer(panel, h):
    d = rule.defect_days(panel)
    pr = rule.pair_rows(panel, d, h)
    assert set(pr["бумага"]) == {"T03"} and len(pr) == len(expected(h)) == 23
    assert set(pr["дата_t"]) == {DAYS[t] for t in expected(h)}
    assert (pr["дата_цели"] == pr["дата_t"].map(lambda x: DAYS[int(np.searchsorted(DAYS, x)) + h])).all()
    assert (pr["причина"] == rule.R_TARGET).sum() == 1 and (pr["причина"].str.contains("позиция k=")).sum() == 22
    assert sorted(pr.loc[pr["причина"] != rule.R_TARGET, "k"]) == list(range(22))


@pytest.mark.parametrize("h", [1, 5])
def test_pairs_match_k2(panel, h):
    d = rule.defect_days(panel)
    mine = set(rule.keys(rule.pair_rows(panel, d, h), h))
    assert mine == set(K2.bad_pairs(panel, K2.scan(panel), h))


@pytest.mark.parametrize("h,j,n", [(22, 10, N), (5, 2, N), (22, 148, 150), (5, 140, 150)])
def test_edges_known(h, j, n):
    """Дефект у начала (цели в прошлом нет) и у конца ряда (цели в будущем нет): число пар по определению, меньше 23."""
    p = rule.sort_panel(synth(defect_at=j, n_keep=n))
    pr = rule.pair_rows(p, rule.defect_days(p), h)
    got = set(pr["дата_t"].map(lambda x: int(np.searchsorted(DAYS, x))))
    assert got == expected(h, j, n) and len(got) < 23


def test_skan_verdicts(panel):
    sc = skan.scan(panel)
    a = sc[sc["раздел"] == "а"]
    assert len(a) == 1 and a["вывод"].iloc[0] == skan.V_DEF
    crash = sc[(sc["дата"] == DAYS[CRASH].date()) & (sc["раздел"] != "а")]
    assert len(crash) > 0 and (crash["вывод"] == skan.V_MKT).all()
    assert not ((sc["раздел"] == "в") & (sc["дата"] == DAYS[CRASH].date())).any()  # рыночная дата в кандидаты не идёт


def test_round_coefficient_and_gap_candidate():
    """Консолидация ×10 при календарном разрыве ≥ 5 дней вне рыночных дат — кандидат (в) с выводом «дефект»; ×1,05 — нет."""
    assert skan.round_coef(10.5) == 10 and skan.round_coef(0.098) == -10 and skan.round_coef(1.05) is None
    p = rule.sort_panel(synth(defect_at=None, crash=False))
    p.loc[(p["ticker"] == "T03") & (p["date"] >= DAYS[J]), "close"] *= 3.0
    sc = skan.scan(p)
    c = sc[sc["раздел"] == "в"]
    assert list(c["бумага"]) == ["T03"] and c["вывод"].iloc[0] == skan.V_DEF and not (sc["раздел"] == "а").any()
