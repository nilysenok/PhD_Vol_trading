"""LEST HJ5, Ж-348: счёт «хуже нынешней простой» и справочные пороги на известном ответе (ключи — реальные ключи базы E2P6 + КЛ1, f одной бумаги умножен на 30: при 1,3 и 3 в одном из лет бумага выходит лучше базы).
Мутант «знак/стороны сравнения перепутаны» даёт 0 вместо 1 бумаги и 0 вместо 5 лет; допуск `TOL_EQ` проекта — одинаковые ряды не «хуже». Новых ступеней тест не считает."""
from __future__ import annotations

import pytest

from models_v2.gl3v.lest_hj5 import calc, crit, spec as S, v1tab as T


@pytest.fixture(scope="module")
def base():
    eng = calc.Engine()
    return {w: eng.final(S.BY_NAME["E2P6"], w) for w in ("dev", "full")}


def worse(fr, k=30.0):
    out, t0 = fr.copy(), sorted(fr["ticker"].unique())[0]
    out.loc[out["ticker"] == t0, "f"] = out.loc[out["ticker"] == t0, "f"] * k
    return out, t0


def test_one_ticker_worse_known_answer_on_dev_and_full_and_swapped_sides_are_caught(base):
    for w, years in (("dev", 5), ("full", 9)):
        bad, _ = worse(base[w])
        assert T.worse_than(bad, base[w], w) == (1, 17, years, years)
        assert T.worse_than(base[w], bad, w) == (0, 17, 0, years)        # мутант: стороны перепутаны — «хуже» не видно


def test_identical_and_epsilon_close_series_are_not_worse(base):
    near = base["dev"].assign(f=base["dev"]["f"] * (1 + 1e-12))
    assert T.worse_than(base["dev"], base["dev"], "dev") == (0, 17, 0, 5) and T.worse_than(near, base["dev"], "dev") == (0, 17, 0, 5)


def test_loss_by_known_answer_and_equals_crit_stability(base):
    bad, t0 = worse(base["dev"])
    tot, tk, yr = T.loss_by(T.pair_L(bad, base["dev"], "dev"), "dev")
    assert tot > 0 and tk[t0] > S.LIM_PCT and sum(v > 0 for v in tk.values()) == 1 and len(yr) == 5 and all(v > 0 for v in yr.values())
    st = crit.dev_stats(bad, base["dev"], base["dev"])
    assert tot == pytest.approx(st["loss_pct"]) and tk == pytest.approx(st["tickers"]) and yr == pytest.approx(st["years"])
    z, tk0, yr0 = T.loss_by(T.pair_L(base["dev"], base["dev"], "dev"), "dev")
    assert z == 0.0 and set(tk0.values()) == {0.0} and set(yr0.values()) == {0.0}


def test_reference_columns_known_answer_and_missing_full_is_not_computed(base):
    bad, _ = worse(base["dev"])
    c = T.stab_cols(bad, None, base["dev"], None)
    assert c["бумаг_потеря_>1%_dev"] == 1 and c["лет_потеря_>1%_dev"] == 5 and c["кризис_2022_%"] is None and set(c) >= {f"потеря_dev_{y}_%" for y in range(2017, 2022)}
    same = T.stab_cols(base["dev"], base["full"], base["dev"], base["full"])
    assert same["потеря_dev_%"] == 0.0 and same["кризис_2020_%"] == 0.0 and same["кризис_2022_%"] == 0.0 and same["бумаг_потеря_>1%_full"] == 0 and len(
        [k for k in same if k.startswith("потеря_full_20")]) == 9
    n = T.counts(base["dev"], None, base["dev"], None)
    assert n["бумаг_хуже_S1_full_из_17"] == T.NA and n["лет_хуже_S1_full_из_9"] == T.NA and n["бумаг_хуже_S1_dev_из_17"] == 0


def test_table_frame_marks_missing_full_and_writes_yes_no():
    fr = T.table_frame([{"роль": "x", "d": True, "w": False, "М17_full": None, "М17_dev": 0.123456789, "бумаг_хуже_S1_full_из_17": None, "кризис_2022_%": None}])
    r = fr.iloc[0]
    assert (r["d"], r["w"], r["М17_full"], r["бумаг_хуже_S1_full_из_17"], r["кризис_2022_%"], r["М17_dev"]) == ("да", "нет", T.NA, T.NA, T.NA, 0.123457)
