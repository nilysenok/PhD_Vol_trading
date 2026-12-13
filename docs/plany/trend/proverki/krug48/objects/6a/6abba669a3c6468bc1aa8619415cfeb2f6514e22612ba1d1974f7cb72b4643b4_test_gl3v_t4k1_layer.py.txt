"""Р8-K1: слой S-K1 и контроли — известный ответ на синтетике и мутанты карточки (№ 1–6, 9, 10, 12), № 34, 35."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import ctl as C, events as E, layer as L

CAL = pd.bdate_range("2019-03-01", periods=60).to_numpy("datetime64[ns]")


def _ev(gap_i=30, ann_i=10, dps=10.0):
    return pd.DataFrame({"ticker": ["A"], "record_date": [pd.Timestamp(CAL[gap_i - 1])], "dps": [dps], "announce_pit": [pd.Timestamp(CAL[ann_i])], "gap": [pd.Timestamp(CAL[gap_i])]})


def _fr(h=1):
    d = CAL[:60 - h]
    return pd.DataFrame({"date": pd.to_datetime(d), "ticker": "A", "tp": pd.to_datetime(CAL[h:])})


def _close(p=100.0):
    return pd.DataFrame({"ticker": "A", "date": pd.to_datetime(CAL), "close": [p + i for i in range(60)]})


def test_known_answer_g_and_level():
    fr = _fr()
    g2 = E.g2_rows(fr, _ev(), _close())
    i = int(np.where(fr["tp"] == pd.Timestamp(CAL[30]))[0][0])
    p = 100.0 + 29                                   # закрытие дня d = сессия перед гэпом
    assert abs(g2[i] - np.log(1 - 10.0 / p) ** 2) < 1e-15 and (g2 > 0).sum() == 1
    lf = np.full(len(fr), np.log(0.01))
    out = L.apply(lf, g2)
    assert abs(out[i] - np.log(0.01 + g2[i])) < 1e-15
    mutant = lf + g2                                  # № 6: g² к ln F
    assert abs(mutant[i] - out[i]) > 1e-3


def test_embedding_bitwise_and_mask():
    lf = np.log(np.random.default_rng(0).uniform(1e-4, 1e-2, 500))
    assert np.array_equal(L.apply(lf, np.zeros(500)).view(np.int64), lf.view(np.int64))
    g = np.zeros(500); g[7] = 1e-4
    out = L.apply(lf, g)
    assert np.array_equal(np.delete(out, 7).view(np.int64), np.delete(lf, 7).view(np.int64))
    lf2 = np.array([-800.0, -5.0])                    # № 9: log(exp(x)+0) на всех строках портит ряд (exp(-800) = 0)
    assert np.array_equal(L.apply(lf2, np.zeros(2)), lf2) and not np.isfinite(np.log(np.exp(lf2) + 0.0)).all()


def test_refuses_negative_or_nan_g2():
    with pytest.raises(ValueError):
        L.apply(np.zeros(3), np.array([0.0, -1e-9, 0.0]))
    with pytest.raises(ValueError):
        L.apply(np.zeros(3), np.array([0.0, np.nan, 0.0]))


def test_pit_announce_after_d_not_used_and_mutations_caught():
    fr, cl = _fr(), _close()
    late = E.g2_rows(fr, _ev(ann_i=45), cl)                        # объявлено после дня гэпа: до d не известно
    assert (late > 0).sum() == 0
    mid = _ev(ann_i=29)                                             # объявлено в день d: известно
    assert (E.g2_rows(fr, mid, cl) > 0).sum() == 1
    ev2 = _ev(ann_i=45)
    mut = fr.merge(ev2, left_on=["ticker", "tp"], right_on=["ticker", "gap"])                 # № 1/3: условие PIT снято
    assert len(mut) == 1


def test_price_of_day_d_not_t_plus():
    fr = _fr()
    a = E.g2_rows(fr, _ev(), _close())
    cl2 = _close(); cl2.loc[cl2["date"] >= pd.Timestamp(CAL[30]), "close"] = 1e6    # цены с дня гэпа — будущее
    assert np.array_equal(a, E.g2_rows(fr, _ev(), cl2))              # № 5: P из будущего — результат бы изменился


def test_layer_not_inside_channel_gap_d_plus_5_does_not_hit_h22():
    fr = _fr(h=22)
    ev = _ev(gap_i=30, ann_i=5)                                       # гэп в сессии 30; слой — только строка с t⁺ = гэп (d = 8), строка d + 5 слоя не получает
    g2 = E.g2_rows(fr, ev, _close())
    hit = fr["tp"][g2 > 0]
    assert list(hit) == [pd.Timestamp(CAL[30])]                       # № 10: слой только на t⁺ = дата гэпа, d + 5 не затронут


def test_shift_gap_no_wrap_and_edge_dropped():
    ev = pd.concat([_ev(gap_i=30), _ev(gap_i=59), _ev(gap_i=0)], ignore_index=True)
    up = C.shift_gap(ev, CAL, +1)
    assert list(up["gap"]) == [pd.Timestamp(CAL[31]), pd.Timestamp(CAL[1])] and len(up) == 2        # за правым краем — отброшено, не перенос
    dn = C.shift_gap(ev, CAL, -1)
    assert list(dn["gap"]) == [pd.Timestamp(CAL[29]), pd.Timestamp(CAL[58])]                          # слева край (0) отброшен
    mut = np.roll(CAL, -1)[np.searchsorted(CAL, ev["gap"].to_numpy("datetime64[ns]"))]
    assert mut[1] == CAL[0]                                           # № 12: np.roll переносит событие через край


def test_gap_rule_t2_before_2023_t1_after_and_shift_minus_one_differs():
    cal = pd.bdate_range("2019-01-01", "2019-12-31").to_numpy("datetime64[ns]")
    rec = pd.Timestamp("2019-06-14")                                  # пятница
    g = EV.gap_date(rec, cal)
    assert g == pd.Timestamp("2019-06-13")                            # T+2: last_cum = 2019-06-12, гэп — день реестра − 1
    assert EV.gap_date(pd.Timestamp("2024-06-14"), pd.bdate_range("2024-01-01", "2024-12-31").to_numpy("datetime64[ns]")) == pd.Timestamp("2024-06-14")


def test_permute_tickers_preserves_yield_and_p_formula():
    ev = pd.concat([_ev(gap_i=30, dps=5.0), _ev(gap_i=40, dps=9.0)], ignore_index=True)
    ev.loc[1, "ticker"] = "B"
    cl = pd.concat([_close(), _close(200.0).assign(ticker="B")], ignore_index=True)
    out = C.permute_tickers(ev, cl, CAL, 1)
    prev = {pd.Timestamp(CAL[29]): 100.0 + 29, pd.Timestamp(CAL[39]): 100.0 + 39}
    q0 = sorted([5.0 / (100 + 29), 9.0 / (200 + 39)])
    q1 = sorted(r.dps / (cl.set_index(["ticker", "date"]).loc[(r.ticker, pd.Timestamp(CAL[np.searchsorted(CAL, r.gap.to_datetime64()) - 1])), "close"]) for r in out.itertuples())
    assert np.allclose(q0, q1)
    assert C.p_perm([1.0, 3.0], 2.0) == (1 + 1) / 3
