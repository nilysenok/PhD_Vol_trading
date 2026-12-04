"""L10: «равные веса» — одно определение (W1_EW: пропуск = 0, делитель — число бумаг; stage5 отдельно), веса схемы печати по годам,
параметры хвоста 2026 (движок V4) на настоящей строке V0.

Известные ответы посчитаны руками (комментарии у данных).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_param as P  # noqa: E402
import l6_raschet as R  # noqa: E402

Y = R.Y
RF0 = pd.Series(0.0, index=pd.date_range("2023-11-01", "2024-12-31"))


def mk(pos, tk, start, ret=0.01):
    pos = np.asarray(pos, float)
    return pd.DataFrame({"date": pd.bdate_range(start, periods=len(pos)), "ticker": tk, "position": pos,
                         "daily_gross_return": pos * ret})


def test_l6_ravnye_vesa_delitel_chislo_bumag_a_stage5_otdelno():
    """A — 10 дней, B — с 4-го дня (7 дней), C — 10 дней; доходность 0,01 в день. День 2 (индекс 1): строки A и C, у B строки нет."""
    d = pd.concat([mk(np.ones(10), "AAA", "2024-01-01"), mk(np.ones(7), "BBB", "2024-01-04"), mk(np.ones(10), "CCC", "2024-01-01")],
                  ignore_index=True)
    ew = R.portfel_ravnye(d, RF0, years=[2024])
    c = 0.0005  # комиссия входа в первый день у каждой бумаги — на индексе 0 и на первом дне B
    assert ew.iloc[1]["portfolio_return"] == pytest.approx(2 * 0.01 / 3)  # пропуск B = 0, делитель 3 (stage5 дал бы 0,01)
    assert Y.portfolio_ew(d, RF0).iloc[1]["portfolio_return"] == pytest.approx(0.01)
    assert ew.iloc[5]["portfolio_return"] == pytest.approx(0.01)  # все три бумаги на месте
    assert ew.iloc[0]["portfolio_return"] == pytest.approx((2 * (0.01 - c)) / 3)  # B в первый день не торгует: вход 0,0005 у A и C
    # без одной бумаги — делитель 2: без C на дне 2 только A → 0,01/2
    assert R.portfel_ravnye(d[d["ticker"] != "CCC"], RF0, years=[2024]).iloc[1]["portfolio_return"] == pytest.approx(0.005)
    assert R.bez_bumagi(d, RF0, "CCC")["sharpe"] == pytest.approx(Y.metrics(R.portfel_ravnye(d[d["ticker"] != "CCC"], RF0))["sharpe"])


def test_l6_pokazateli_sharpe_ravnye_i_stage5_dva_stolbca():
    d = pd.concat([mk([1, -1, 1, 1, 0, 1, -1, 1, 0, 1], "AAA", "2024-01-01"), mk([0, 1, 1, -1, 1, 0, 0, 1, 1, 1], "BBB", "2024-01-04")],
                  ignore_index=True)
    x = R.pokazateli("S6", d, RF0, [2024])[0]
    assert x["sharpe_ravnye"] == pytest.approx(Y.metrics(R.portfel_ravnye(d, RF0, [2024]))["sharpe"], abs=1e-12)
    assert x["sharpe_srednee"] == pytest.approx(Y.metrics(Y.portfolio_ew(d, RF0))["sharpe"], abs=1e-12)
    assert x["sharpe"] == pytest.approx(x["sharpe_ravnye"], abs=1e-12)  # у S6 схема печати = равные веса
    assert abs(x["sharpe_ravnye"] - x["sharpe_srednee"]) > 1e-3  # определения различаются при пропуске дат


def _dva_goda(b_pos_2024_zero=False):
    """A без позиций 2023-01…2024-02 (нулевая обучающая вол.), B торгует; A есть и в 2024 (нулевая позиция)."""
    dt = pd.bdate_range("2023-01-02", "2024-02-29")
    rng = np.random.RandomState(9)
    a = pd.DataFrame({"date": dt, "ticker": "AAA", "position": 0.0, "daily_gross_return": 0.0})
    b = pd.DataFrame({"date": dt, "ticker": "BBB", "position": np.where(rng.rand(len(dt)) > 0.5, 1.0, -1.0)})
    b["daily_gross_return"] = b["position"] * rng.normal(0, 0.01, len(dt))
    return pd.concat([a, b], ignore_index=True)


def test_l6_po_godam_bumagi_s_vesom_i_kto_torguet():
    rf = pd.Series(0.2, index=pd.date_range("2022-12-01", "2024-03-31"))
    r = {x["god"]: x for x in R.po_godam("S5", _dva_goda(), rf, years=[2023, 2024])}
    # 2023: обучения нет — веса равные, обе бумаги с весом, торгует одна (BBB)
    assert (r[2023]["bumag_s_vesom"], r[2023]["bumag_s_vesom_torguyut"]) == (2, 1)
    assert r[2023]["bumagi_s_vesom"] == "AAA BBB" and r[2023]["bumagi_s_vesom_torguyut"] == "BBB" and r[2023]["pometka"] == ""
    # 2024: W2_InvVol — вес 1/1e-10 у бумаги с нулевой вол. (AAA), у BBB ~1e-10 < 1e-6 → с весом одна AAA, она не торгует
    assert (r[2024]["bumag_s_vesom"], r[2024]["bumag_s_vesom_torguyut"]) == (1, 0)
    assert r[2024]["bumagi_s_vesom"] == "AAA" and r[2024]["bumagi_s_vesom_torguyut"] == ""
    assert "плоский портфель" in r[2024]["pometka"]
    r6 = {x["god"]: x for x in R.po_godam("S6", _dva_goda(), rf, years=[2024])}  # S6: равные веса — торгует BBB, пометки нет
    assert (r6[2024]["bumag_s_vesom"], r6[2024]["bumag_s_vesom_torguyut"], r6[2024]["pometka"]) == (2, 1, "")


# ── параметры хвоста 2026: движок V4, другой состав полей ─────────────────────────────────────────────
def _stroka_2026(strategiya):
    b = pd.read_csv(P.F_L7)
    r = b[(b["variant"] == "V0") & (b["test_year"] == 2026) & (b["strategy"].str.startswith(strategiya))].iloc[0]
    return r, json.loads(r["parametry_json"])


@pytest.mark.skipif(not P.F_L7.exists(), reason="нет выхода L7")
@pytest.mark.parametrize("strategiya", ["S5", "S6"])
def test_l6_parametry_hvosta_2026_nastoyashchaya_stroka_V0(strategiya):
    """Настоящая строка V0 2026: выход (tp/sl, удержание) показан, неподбираемые поля названы, `nan` нет, движок V4."""
    r, cfg = _stroka_2026(strategiya)
    sig, rm = cfg[0][0], cfg[0][1]
    par = P.parametry()
    p = par[(par["strategiya"] == strategiya) & (par["bumaga"] == r["ticker"]) & (par["god_testa"] == 2026)]
    assert len(p) == 1 and p.iloc[0]["dvizhok"] == "V4"
    assert set(par[par["god_testa"] < 2026]["dvizhok"]) == {"V41"}
    t = P.kratko(p.iloc[0])
    assert "nan" not in t.lower()
    assert f"atr tp {rm['tp_mult']} sl {rm['sl_mult']}; hold {rm['max_hold']}" in t
    assert P.NE_PODBIRAETSYA in t
    if strategiya == "S6":
        assert f"VWAP-окно {int(sig['vwap_window'])}, dev {sig['dev_mult']}" in t
    kazhdaya = P.po_bumagam(par, "P2")
    assert all("nan" not in s.lower() for s in kazhdaya.values())
    assert all("2026:" in s for s in kazhdaya.values())  # хвост есть у каждой бумаги, 34 строки без дыр


def test_l6_parametry_kratko_hvost_V4_sintetika():
    r = {"strategiya": "S5", "bumaga": "AAA", "god_testa": 2026, "chislo_konfiguracij": 10, "dvizhok": "V4", "rm_max_hold": 8.0,
         "rm_tp_mult": 1.0, "rm_sl_mult": 1.5, "sig_filter_set": np.nan, "rm_rm_type": np.nan, "sig_pivot_period": np.nan}
    assert P.kratko(pd.Series(r)) == f"2026: 10 конф.; pivot — {P.NE_PODBIRAETSYA}; atr tp 1.0 sl 1.5; hold 8"
    s6 = r | {"strategiya": "S6", "sig_vwap_window": 20.0, "sig_dev_mult": 2.0}
    assert P.kratko(pd.Series(s6)) == (f"2026: 10 конф.; VWAP-окно 20, dev 2.0, bias и фильтры — {P.NE_PODBIRAETSYA}; "
                                       "atr tp 1.0 sl 1.5; hold 8")
