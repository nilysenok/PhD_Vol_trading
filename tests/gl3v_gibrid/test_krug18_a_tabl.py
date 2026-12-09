"""Круг 18, часть А (Z36): таблицы `krug18_a_tabl` — известные ответы на синтетике. Разложение приращения М17 по строкам (вклад = Δпотери / (17·n бумаги), сумма = М17(b) − М17(a); строки с rv = 0 не входят; знак), лестница, проходы, ступень изменения события, вид и пометка открытий.
Код критерия: разложение, у которого сумма расходится с разностью М17, — ошибка (`ValueError`), а не молчаливая подмена."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_fakty4 as D4, krug18_a_tabl as T, metr

Q_POL = 0.5 - np.log(0.5) - 1.0  # потеря при r = rv / f = 0,5
Q_DVA = 2.0 - np.log(2.0) - 1.0  # потеря при r = 2


def panel() -> pd.DataFrame:
    """17 бумаг × 4 строки 2019 года, rv = 1; f_a = 1 везде (потеря 0); f_b: T00 строки 0 и 1 — f = 2, T01 строка 0 — f = 0,5; T05 — лишняя строка с rv = 0 (в М17 не входит)."""
    rows = [dict(ticker=f"T{i:02d}", date=pd.Timestamp("2019-03-01") + pd.Timedelta(days=j), tp=pd.Timestamp("2019-03-06") + pd.Timedelta(days=j), rv=1.0, f_a=1.0, f_b=1.0) for i in range(17) for j in range(4)]
    P = pd.DataFrame(rows)
    P.loc[(P["ticker"] == "T00") & (P["date"] <= "2019-03-02"), "f_b"] = 2.0
    P.loc[(P["ticker"] == "T01") & (P["date"] == "2019-03-01"), "f_b"] = 0.5
    return pd.concat([P, pd.DataFrame([dict(ticker="T05", date=pd.Timestamp("2019-03-05"), tp=pd.Timestamp("2019-03-10"), rv=0.0, f_a=1.0, f_b=3.0)])], ignore_index=True)


def test_vklad_strok_izvestnyj_otvet_summa_ravna_raznosti_m17():
    P = panel()
    m, v = T.vklad_strok(P, "a", "b", (2019, 2019))
    assert int(m.sum()) == 68 and not m.iloc[-1]  # строка с rv = 0 не входит
    pom = (P["ticker"].isin(["T00", "T01"]) & (P["date"] == "2019-03-01"))[m]
    assert v[pom].sum() == pytest.approx((Q_POL + Q_DVA) / 68, abs=1e-15) and v[~pom].sum() == pytest.approx(Q_POL / 68, abs=1e-15)  # T00 строка 1 — «пересчёт»
    assert v.sum() == pytest.approx(metr.m17(P, "f_b", (2019, 2019)) - metr.m17(P, "f_a", (2019, 2019)), abs=1e-15)
    m2, v2 = T.vklad_strok(P, "b", "a", (2019, 2019))
    assert v2.sum() == pytest.approx(-v.sum(), abs=1e-15) and v.sum() > 0  # знак: плюс — b хуже a


def razlozhenie_vhod():
    """Панель с одной помеченной строкой (T00, 01.03.2019: флаг гэпа Дс изменён) для `razlozhenie_tabl`."""
    P = panel().assign(dr_term=0.0, div_s_gap_tp=0.0, div_o_gap_tp=0.0, div_s_g2=0.0, div_o_g2=0.0).rename(columns={"f_a": "f_G7d", "f_b": "f_G18d"}).assign(f_G18r=lambda x: x["f_G18d"])
    P.loc[(P["ticker"] == "T00") & (P["date"] == "2019-03-01"), "div_s_gap_tp"] = 1.0
    return {"full": {h: dict(P=P) for h in (1, 5, 22)}, "T2019": {h: dict(P=P) for h in (1, 5, 22)}}


def test_razlozhenie_pomechennye_i_pereschet_izvestnyj_otvet():
    t = T.razlozhenie_tabl(razlozhenie_vhod(), razlozhenie_vhod())
    assert len(t) == 24 and (t["n_pomechennyh"] == 1).all()
    assert np.allclose(t["pomechennye"], Q_POL / 68, atol=1e-15) and np.allclose(t["pereschet_otsenok"], (Q_POL + Q_DVA) / 68, atol=1e-15)  # помеченная строка — T00 01.03; остальные изменённые — «пересчёт»
    assert np.allclose(t["prirashchenie"], t["pomechennye"] + t["pereschet_otsenok"], atol=1e-15) and (t["prirashchenie"] > 0).all()


def test_razlozhenie_summa_ne_ravna_raznosti_ostanovka(monkeypatch):
    """Нарушенный вес строки (без множителя 17) ломает сумму — разложение останавливается (проверка внутри `razlozhenie_tabl`)."""
    monkeypatch.setattr(T, "N_TICKERS", 1)
    with pytest.raises(ValueError, match="разложение"):
        T.razlozhenie_tabl(razlozhenie_vhod(), razlozhenie_vhod())


def test_lestnica_priraschenie_k_predyduschej_i_g7d():
    ch = lambda dd, dr: {(i, per, h): m for h in (1, 5, 22) for per in ("full", "full_bez2022", "T2019") for i, m in (("G7d", 1.0), ("G18d", dd), ("G18r", dr))}
    st = [dict(nomer=1, opisanie="a", prohodov=3, u=D4.NET, n_ds=5, n_dr=4, chisla=ch(0.9, 0.8)), dict(nomer=2, opisanie="b", prohodov=3, u=D4.Utochneniya(True, False, False), n_ds=6, n_dr=4, chisla=ch(0.95, 0.8))]
    t = T.lestnica_tabl(st)
    x = t[(t["stupen"] == 2) & (t["ryad"] == "G18d") & (t["h"] == 5) & (t["period"] == "full")].iloc[0]
    assert (x["m17"], x["ot_predydushchej"], x["ot_g7d"], x["u25"], x["u26"], x["n_ds"], x["ravna_predydushchej"]) == (0.95, pytest.approx(0.05), pytest.approx(-0.05), 1, 0, 6, "нет")
    y = t[(t["stupen"] == 2) & (t["ryad"] == "G18r") & (t["h"] == 5) & (t["period"] == "full")].iloc[0]
    assert y["ravna_predydushchej"] == "да" and y["ot_predydushchej"] == 0.0 and t[t["stupen"] == 1]["ot_predydushchej"].isna().all() and not (t["ryad"] == "G7d").any()


def test_prohody_a_chetyre_prohoda():
    S = pd.DataFrame(dict(prohody=["1", "1,4", "4"], rek_podtv_prohody=["1", "1,4", np.nan], sobr_podtv_prohody=["1", "4", "4"], rek_podtv=[True, True, False], sobr_podtv=[True, True, True], rek_ok=[True, True, False], sobr_ok=[True, True, True],
                          rek_prohod=[1, 4, np.nan], sobr_prohod=[1, 4, 4]))
    t = T.prohody_a(S).set_index("prohod")
    assert t.loc["1", ["zaprosheno", "novyh", "podtv_rek", "podtv_sobr", "ispolzovano_dr", "ispolzovano_ds"]].tolist() == [2, 2, 2, 1, 1, 1]
    assert t.loc["4", ["zaprosheno", "novyh", "podtv_rek", "podtv_sobr", "ispolzovano_dr", "ispolzovano_ds"]].tolist() == [2, 1, 1, 2, 1, 2] and t.loc["2", "zaprosheno"] == 0
    assert t.loc["itogo", ["zaprosheno", "podtv_rek", "podtv_sobr", "ispolzovano_dr", "ispolzovano_ds"]].tolist() == [3, 2, 3, 2, 3]


def test_stupen_izmeneniya_pervaya_stupen_s_izmeneniem():
    def S(*ev):
        return pd.DataFrame([dict(ticker=t, record_date=pd.Timestamp("2020-07-10"), dps_svod=1.0, sobr_ok=so, sobr_izv=pd.Timestamp(iz) if iz else pd.NaT, rek_ok=False, rek_izv=pd.NaT, rek_utv=False, rek_dps=np.nan, rek_reestr=pd.NaT) for t, so, iz in ev])
    a, b, c = ("AAAA", False, None), ("BBBB", True, "2020-06-01"), ("CCCC", True, "2020-06-02")
    s1, s2, s3, s4 = S(a, b, c), S(("AAAA", True, "2020-06-30"), b, c), S(("AAAA", True, "2020-06-30"), b, ("CCCC", True, "2020-06-03")), S(("AAAA", True, "2020-06-30"), b, ("CCCC", True, "2020-06-03"))
    s5 = pd.concat([s4, S(("DDDD", True, "2020-06-05"))], ignore_index=True)
    assert T.stupen_izmeneniya([s1, s2, s3, s4, s5]) == ["У-25", "", "У-26", "новое: четвёртый проход"]


def test_vid_i_pometka_otkrytij_lestnicy_i_kontrolya():
    assert T.vid("G18d_st2") == "справочно" and T.vid("G18r_urez_pul") == "справочно" and T.vid("G18d_k") == "контроль" and T.vid("S18r") == "основное"
    assert "ступень лестницы" in T.pometka("G18r_st3") and "контроль Дс" in T.pometka("G18d_k") and T.POMETKA in T.pometka("G18d") and "ждёт владельца" in T.pometka("S18r")
