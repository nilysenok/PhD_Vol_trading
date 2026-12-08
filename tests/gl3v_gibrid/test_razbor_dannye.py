"""Тесты чтения рядов Г7п и флагов панели для разбора потерь (Z18): охрана дат, флаги на синтетике, настоящие ряды."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import razbor_dannye as rd
from models_v2.gl3v.gibrid import razbor_yadro as ya

T = pd.Timestamp


def test_posle_dlin_granicy_chetyre_sutok():
    kal = pd.Series([T("2019-05-02"), T("2019-05-03"), T("2019-05-07"), T("2019-05-08")])  # чт, пт, вт (6.05 — выходной), ср
    tp = pd.Series([T("2019-05-03"), T("2019-05-07"), T("2019-05-08"), T("2019-05-02")])
    assert list(rd.posle_dlin(tp, kal)) == [False, True, False, False]  # пт→вт: 4 суток; последний — первая дата календаря: предыдущей нет


def test_posle_dlin_pyatnica_ponedelnik_i_sessii_vyhodnogo_dnya():
    kal3 = pd.Series([T("2019-05-03"), T("2019-05-06")])
    assert list(rd.posle_dlin(pd.Series([T("2019-05-06")]), kal3)) == [False]  # пт→пн: 3 суток — обычный выходной
    kal_dense = pd.Series([T("2025-05-02"), T("2025-05-03"), T("2025-05-04"), T("2025-05-05")])  # сессии выходного дня в календаре
    assert list(rd.posle_dlin(pd.Series([T("2025-05-05")]), kal_dense)) == [False]


def _fake_panel(monkeypatch):
    """h1: гэп A строгий в (05-03→05-07), гэп B мягкий в (05-07→05-08); h5: гэп A мягкий в (05-02→05-03); h22: те же ключи."""
    rows = [("A", "2019-05-02", "2019-05-03"), ("A", "2019-05-03", "2019-05-07"), ("A", "2019-05-07", "2019-05-08"),
            ("B", "2019-05-02", "2019-05-03"), ("B", "2019-05-03", "2019-05-07"), ("B", "2019-05-07", "2019-05-08")]
    base = pd.DataFrame(rows, columns=["ticker", "date", "tp"])
    base["date"], base["tp"] = pd.to_datetime(base["date"]), pd.to_datetime(base["tp"])
    z = {c: 0.0 for c in ["div_s_okno", "div_m_okno", "div_s_gap_tp", "div_m_gap_tp", "vyh_d", "vyh_tp", "cbr_okno", "s_skachok_flag"]}
    base = base.assign(**z, s_rynok_otkl=-1.0)
    h1, h5, h22 = base.copy(), base.copy(), base.copy()
    h1.loc[1, "div_s_gap_tp"] = 1.0
    h1.loc[5, "div_m_gap_tp"] = 1.0
    h5.loc[0, "div_m_gap_tp"] = 1.0
    h22.loc[1, ["div_s_okno", "div_m_okno"]] = 1.0  # A (05-03→05-07): гэп известен строго и мягко
    h22.loc[5, "div_m_okno"] = 1.0  # B (05-07→05-08): только мягко
    h22.loc[3, "vyh_tp"] = 1.0
    h22.loc[0, "cbr_okno"] = 1.0
    h22.loc[2, "s_skachok_flag"] = 1.0
    h22.loc[4, "s_rynok_otkl"] = 0.7
    fp = {1: h1, 5: h5, 22: h22}

    def panel(period, h, kolonki=None):
        p = fp[h]
        return p[kolonki] if kolonki else p

    monkeypatch.setattr(rd, "panel", panel)
    return h22[["ticker", "date", "tp"]]


def test_dni_gepa_obedinenie_strogogo_i_myagkogo_h1_h5(monkeypatch):
    _fake_panel(monkeypatch)
    assert rd.dni_gepa("full") == {("A", T("2019-05-07")), ("B", T("2019-05-08")), ("A", T("2019-05-03"))}


def test_flagi_h22_izvestnost_gepa_strogo_myagko_i_pr(monkeypatch):
    ryad = _fake_panel(monkeypatch)
    f = rd.flagi("full", 22, ryad)
    assert list(f["gap_tp"]) == [True, True, False, False, False, True]  # (A,05-03) из h5, (A,05-07) из h1, (B,05-08) из h1
    assert list(f["gap_izv"]) == [False, True, False, False, False, False]  # строго известен только A на 05-07
    assert list(f["gap_izv_m"]) == [False, True, False, False, False, True]  # мягко — ещё B на 05-08
    assert list(f["gap_neizv"]) == [True, False, False, False, False, True]  # гэп в tp, но строго на d не известен
    assert list(f["gap_neizv_m"]) == [True, False, False, False, False, False]  # и мягко не известен — только (A, 05-03)
    assert list(f["vyh_tp"]) == [False, False, False, True, False, False] and list(f["cbr_okno"])[0] and list(f["skachok_d"])[2]
    assert list(f["ryn_vyshe"]) == [False, False, False, False, True, False]  # s_rynok_otkl > 0
    assert list(f["posle_dlin"]) == [False, True, False, False, True, False]  # цель 05-07 после пятницы 05-03: 4 суток


def test_flagi_oshibka_pri_rashozhdenii_tp_ili_otsutstvii_klyucha(monkeypatch):
    ryad = _fake_panel(monkeypatch)
    krivoj = ryad.copy()
    krivoj.loc[0, "tp"] = T("2019-05-04")
    with pytest.raises(ValueError, match="tp расходится"):
        rd.flagi("full", 22, krivoj)
    net = ryad.copy()
    net.loc[0, "date"] = T("2019-06-03")
    with pytest.raises(ValueError, match="нет ключа"):
        rd.flagi("full", 22, net)


def test_ohrana_dat_pozzhe_27_02_2026_otkaz(tmp_path):
    p = tmp_path / "X.parquet"
    pd.DataFrame({"date": [T("2025-12-30")], "tp": [T("2026-03-02")]}).to_parquet(p)
    with pytest.raises(ValueError, match="охрана данных"):
        rd._prochitat(p)
    q = tmp_path / "Y.parquet"
    pd.DataFrame({"date": [T("2026-01-12")], "tp": [T("2026-01-13")]}).to_parquet(q)  # строка 2026 года — тоже отказ
    with pytest.raises(ValueError, match="охрана данных"):
        rd._prochitat(q)


def test_nastoyashchij_ryad_t2019_h1_m17_i_flagi():
    rd.SHA_LOG.clear()
    d = rd.srez("T2019", 1)
    assert round(ya.m17(d), 5) == rd.M17_G7P[("T2019", 1)] and d["ticker"].nunique() == 17
    assert d["date"].dt.year.eq(2019).all() and d["tp"].max() <= pd.Timestamp("2026-02-27")
    assert set(rd.FLAGI) <= set(d.columns) and d[list(rd.FLAGI)].dtypes.eq(bool).all()
    assert int(d["gap_tp"].sum()) == 27 and d["gap_tp"].equals(d["gap_izv"])  # на h1 гэп в tp известен по тем же правилам
    assert not d["vyh_tp"].any()  # сессий выходного дня до 2025 года нет
    assert not any("Y2026" in k for k in rd.SHA_LOG) and len(rd.SHA_LOG) >= 3


def test_posle_dlin_ne_razduvaetsya_na_celyah_za_poslednej_datoj_h22():
    """Цели h22 заходят в январь-февраль 2020: календарь без них помечал бы все такие цели как «после длинных выходных»."""
    d = rd.srez("T2019", 22)
    pozdnie = d[d["tp"] >= T("2020-01-21")]
    assert len(pozdnie) > 100 and not pozdnie["posle_dlin"].any()
    # по календарю панели разрыв ≥ 4 суток перед целью: 07.03 → 11.03, 01.11 → 05.11 и 30.12.2019 → 03.01.2020 (31.12 в календаре панели нет)
    assert set(d.loc[d["posle_dlin"], "tp"].dt.strftime("%Y-%m-%d")) == {"2019-03-11", "2019-11-05", "2020-01-03"}


def test_bez2022_ubiraet_god_i_pereschityvaet_vesa():
    d = rd.srez("bez2022", 22)
    assert not d["date"].dt.year.eq(2022).any() and round(ya.m17(d), 4) == rd.M17_BEZ2022[22]
    assert abs(d["vklad"].sum() - ya.m17(d)) <= 1e-12
    n = d.groupby("ticker").size()
    assert np.allclose(d["w"].to_numpy(), 1.0 / (17 * d["ticker"].map(n).to_numpy()))


def test_srez_neizvestnyj_otkaz():
    with pytest.raises(ValueError):
        rd.srez("Y2026", 1)
