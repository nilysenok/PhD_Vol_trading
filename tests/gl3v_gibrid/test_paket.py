"""Пакет Z11: известные ответы для RMSE, MAE, разбиений по годам и бумагам, попарного теста и Холма; мутации: RMSE по ln RV и √RV вместо определения `tab3`, RMSE по бумагам вместо пула,
год по дате цели вместо даты прогноза, попарный тест со знаком наоборот. Синтетика: 17 бумаг (М17 другого числа бумаг отказывает)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr, paket_dannye as PD, paket_metr as PM, paket_tabl as PT, znach as Z

BUMAGI = [f"T{i:02d}" for i in range(17)]


def panel17(dates, f_cols: dict, rv=None, seed=0) -> pd.DataFrame:
    """17 бумаг × даты; tp — следующая рабочая дата; rv — логнормальный; f_cols: имя → множитель шума (f = rv·exp(σ·ε))."""
    rng = np.random.default_rng(seed)
    d = pd.DatetimeIndex(dates)
    rows = pd.DataFrame([(t, x, x + pd.offsets.BDay(1)) for t in BUMAGI for x in d], columns=["ticker", "date", "tp"])
    rows["rv"] = rv if rv is not None else 1e-4 * np.exp(rng.normal(0, 0.5, len(rows)))
    for c, s in f_cols.items():
        rows[c] = rows["rv"] * np.exp(rng.normal(0, s, len(rows)))
    return rows


# ---- RMSE и MAE: определение tab3 (уровни RV, пул строк, ×10⁴) ---------------------------------------------------------------------------------
RV, F = np.array([0.01, 0.03]), np.array([0.02, 0.01])
RMSE_OTVET, MAE_OTVET = np.sqrt((0.01 ** 2 + 0.02 ** 2) / 2) * 1e4, (0.01 + 0.02) / 2 * 1e4


def test_rmse_mae_izvestnyj_otvet():
    assert PM.rmse(RV, F) == pytest.approx(RMSE_OTVET, rel=1e-12)
    assert PM.mae(RV, F) == pytest.approx(MAE_OTVET, rel=1e-12)
    assert PM.rmse(RV, np.column_stack([F, F])) == pytest.approx(RMSE_OTVET, rel=1e-12)  # зёрна — пул (n, зёрен)
    assert PM.rmse(RV, np.column_stack([F, RV])) == pytest.approx(np.sqrt(RMSE_OTVET ** 2 / 2), rel=1e-12)  # одно зерно точное


def test_rmse_mae_nulevaya_oshibka_i_perepytannyj_znak():
    assert PM.rmse(RV, RV) == 0.0 and PM.mae(RV, RV) == 0.0
    assert PM.rmse(RV, F) == PM.rmse(F, RV)  # симметрия: знак ошибки не важен
    with pytest.raises(Exception):
        PM.rmse([], [])  # пустая лента — не молчаливый ноль


@pytest.mark.parametrize("mut", ["ln", "sqrt", "po_bumagam"])
def test_mutaciya_rmse_ne_po_opredeleniyu_tab3(mut):
    """Подложенные RMSE: по ln RV, по √RV, среднее RMSE бумаг вместо пула строк — известный ответ их ловит."""
    rv = np.array([0.01, 0.03, 0.02, 0.08])
    f = np.array([0.02, 0.01, 0.02, 0.01])
    t = np.array(["a", "a", "b", "b"])
    if mut == "ln":
        bad = float(np.sqrt(np.mean((np.log(rv) - np.log(f)) ** 2)) * 1e4)
    elif mut == "sqrt":
        bad = float(np.sqrt(np.mean((np.sqrt(rv) - np.sqrt(f)) ** 2)) * 1e4)
    else:
        bad = float(np.mean([np.sqrt(np.mean((rv[t == u] - f[t == u]) ** 2)) for u in ("a", "b")]) * 1e4)
    good = float(np.sqrt(np.mean((rv - f) ** 2)) * 1e4)
    assert PM.rmse(rv, f) == pytest.approx(good, rel=1e-12)
    assert abs(bad - PM.rmse(rv, f)) > 1e-3 * PM.rmse(rv, f)


# ---- разбиение по годам: год по дате прогноза; Σ долей = 1 ---------------------------------------------------------------------------------------
def panel_granica():
    """Каждая бумага: даты 28.12.2017, 29.12.2017 (цель — 01.01.2018, рабочий день), 02.01.2018; потери строк 1, 2, 4 (r = rv/f подобран так, что QLIKE = ровно эти)."""
    P = panel17(["2017-12-28", "2017-12-29", "2018-01-02"], {})
    r = {1: 2.0, 2: 3.0, 4: 4.0}  # любые r > 0; потери — по формуле QLIKE ниже
    r_row = np.tile([r[1], r[2], r[4]], len(BUMAGI))
    P["f_gib"] = P["rv"] / r_row
    return P, r_row - np.log(r_row) - 1


def god_po_date_verno() -> bool:
    """Свойство: год — по дате прогноза; Σ вкладов годов = М17 окна, Σ долей = 1 (известный ответ на границе года)."""
    P, q = panel_granica()
    t = PM.po_godam(P, "f_gib", (2017, 2018)).set_index("god")
    m17 = (q[0] + q[1] + q[2]) / 3
    return (abs(t.loc[2017, "m17_goda"] - (q[0] + q[1]) / 2) < 1e-12 and abs(t.loc[2018, "m17_goda"] - q[2]) < 1e-12  # строка 2: дата 2017, цель 2018 — в 2017
            and abs(t["vklad"].sum() - m17) < 1e-12 and abs(t["m17_okna"].iloc[0] - m17) < 1e-12 and abs(t["dolya"].sum() - 1) < 1e-12
            and abs(t.loc[2017, "dolya"] - (q[0] + q[1]) / 3 / m17) < 1e-12)


def test_po_godam_god_po_date_prognoza_i_summa_dolej():
    assert god_po_date_verno()


def test_mutaciya_god_po_date_celi_lovitsya(monkeypatch):
    """Мутация: год по `tp` вместо `date` — строка 2 уходит в 2018, известный ответ не сходится."""
    monkeypatch.setattr(metr, "_god", lambda panel: panel["tp"].dt.year)
    assert not god_po_date_verno()


def test_po_godam_ne_17_bumag_otkaz():
    P, _ = panel_granica()
    with pytest.raises(Exception):
        PM.po_godam(P[P["ticker"] != "T00"], "f_gib", (2017, 2018))


# ---- разбиение по бумагам: среднее по бумагам = М17 ------------------------------------------------------------------------------------------------
def test_po_bumagam_srednee_ravno_m17_i_znak_pervogo():
    P = panel17(pd.bdate_range("2017-03-01", periods=40), {"f_gib": 0.2, "f_harj": 0.8})
    q = PM.po_bumagam(P, "f_gib", (2017, 2025))
    assert len(q) == 17 and q.mean() == pytest.approx(metr.m17(P, "f_gib", (2017, 2025)), rel=1e-12)
    ph = PM.po_bumagam(P, "f_harj", (2017, 2025))
    assert (q < ph).sum() == 17  # гибрид с меньшим шумом первый на всех


def test_po_bumagam_neravnoe_chislo_strok_srednee_po_bumagam_ne_po_strokam():
    P = panel17(pd.bdate_range("2017-03-01", periods=40), {"f_gib": 0.5})
    P = pd.concat([P, P[P["ticker"] == "T00"].assign(date=lambda x: x["date"] + pd.Timedelta(days=100), tp=lambda x: x["tp"] + pd.Timedelta(days=100))], ignore_index=True)
    M17 = metr.m17(P, "f_gib", (2017, 2025))
    by_row = float(metr.poteri(P, "f_gib").mean())
    assert PM.po_bumagam(P, "f_gib").mean() == pytest.approx(M17, rel=1e-12) and abs(M17 - by_row) > 1e-6


# ---- попарный тест ----------------------------------------------------------------------------------------------------------------------------------
def panel_dm():
    return panel17(pd.bdate_range("2017-02-01", periods=320), {"f_gib": 0.1, "f_x": 0.6}, seed=3)


def znak_verno(fn) -> bool:
    """Свойство: гибрид лучше ряда → разность М17 (ряд − гибрид) > 0, DM > 0, p одностороннего («гибрид лучше») мал, у обратной пары — близок к 1."""
    P = panel_dm()
    a = fn(P, 1, "full", {"x": "f_x"})[0]
    P2 = P.rename(columns={"f_gib": "tmp", "f_x": "f_gib"}).rename(columns={"tmp": "f_x"})
    b = fn(P2, 1, "full", {"x": "f_x"})[0]
    return a["raznost"] > 0 and a["dm"] > 0 and a["p1"] < 0.01 and b["dm"] < 0 and b["p1"] > 0.99


def test_poparno_znak_i_summa_d_ravna_raznosti_m17():
    assert znak_verno(PM.poparno)
    P = panel_dm()
    d = PM.d_gibrid(P, "f_x", (2017, 2025))
    r = PM.poparno(P, 1, "full", {"x": "f_x"})[0]
    assert d.sum() == pytest.approx(r["raznost"], rel=1e-9)  # сумма ряда d_t = М17(ряд) − М17(гибрид)
    assert r["p2"] == pytest.approx(2 * min(r["p1"], 1 - r["p1"]), rel=1e-9)


def test_mutaciya_poparno_znak_naoborot_lovitsya(monkeypatch):
    monkeypatch.setattr(PM, "d_gibrid", lambda P, col, god: -metr.d_t(P, "f_gib", col, god).to_numpy())
    assert not znak_verno(PM.poparno)


def test_poparno_net_ryada_pometka():
    P = panel_dm().assign(f_y=np.nan)
    r = PM.poparno(P, 1, "full", {"x": "f_x", "y": "f_y"})
    assert r[1]["pometka"] == "ряда нет на всех строках" and "p1" not in r[1]


def test_holm_vnutri_izvestnyj_otvet():
    df = pd.DataFrame([dict(period="full", h=1, protiv=n, p2=p, p1=p, p2_hln=p, p1_hln=p) for n, p in (("HAR-J", 0.01), ("XGBoost", 0.04), ("LightGBM", 0.03), ("GRU", 0.5))])
    r = PM.holm_vnutri(df)
    np.testing.assert_allclose(r["p2_holm"].to_numpy(), Z.holm([0.01, 0.04, 0.03, 0.5]))
    np.testing.assert_allclose(r["p2_holm"].to_numpy(), [0.04, 0.09, 0.09, 0.5])  # по возрастанию 0,01·4; 0,03·3; max(0,09, 0,04·2); 0,5·1
    np.testing.assert_allclose(r["p2_holm3"].to_numpy()[:3], [0.03, 0.06, 0.06])  # только три закрытые: 0,01·3; 0,03·2; max(0,06, 0,04)
    assert np.isnan(r["p2_holm3"].iloc[3])


# ---- независимый пересчёт из файлов рядов (--check) --------------------------------------------------------------------------------------------------
def test_nezavisimyj_schet_sovpadaet_i_lovit_podmenu(tmp_path):
    from models_v2.gl3v.gibrid import paket as PK
    rows = []
    for per, dates in (("full", pd.bdate_range("2017-03-01", "2018-06-30")), ("T2019", pd.bdate_range("2019-03-01", periods=60))):
        P = panel17(dates, {"f": 0.3}, seed=7)
        P["loss"] = metr.qlike(P["f"], P["rv"])
        for h in PD.GOR:
            P[["ticker", "date", "tp", "f", "rv", "loss"]].to_parquet(PD.fajl_ryada(tmp_path, "X", per, h), index=False)
            t = PM.po_godam(P.assign(f_gib=P["f"]), "f_gib", PD.okno_perioda(per))
            rows += [dict(period=per, h=h, god=str(int(y)), m17_gibrid=m) for y, m in zip(t["god"], t["m17_goda"])] + [dict(period=per, h=h, god="итого", m17_gibrid=float(t["m17_okna"].iloc[0]))]
    g = pd.DataFrame(rows)
    assert max(x[1] for x in PK.nezavisimo("X", tmp_path, g)) < 1e-12
    bad = g.assign(m17_gibrid=g["m17_gibrid"] * (1 + 1e-6))  # подмена таблицы на 1e-6 отн.
    assert max(x[1] for x in PK.nezavisimo("X", tmp_path, bad)) > 1e-8


# ---- таблицы -----------------------------------------------------------------------------------------------------------------------------------------
def sreza_sint():
    """Срезы для `paket_tabl`: full на 2017–2018 (годы — 2 из 9), 17 бумаг, три компоненты, гибрид; остальное пусто."""
    P = panel17(pd.bdate_range("2017-03-01", "2018-12-31"), {"f_gib": 0.2, "f_harj": 0.8, "f_xgb": 0.5, "f_lgbm": 0.4}, seed=5)
    D = {}
    for h in PD.GOR:
        D[("full", h)], D[("T2019", h)] = P, P.assign(date=P["date"] + pd.DateOffset(years=1), tp=P["tp"] + pd.DateOffset(years=1))
        D[("Y2026", h)] = P.iloc[:0].assign(f_gib=np.nan)
        D[("full2026", h)] = P
    return D


def test_tablicy_po_godam_i_bumagam_soglasovany():
    D = sreza_sint()
    g, b = PT.po_godam(D), PT.po_bumagam(D)
    f = g[(g["period"] == "full") & (g["h"] == 1)]
    assert abs(f[f["god"].isin(["2017", "2018"])]["dolya_gibrid"].sum() - 1) < 1e-12 and f[f["god"] == "итого"]["dolya_gibrid"].iloc[0] == pytest.approx(1.0)
    m = b[(b["period"] == "full") & (b["h"] == 1) & (b["vid"] == "m17")]["qlike_gibrid"].iloc[0]
    assert m == pytest.approx(f[f["god"] == "итого"]["m17_gibrid"].iloc[0], rel=1e-12)
    c4 = b[(b["period"] == "full") & (b["h"] == 1) & (b["vid"] == "chislo_pervyj_4")].iloc[0]
    assert c4["qlike_gibrid"] + c4["qlike_harj"] + c4["qlike_xgb"] + c4["qlike_lgbm"] == 17  # у каждой бумаги ровно один первый


def test_tabl_3_6_gibrid_pust_bez_ryada_2026_i_rmse_mae_esti():
    D = sreza_sint()
    D = {k: v.assign(f_gib=np.nan) if k[0] == "full2026" else v for k, v in D.items()}
    t = PT.tabl_3_6(D)
    r = t[(t["period"] == "2017–03.02.2026") & (t["model"] == "Гибрид")].iloc[0]
    assert np.isnan(r["QLIKE h=1"]) and r["pometka"] == PT.JDET
    h = t[(t["period"] == "2017–2025") & (t["model"] == "HAR-J")].iloc[0]
    assert h["RMSE ×10⁴ h=1"] > 0 and h["MAE ×10⁴ h=1"] > 0 and h["MAE ×10⁴ h=1"] <= h["RMSE ×10⁴ h=1"]  # MAE ≤ RMSE
