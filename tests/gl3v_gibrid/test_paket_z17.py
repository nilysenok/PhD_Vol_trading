"""Пакет Г7п, правки Z17 по замечаниям независимого проверяющего: статистика и p одного теста в `TABL_3_7`; «первый среди всех рядов пула» (известный ответ: ряд пула вне восьми
отнимает первые места); LSTM и HAR-J (точная) в попарных тестах; срез «05.01–03.02.2026» по бумагам; решение проверки сдвига «по допуску»; подписи срезов `PERIOD_2026`.
Тесты 1, 2, 3, 5, 6 написаны до правки и падали на прежнем коде (в отчёте пакета — «было»)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

from models_v2.gl3v.gibrid import metr, paket_dannye as PD, paket_metr as PM, paket_sigma as SG, paket_tabl as PT
from tests.gl3v_gibrid.test_paket import panel17
from tests.gl3v_gibrid.test_paket_vesa import ryady_sdvig

REPO = Path(__file__).resolve().parents[2]
PANEL_R7, SDVIG = REPO / "data/regen/gl3v_gibrid/panel_r7", REPO / "data/regen/gl3v_gibrid/paket/G7p/SDVIG_G7p.csv"


def sreza_z17() -> dict:
    """Срезы на синтетике: 17 бумаг, ноябрь 2025 – 03.02.2026 (в окне full — 2025, в full2026 — ещё 2026); ряды: гибрид (шум 0,3), три закрытые (0,5 – 0,9), LSTM, HAR-J (точная),
    `f_h5_lgbm` (шум 0,02 — лучше гибрида, входит в пул h22, но не h1), `f_harc` — пустой (нет на всех строках)."""
    f = {"f_gib": 0.3, "f_harj": 0.9, "f_xgb": 0.5, "f_lgbm": 0.6, "f_lstm": 0.7, "f_harj_toch": 0.8, "f_h5_lgbm": 0.02}
    P = panel17(pd.bdate_range("2025-11-03", "2026-02-03"), f, seed=11).assign(f_harc=np.nan)
    D = {}
    for h in PD.GOR:
        D[("full", h)] = P
        D[("T2019", h)] = P.assign(date=P["date"] - pd.DateOffset(years=6), tp=P["tp"] - pd.DateOffset(years=6))  # 2019-11 … 2020-02: в окне теста 2019 — ноябрь–декабрь
        D[("Y2026", h)] = P.iloc[:0]
        D[("full2026", h)] = P
    return D


# ---- п. 1: TABL_3_7 — статистика и p одного теста в соседних столбцах -------------------------------------------------------------------------
def test_tabl_3_7_statistika_i_p_odnogo_testa_obychnyj_i_hln():
    D = sreza_z17()
    t = PT.tabl_3_7(PT.poparno(D))
    t = t[t["DM (обычный)"].notna()]
    assert len(t) > 0
    T = t["T"].to_numpy(float)
    np.testing.assert_allclose(t["p двуст. (обычный)"], 2 * sps.norm.sf(np.abs(t["DM (обычный)"])), rtol=1e-9)  # p обычного теста — по его статистике (нормальное)
    np.testing.assert_allclose(t["p одност. (обычный)"], sps.norm.sf(t["DM (обычный)"]), rtol=1e-9)
    np.testing.assert_allclose(t["p двуст. (HLN)"], 2 * sps.t.sf(np.abs(t["DM (HLN)"]), T - 1), rtol=1e-9)  # p HLN — по статистике HLN (t, T − 1)
    np.testing.assert_allclose(t["p одност. (HLN)"], sps.t.sf(t["DM (HLN)"], T - 1), rtol=1e-9)
    assert not np.allclose(t["DM (обычный)"], t["DM (HLN)"], rtol=1e-6)  # это две разные статистики, не одна под двумя именами
    cols = list(t.columns)
    assert cols[cols.index("DM (обычный)") + 1:cols.index("DM (обычный)") + 3] == ["p одност. (обычный)", "p двуст. (обычный)"]  # статистика и её p — рядом
    assert cols[cols.index("DM (HLN)") + 1:cols.index("DM (HLN)") + 3] == ["p одност. (HLN)", "p двуст. (HLN)"]


# ---- п. 5: LSTM и HAR-J (точная) в попарных тестах и в TABL_3_7 --------------------------------------------------------------------------------
def test_poparno_i_tabl_3_7_soderzhat_lstm_i_harj_tochnuyu():
    D = sreza_z17()
    P = PT.poparno(D)
    for imya in ("LSTM", "HAR-J (точная)"):
        r = P[(P["protiv"] == imya) & (P["period"] == "full") & (P["h"] == 1)].iloc[0]
        col = PD.modeli(1)[imya]
        assert r["m17_protiv"] == pytest.approx(metr.m17(D[("full", 1)], col, (2017, 2025)), rel=1e-12)  # тот же М17, что в 3.5 и 3.6
        assert r["raznost"] == pytest.approx(r["m17_protiv"] - r["m17_gibrid"], rel=1e-12) and r["raznost"] > 0  # гибрид (шум 0,3) лучше рядов с шумом 0,7 и 0,8
        assert np.isfinite(r["p2"]) and np.isfinite(r["p2_hln"])
        assert imya in set(PT.tabl_3_7(P)["гибрид против"])
    holm_vse = P[(P["period"] == "full") & (P["h"] == 1)]["p2_holm"]
    assert holm_vse.notna().sum() == 5  # HAR-J, XGBoost, LightGBM, LSTM, HAR-J (точная); опоры XGBoost, HAR-C, GRU в срезе нет — пометка, без p
    d = PT.tabl_3_6(D)
    assert d[(d["model"] == "LSTM") & (d["period"] == "2017–2025")]["QLIKE h=1"].iloc[0] == pytest.approx(P[(P["protiv"] == "LSTM") & (P["period"] == "full") & (P["h"] == 1)]["m17_protiv"].iloc[0], rel=1e-12)


# ---- п. 2: «первый среди всех рядов пула» ----------------------------------------------------------------------------------------------------------
def test_pervyj_vse_po_vsem_ryadam_pula_izvestnyj_otvet():
    """`f_h5_lgbm` (шум 0,02) лучше гибрида (0,3) на каждой бумаге и входит в пул h22: гибрид первый у 0 бумаг (раньше — среди восьми: у 17); на h1 этого ряда в пуле нет — у 17."""
    D = sreza_z17()
    b = PT.po_bumagam(D)
    c = b[(b["period"] == "full") & (b["vid"] == "chislo_pervyj_vse")].set_index("h")
    assert c.loc[22, "qlike_gibrid"] == 0 and "f_h5_lgbm 17" in c.loc[22, "chisla_vse"] and "f_h5_lgbm" in c.loc[22, "sostav_vse"]
    assert c.loc[1, "qlike_gibrid"] == 17 and "f_h5_lgbm" not in c.loc[1, "sostav_vse"]  # пул h1 — без прогнозов соседних горизонтов
    assert "f_harc" not in c.loc[22, "sostav_vse"]  # пустой ряд не участвует
    q = b[(b["period"] == "full") & (b["h"] == 22) & (b["vid"] == "bumaga")]
    assert (q["pervyj_vse"] == "f_h5_lgbm").all() and (q["pervyj_4"] == "Гибрид").all()  # среди трёх закрытых гибрид по-прежнему первый
    assert c.loc[22, "n_ryadov_vse"] == 7 and c.loc[1, "n_ryadov_vse"] == 6  # гибрид + ряды пула без пропусков: h22 — HAR-J, XGBoost, LightGBM, LSTM, HAR-J (точная), f_h5_lgbm; h1 — те же без f_h5_lgbm


def test_ustupaet_m17_nazyvaet_ryady_pula():
    D = sreza_z17()
    u = PT.m17_po_ryadam(D)
    x = u[(u["period"] == "full") & (u["h"] == 22)].set_index("ryad")
    assert bool(x.loc["f_h5_lgbm", "gibrid_ustupaet"]) and x.loc["f_h5_lgbm", "m17_ryad"] < x.loc["f_h5_lgbm", "m17_gibrid"]
    assert not bool(x.loc["HAR-J", "gibrid_ustupaet"])
    assert u[(u["period"] == "full_bez2022")]["m17_gibrid"].iloc[0] == pytest.approx(metr.m17(D[("full", 1)][D[("full", 1)]["date"].dt.year != 2022], "f_gib", (2017, 2025)), rel=1e-12)


# ---- п. 6: срез «только 05.01–03.02.2026» по бумагам --------------------------------------------------------------------------------------------
def test_po_bumagam_srez_2026():
    D = sreza_z17()
    b = PT.po_bumagam(D)
    s = b[(b["period"] == "y2026") & (b["h"] == 1)]
    P26 = D[("full2026", 1)][D[("full2026", 1)]["date"].dt.year == 2026]
    assert (s["vid"] == "bumaga").sum() == 17 and s[s["vid"] == "bumaga"]["n_strok"].sum() == len(P26)
    m = s[s["vid"] == "m17"].iloc[0]
    assert m["qlike_gibrid"] == pytest.approx(metr.m17(P26, "f_gib", (2026, 2026)), rel=1e-12)  # только строки 2026, не вся лента
    assert abs(m["qlike_gibrid"] - metr.m17(D[("full2026", 1)], "f_gib", (2017, 2026))) > 1e-4
    assert "строк" in m["pometka"] and "не статистика" in m["pometka"]
    bum = s[s["vid"] == "bumaga"].set_index("bumaga")
    assert PM.po_bumagam(P26, "f_gib", (2026, 2026)).sub(bum["qlike_gibrid"]).abs().max() < 1e-12


# ---- п. 3: решение проверки сдвига ------------------------------------------------------------------------------------------------------------------
def _sdvig_s_korr(monkeypatch, lvl: list, inc: list, h: int) -> dict:
    """`proverka_sdvig` с подставленными корреляциями (порядок вызовов: для k = −2…+1 — уровень, затем приращения)."""
    S, R = ryady_sdvig(False, n=60)
    seq = iter([x for pair in zip(lvl, inc) for x in pair])
    monkeypatch.setattr(SG, "_corr", lambda a, b: next(seq))
    return SG.proverka_sdvig(S, R, h, "t")


def test_reshenie_sdviga_h5_po_dopusku_a_ne_po_urovnyu(monkeypatch):
    r = _sdvig_s_korr(monkeypatch, [0.7105, 0.7020, 0.7020, 0.5836], [0.1407, -0.0192, 0.2503, -0.1489], 5)  # h5 Г7п: максимум по уровню при k = −2, разрыв 0,0085 < ε
    assert r["argmax_uroven"] == -2 and r["ok"] and r["reshenie"] == "по допуску и по приращениям"


def test_reshenie_sdviga_vse_varianty(monkeypatch):
    sil = [0.5, 0.6, 0.8, 0.3]  # максимум по уровню на k = 0
    assert _sdvig_s_korr(monkeypatch, sil, [0.0, 0.0, 0.5, 0.0], 5)["reshenie"] == "по уровню"
    assert _sdvig_s_korr(monkeypatch, [0.7105, 0.7020, 0.7020, 0.5], [0.1, 0.0, 0.2, 0.0], 1)["reshenie"] == "по допуску"  # h1: приращения не считаются решающими
    r = _sdvig_s_korr(monkeypatch, [0.72, 0.70, 0.70, 0.5], [0.1, 0.0, 0.3, 0.0], 5)  # разрыв 0,02 > ε: по уровню нет, по приращениям — да
    assert r["reshenie"] == "по приращениям" and r["ok"]
    r = _sdvig_s_korr(monkeypatch, [0.72, 0.70, 0.70, 0.5], [0.3, 0.0, 0.1, 0.0], 5)
    assert r["reshenie"] == "нет" and not r["ok"]


@pytest.mark.skipif(not SDVIG.exists(), reason="нет SDVIG_G7p.csv в копии")
def test_sdvig_g7p_reshenie_po_urovnyu_tolko_pri_maksimume_na_k0():
    d = pd.read_csv(SDVIG)
    assert (d[d["reshenie"] == "по уровню"]["argmax_uroven"] == 0).all()
    assert (d[d["argmax_uroven"] != 0]["reshenie"].str.contains("допуск")).all()


# ---- п. 4 в данных: LightGBM h5 — зёрна против среднего прогноза ------------------------------------------------------------------------------
@pytest.mark.skipif(not (PANEL_R7 / "PANEL_R7_full_h22.parquet").exists(), reason="нет панели круга 7 в копии")
def test_lightgbm_h5_zerna_i_srednij_prognoz_dayut_raznye_chisla():
    """Оговорка п. 4: М17 LightGBM h5 по зёрнам (среднее потерь зёрен — число записки) 0,62551, QLIKE среднего прогноза `f_lgbm` — 0,62541."""
    P = pd.read_parquet(PD.fajl_paneli(PANEL_R7, "full", 5))
    P = P[P["v_m17"]]
    a, b = metr.m17(P, PD.ZERNA, (2017, 2025)), metr.m17(P, "f_lgbm", (2017, 2025))
    assert round(a, 5) == 0.62551 and round(b, 5) == 0.62541


# ---- п. 4: подписи срезов PERIOD_2026 ---------------------------------------------------------------------------------------------------------------
def test_period_2026_podpisi_srezov_svoimi_imenami():
    D = sreza_z17()
    D |= {("full2026s", h): D[("full2026", h)] for h in PD.GOR}
    t = PT.period_2026(D)
    u = t[t["pul"] == "urezannyj"].drop_duplicates("srez").set_index("srez")["podpis"]
    assert "число периода" in u["2017_2026"]
    assert "число периода" not in u["2017_2025"] and "2017–2025" in u["2017_2025"]
    assert "число периода" not in u["2026_yan_fev"] and "05.01–03.02.2026" in u["2026_yan_fev"] and "не статистика" in u["2026_yan_fev"]
    assert "тест 2019" in t[t["srez"] == "t2019"]["podpis"].iloc[0]
