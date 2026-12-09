"""Круг 20, часть А (Z45, К23): слой Сг на синтетике с известным ответом и мутации (а)–(г) (крючки `pravila_sg`).
Календарь — рабочие дни с 2017-01-02 (без праздников): индекс сессии = номер рабочего дня; одна бумага AAA; горизонт 5 сессий. Старый гэп — индекс 100 (2017-05-22), его годовщина — 2018-05-22 (индекс 361)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_sg as SG

CAL = pd.bdate_range("2017-01-02", periods=900).to_numpy("datetime64[ns]")
H, G0, A0, D = 5, 100, 361, 350


def gap(i, ann, svod=None) -> dict:
    return dict(ticker="AAA", gap=pd.Timestamp(CAL[i]), announce_pit=pd.Timestamp(CAL[ann]), svod_pit=pd.Timestamp(CAL[ann if svod is None else svod]))


def panel(g2: dict, start=0, stop=700) -> pd.DataFrame:
    """Строки (date — сессия i, tp — i + 5); `g2` — записанное в панели g² на строке с tp = индекс."""
    i = np.arange(start, stop)
    return pd.DataFrame(dict(ticker="AAA", date=CAL[i], tp=CAL[i + H], div_s_g2=[g2.get(int(j) + H, 0.0) for j in i]))


def idx(P, col) -> np.ndarray:
    return np.searchsorted(CAL, P[col].to_numpy("datetime64[ns]"))


def test_godovshchina_blizhajshaya_sessiya_toj_zhe_kalendarnoj_daty():
    assert CAL[A0] == np.datetime64("2018-05-22") and SG.godovshchina(CAL[G0], CAL) == A0
    assert SG.godovshchina(np.datetime64("2016-02-29"), CAL) == int(np.searchsorted(CAL, np.datetime64("2017-02-28")))  # 29.02 -> 28.02
    assert SG.blizhajshaya(np.datetime64("2018-05-26"), CAL) == int(np.searchsorted(CAL, np.datetime64("2018-05-25")))  # суббота: пятница (1 сутки) ближе понедельника (2)
    assert SG.blizhajshaya(np.datetime64("2018-05-27"), CAL) == int(np.searchsorted(CAL, np.datetime64("2018-05-28")))  # воскресенье: понедельник (1 сутки)


def test_metka_stoit_v_okne_10_sessij_ot_godovshchiny_i_nigde_bolshe():
    P, ev = panel({G0: 0.04}), pd.DataFrame([gap(G0, 60)])
    m = SG.metki(P, ev, CAL)["metka"]
    assert sorted(idx(P[m], "tp")) == list(range(A0 - 10, A0 + 11))


def test_novyj_gap_snimaet_metku_v_den_izvestnosti_po_pravilu_i_ne_ranshe():
    ann = 356
    P, ev = panel({G0: 0.04}), pd.DataFrame([gap(G0, 60), gap(A0 + 3, ann)])
    m = SG.metki(P, ev, CAL)["metka"]
    d, tp = idx(P, "date"), idx(P, "tp")
    okno = (tp >= A0 - 10) & (tp <= A0 + 10)
    assert (m[okno] == (d[okno] < ann)).all() and m[okno & (d < ann)].any() and not m[okno & (d >= ann)].any()


@pytest.mark.parametrize("dist,snimaet", [(60, True), (61, False), (-60, True), (-61, False)])
def test_okno_novogo_gapa_pliusminus_60_sessij(dist, snimaet):
    P, ev = panel({G0: 0.04}), pd.DataFrame([gap(G0, 60), gap(A0 + dist, 50)])
    m = SG.metki(P, ev, CAL)["metka"]
    okno = (idx(P, "tp") >= A0 - 10) & (idx(P, "tp") <= A0 + 10) & (idx(P, "date") > 60)
    assert m[okno].any() != snimaet


def test_dva_proshlogodnih_gapa_beretsya_blizhajshij_po_godovshchine_pri_ravenstve_ranshij():
    P, ev = panel({G0: 0.04, G0 + 5: 0.09}), pd.DataFrame([gap(G0, 60), gap(G0 + 5, 60)])
    r = SG.metki(P, ev, CAL)
    s = lambda t: float(r["g2"][idx(P, "tp") == t][0])
    assert s(A0 + 7) == 0.09 and s(A0 + 3) == 0.09 and s(A0 - 9) == 0.04  # годовщины 361 и 366: tp 368 и 364 ближе ко второй, tp 352 вне окна второй
    P2, ev2 = panel({G0: 0.04, G0 + 6: 0.07}), pd.DataFrame([gap(G0, 60), gap(G0 + 6, 60)])
    assert float(SG.metki(P2, ev2, CAL)["g2"][idx(P2, "tp") == A0 + 3][0]) == 0.04  # годовщины 361 и 367, tp 364: равное удаление (3 и 3) — более ранний гэп


def test_gap_bez_stroki_paneli_i_gap_neizvestnyj_na_d_metki_ne_dayut():
    P, ev = panel({G0: 0.04}, start=120), pd.DataFrame([gap(G0, 60)])  # панель начинается позже tp = G0: записанного g² нет
    assert not SG.metki(P, ev, CAL)["metka"].any()
    P, ev = panel({G0: 0.04}), pd.DataFrame([gap(G0, A0 - 5)])  # гэп известен по правилу только с A0 − 5
    m, d = SG.metki(P, ev, CAL)["metka"], idx(P, "date")
    assert not m[d < A0 - 5].any() and m[(d >= A0 - 5) & (idx(P, "tp") <= A0 + 10)].any()


def test_gap_budushchego_ne_daet_metki_v_okne_vokrug_sebya():
    P, ev = panel({400: 0.05}), pd.DataFrame([gap(400, 50)])
    r = SG.metki(P, ev, CAL)
    assert not r["metka"][(idx(P, "tp") >= 390) & (idx(P, "tp") <= 410)].any()


def test_g2_proshlogo_ravno_nulyu_esli_zapisano_ne_bylo_a_stroka_ostayotsya_pomechennoj():
    P, ev = panel({G0: 0.0}), pd.DataFrame([gap(G0, 60)])
    r = SG.metki(P, ev, CAL)
    assert r["metka"].any() and (r["g2"] == 0).all()


def test_q_sootvetstvuet_formule_popadaniya_plus_1_k_pomechennym_plus_21_po_stroke_tp_do_nachala_mesyaca():
    date = pd.to_datetime(["2020-01-10", "2020-01-20", "2020-02-03", "2020-02-14", "2020-03-02", "2020-03-12"]).to_numpy("datetime64[ns]")
    tp = date + np.timedelta64(1, "D")
    metka, popal = np.array([1, 1, 1, 1, 0, 1], bool), np.array([0, 1, 0, 1, 0, 0], bool)
    q, n, a = SG.q_vpered(date, tp, metka, popal)
    assert n.tolist() == [0, 0, 2, 2, 4, 4] and a.tolist() == [0, 0, 1, 1, 2, 2]
    assert q.tolist() == [(x + 1) / (y + 21) for x, y in zip(a, n)] and q[0] == pytest.approx(1 / 21)


def test_popadanie_i_q_i_slagaemoe_ravno_q_na_c_na_g2_na_postanovke_s_tremya_gapami():
    P, ev = panel({G0: 0.04, A0: 0.06, 622: 0.05}), pd.DataFrame([gap(G0, 60), gap(A0, 358, svod=300), gap(622, 600)])
    r = SG.sloj(P, ev, CAL, np.full(len(P), 1.7))
    tp = idx(P, "tp")
    assert r["popal"][tp == A0].all() and r["metka"][tp == A0].all()  # строка tp = 361: date 356 < 358, гэп ещё не известен — метка стоит, попадание
    mes = P["date"].to_numpy("datetime64[M]")
    for i in np.flatnonzero(r["metka"])[::37]:
        pr = r["metka"] & (P["tp"].to_numpy("datetime64[ns]") < mes[i].astype("datetime64[ns]"))
        n, a = int(pr.sum()), int((pr & r["popal"]).sum())
        assert r["n"][i] == n and r["a"][i] == a
        assert r["q"][i] == pytest.approx((a + 1) / (n + 21)) and r["term"][i] == pytest.approx(r["q"][i] * 1.7 * r["g2"][i])
    assert (r["term"][~r["metka"]] == 0).all() and r["a"].max() >= 1


def test_kontrol_sdvigaet_godovshchinu_na_60_sessij_vpered():
    P, ev = panel({G0: 0.04}), pd.DataFrame([gap(G0, 60)])
    m = SG.metki(P, ev, CAL, SG.SDVIG_KONTROL)["metka"]
    assert sorted(idx(P[m], "tp")) == list(range(A0 + 50, A0 + 71))


def test_godovshchina_pozzhe_konca_kalendarya_metki_ne_dayut_i_ne_prilipaet_k_poslednej_sessii():
    """Гэп 700 (2019-09-?): годовщина позже конца календаря (900 сессий) — у строк у конца ленты (tp до 899) метки нет (раньше годовщина «прилипала» к последней сессии: метка по гэпу полугодовой давности)."""
    P, ev = panel({700: 0.04}, stop=895), pd.DataFrame([gap(700, 650)])
    assert SG.godovshchina(CAL[700], CAL) == -1 and not SG.metki(P, ev, CAL)["metka"].any()
    P2, ev2 = panel({G0: 0.04}, stop=895), pd.DataFrame([gap(G0, 60)])  # контроль: сдвинутая годовщина 361 + 60 внутри календаря — метки стоят, 361 + 600 — нет
    assert SG.metki(P2, ev2, CAL, SG.SDVIG_KONTROL)["metka"].any() and not SG.metki(P2, ev2, CAL, 600)["metka"].any()


# ---- утечка на синтетике и мутации -------------------------------------------------------------------------------------------------------------------
def postanovka():
    """Прошлогодний гэп 100; в этом году — гэп 371 (известен по правилу с 370, по своду — с 330): строка tp = 371 при date 366 — попадание с гэпом, не известным на d."""
    return panel({G0: 0.04, 371: 0.09}), pd.DataFrame([gap(G0, 60), gap(371, 370, svod=330)])


def vozmutit(P, ev, d=D):
    """Подмена всего, что на d не известно: гэпы с датой известности > d сдвинуты на 30 сессий; записанное g² строк date > d ×3; по прошлогодним гэпам — фиктивные события на годовщинах (известность d + 1) с записанным g² 0,5."""
    e2, P2, dd = ev.copy(), P.copy(), pd.Timestamp(CAL[d])
    nz = e2["announce_pit"] > dd
    e2.loc[nz, "gap"] = [pd.Timestamp(CAL[int(np.searchsorted(CAL, g.to_datetime64())) + 30]) for g in e2.loc[nz, "gap"]]
    P2.loc[P2["date"] > dd, "div_s_g2"] *= 3.0
    A = [int(np.searchsorted(CAL, (g + pd.DateOffset(years=1)).to_datetime64())) for g in ev["gap"]]  # годовщины независимо от крючка (в календаре нет праздников — день годовщины сессия)
    dec = [dict(ticker="AAA", gap=pd.Timestamp(CAL[a]), announce_pit=pd.Timestamp(CAL[d + 1]), svod_pit=pd.Timestamp(CAL[d + 1])) for a in A if a > d]
    for a in A:
        P2.loc[P2["tp"] == pd.Timestamp(CAL[a]), "div_s_g2"] = 0.5 if a > d else P2.loc[P2["tp"] == pd.Timestamp(CAL[a]), "div_s_g2"]
    return P2, pd.concat([e2, pd.DataFrame(dec)], ignore_index=True)


def raznica(P, ev, d=D) -> float:
    """Макс. |Δ| слагаемого, q и g² на строках date ≤ d при подмене неизвестного на d (должно быть 0)."""
    P2, ev2 = vozmutit(P, ev, d)
    a, b = (SG.sloj(X, E, CAL, np.full(len(X), 1.7)) for X, E in ((P, ev), (P2, ev2)))
    ok = idx(P, "date") <= d
    return float(max(np.abs(a["term"][ok] - b["term"][ok]).max(), np.abs(a["q"][ok] - b["q"][ok]).max(), np.abs(a["g2"][ok] - b["g2"][ok]).max()))


def test_postanovka_aktivna_i_prognoz_na_d_ne_menyaetsya_pri_podmene_neizvestnogo():
    P, ev = postanovka()
    r = SG.sloj(P, ev, CAL, np.full(len(P), 1.7))
    ok = idx(P, "date") <= D
    assert r["term"][ok].max() > 0 and r["popal"][idx(P, "tp") == 371].all() and r["metka"][idx(P, "tp") == 371].all()
    assert raznica(P, ev) == 0.0


def test_mutaciya_a_metka_po_gapu_tekushchego_goda_lovitsya():
    P, ev = postanovka()
    tp = idx(P, "tp")
    assert not SG.metki(P, ev, CAL)["metka"][(tp >= 375) & (tp <= 376)].any()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SG, "godovshchina", lambda G, cal: SG.blizhajshaya(G, cal))
        mp.setattr(SG, "proshlyj_izvesten", lambda G, ann, d: np.ones(len(d), bool))
        assert SG.metki(P, ev, CAL)["metka"][(tp >= 375) & (tp <= 376)].any()  # метка по гэпу 371 текущего года: строки вокруг него и после него
        assert raznica(P, ev) > 0


def test_mutaciya_b_novaya_vyplata_izvestna_po_svodu_a_ne_po_pravilu_lovitsya():
    P, ev = postanovka()
    d, tp = idx(P, "date"), idx(P, "tp")
    okno = (tp >= A0 - 10) & (tp <= A0 + 10) & (d < 370)
    assert SG.metki(P, ev, CAL)["metka"][okno].all()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SG, "data_novogo", lambda e: e["svod_pit"].to_numpy("datetime64[ns]"))
        assert not SG.metki(P, ev, CAL)["metka"][okno].any()  # по своду новый гэп «известен» с 330 — метку снял бы раньше правила


def test_mutaciya_v_q_so_strokami_tp_bolshe_d_lovitsya():
    P, ev = postanovka()
    assert raznica(P, ev) == 0.0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SG, "granica_q", lambda nachalo, d: np.full(len(d), np.datetime64("2200-01-01"), "datetime64[ns]"))
        assert raznica(P, ev) > 0


def test_mutaciya_g_g2_tekushchego_a_ne_proshlogodnego_gapa_lovitsya():
    P, ev = postanovka()
    ok = idx(P, "date") <= D
    r0 = SG.metki(P, ev, CAL)
    assert r0["g2"][ok & r0["metka"]].max() == pytest.approx(0.04)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SG, "vybrat_gap_g2", lambda Gp, Gc: Gc)
        r = SG.metki(P, ev, CAL)
        assert r["g2"][ok & r["metka"]].max() == pytest.approx(0.09)  # g² текущего гэпа 371 вместо прошлогоднего 0.04
        assert raznica(P, ev) > 0
