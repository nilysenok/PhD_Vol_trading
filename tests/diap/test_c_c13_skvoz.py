"""Ц18д: проводка поля `portfel` в `c_dvizhok.poschitat` (C_KONTRAKT_DOP6.md, разделы 2, 7) — сквозные тесты на синтетическом `rynok`,
настоящие модули. Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию): комиссия по участникам; комиссия дважды;
вес не применён; журнал не из сделок участников; участники с `razmer` варианта; плечо по участникам.
Ручные позиции участников — подмена `c_dvizhok._odin`; случайный рынок — настоящие события (виды 1203, 1207, 1304 с круга 13).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, SK)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvizhok as D  # noqa: E402
import c_dvojniki as DJ  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_otbor_bumag as OB  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_portfel as PF  # noqa: E402
import c_posle as P  # noqa: E402
import c_predel_dnya as PD  # noqa: E402
import c_signaly as S  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as V  # noqa: E402
import c_ves_atr as VA  # noqa: E402
import c_chast as CH  # noqa: E402
import test_c_c4 as C4  # noqa: E402
import test_c_c12_skvoz as K  # noqa: E402

SLOTY, NDNEI, KOM = K.SLOTY, K.NDNEI, 0.0005
S5 = {**K.S5B, "vhod_s": "18:00"}
S5_1203 = {**S5, "portfel": [{}, {"vhod_s": "18:30"}]}
S5_1207 = {**S5, "otbor_bumag": K.OTB, "portfel": [{}, {"vhod_s": "18:30"}]}
S6 = {k: v for k, v in K.S6B.items() if k != "vtoroe"}
S6_1304 = {**S6, "portfel": [{"otkl_atr": a, "filtr_obem": b} for a in (0.3, 0.5) for b in (0.5, 1.0)]}
_S6B = {k: v for k, v in S6.items() if k not in ("derzhat_dnej", "vyhod_okno", "vhod_s")}   # вид S6: выход первого участника 18:00 = вход второго
S6_ZACHET = {**_S6B, "perenos": True, "derzhat_dnej": 1, "vhod_s": "18:00", "vyhod_okno": ["10:00", "10:30"],
             "portfel": [{"vremya_vyhoda": "18:00", "perenos": False, "derzhat_dnej": None, "vyhod_okno": None, "vhod_s": None}, {}]}
VIDY = {"1203": S5_1203, "1207": S5_1207, "1304": S6_1304, "zachet": S6_ZACHET}


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P),
                    ("c_otbor_bumag", OB), ("c_ves_atr", VA), ("c_chast", CH), ("c_predel_dnya", PD), ("c_portfel", PF)):
        monkeypatch.setitem(sys.modules, imya, m)


def rynok_zapret(d, dni_zapreta=()):
    """Как `K.rynok_cen`, но с `zapret_div` на всех барах дней с номерами `dni_zapreta`."""
    vr = K.vremya(pd.bdate_range("2021-03-01", periods=NDNEI))
    zap = np.repeat(np.isin(np.arange(NDNEI), list(dni_zapreta)), SLOTY)
    extra = {"zapret_div": zap} if len(dni_zapreta) else {}
    dfs = {t: K.lenta(vr, o, h, l, c, v, **K.kolonki(o, h, l, c, v), **extra) for t, (o, h, l, c, v) in d.items()}
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    return r


def schet(op, rynok):
    return D.poschitat(rynok, op, s_poziciyami=True)


def uchastniki(op):
    return PF.uchastniki(op)


def poz_bumagi(rez, t):
    return rez["pozicii"].query("ticker == @t")["poz"].to_numpy()


def odinochnye(op, rynok):
    return [schet(ok, rynok) for ok in uchastniki(op)]


# ---------- позиция = сумма одиночных прогонов участников ----------

@pytest.mark.parametrize("imya", sorted(VIDY))
def test_poziciya_portfelya_ravna_summe_odinochnyh_pobitno(imya):
    r = rynok_zapret(K.ceny(7))
    op = VIDY[imya]
    rez, odin = schet(op, r), odinochnye(op, r)
    assert sum(len(o["sdelki"]) for o in odin) > 5
    for t in r["bumagi"]:
        s = np.zeros(len(poz_bumagi(rez, t)))
        for o in odin:
            s = s + (1.0 / len(odin)) * poz_bumagi(o, t)
        np.testing.assert_array_equal(poz_bumagi(rez, t), 1.0 * s)
    assert any((poz_bumagi(rez, t) != 0).any() for t in r["bumagi"])


def test_odin_uchastnik_s_dolej_1_ravno_odinochnomu_opisaniyu():
    r = rynok_zapret(K.ceny(7))
    op = V.normalizovat(S5)
    poz, sd, tab = D._odin(r, op)
    p2, sd2, dop = PF.slozhit([(poz, sd, tab, "h")], 1.0)
    for t in r["bumagi"]:
        np.testing.assert_array_equal(p2[t], poz[t])
    assert dop["vzaimozachet"] == 0.0 and len(sd2) == len(sd)
    pd.testing.assert_frame_equal(sd2.reset_index(drop=True), sd.sort_values(["vhod", "ticker"], kind="stable").reset_index(drop=True))
    rez = D.poschitat(r, S5, s_poziciyami=True)
    for t in r["bumagi"]:
        np.testing.assert_array_equal(poz_bumagi(rez, t), poz[t])
    assert "portfel" not in rez["sluzhebnoe"] and "vzaimozachet" not in rez["sluzhebnoe"]


# ---------- взаимозачёт: A выходит, B входит на одном баре ----------

def _ruchnoj(monkeypatch, r, razmer=1.0, a=(10, 30), b=(30, 50)):
    def odin(rynok, op):
        poz = {t: np.zeros(len(rynok["bary"][t])) for t in rynok["bumagi"]}
        lo, hi = a if op["filtr_obem"] == 1.5 else b
        poz["A"][lo:hi] = 1.0
        return poz, D._pustye_sdelki(), None
    monkeypatch.setattr(D, "_odin", odin)
    return D.poschitat(r, {**S5, "razmer": razmer, "portfel": [{"filtr_obem": 1.5}, {"filtr_obem": 2.0}]}, s_poziciyami=True)


def test_vzaimozachet_komissii_net_ravno_summe_net_uchastnikov_plyus_V(monkeypatch):
    r = rynok_zapret(K.ceny(7))
    rez = _ruchnoj(monkeypatch, r)
    pa = poz_bumagi(rez, "A")
    np.testing.assert_array_equal(pa[:50], np.r_[np.zeros(10), np.full(40, 0.5)])      # на баре 30 сумма не меняется
    da = rez["dni"].query("ticker == 'A'").reset_index(drop=True)
    assert da.loc[0, "komissiya"] == pytest.approx(KOM * 1.0, abs=1e-15)               # вход 0,5 и выход 0,5; на баре 30 — ничего
    bary = r["bary"]["A"]
    p1, p2 = np.zeros(len(bary)), np.zeros(len(bary))
    p1[10:30], p2[30:50] = 1.0, 1.0
    n1, n2 = (E.v_dni(bary, p)["net"].to_numpy() for p in (p1, p2))
    ozh = (n1 + n2) / 2
    ozh[0] += KOM
    np.testing.assert_allclose(da["net"].to_numpy(), ozh, atol=1e-14, rtol=0)
    assert rez["sluzhebnoe"]["vzaimozachet"] == pytest.approx(KOM, abs=1e-15)
    assert [x["dolya"] for x in rez["sluzhebnoe"]["portfel"]] == [0.5, 0.5]


def test_razmer_s_umnozhaet_ryad_razmera_1(monkeypatch):
    r = rynok_zapret(K.ceny(7))
    a, b = _ruchnoj(monkeypatch, r, 1.0), _ruchnoj(monkeypatch, r, 0.6)
    ozh = DJ.umnozhit(a["dni"], 0.6)
    pd.testing.assert_frame_equal(b["dni"], ozh, check_exact=False, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(poz_bumagi(b, "A"), 0.6 * poz_bumagi(a, "A"), rtol=1e-15)
    assert b["sluzhebnoe"]["vzaimozachet"] == pytest.approx(0.6 * a["sluzhebnoe"]["vzaimozachet"], rel=1e-12)


def test_razmer_dvizhka_na_real_ravno_umnozhit_na_s():
    r = rynok_zapret(K.ceny(7))
    a, b = schet({**S5_1203, "razmer": 1.0}, r), schet({**S5_1203, "razmer": 0.5}, r)
    pd.testing.assert_frame_equal(b["dni"], DJ.umnozhit(a["dni"], 0.5), check_exact=False, rtol=1e-12, atol=1e-15)
    pd.testing.assert_series_equal(b["sdelki"]["rezultat"], a["sdelki"]["rezultat"] * 0.5, check_exact=False, rtol=1e-12)
    assert (b["sdelki"]["ves"] == a["sdelki"]["ves"] * 0.5).all() and len(a["sdelki"]) > 0


# ---------- тождество Σ net − Σ rezultat = V ----------

@pytest.mark.parametrize("imya", sorted(VIDY))
def test_net_minus_rezultat_ravno_vzaimozachetu(imya):
    r = rynok_zapret(K.ceny(7))
    op = V.normalizovat(VIDY[imya])
    rez = schet(op, r)
    uch = odinochnye(op, r)
    suma_uch = sum(o["dni"]["net"].sum() for o in uch) / len(uch)
    assert rez["dni"]["net"].sum() - suma_uch == pytest.approx(rez["sluzhebnoe"]["vzaimozachet"], abs=1e-9)
    assert rez["sluzhebnoe"]["vzaimozachet"] >= 0
    assert len(rez["sdelki"]) == sum(len(o["sdelki"]) for o in uch) == sum(x["sdelok"] for x in rez["sluzhebnoe"]["portfel"])
    ves = np.sort(rez["sdelki"]["ves"].to_numpy())
    np.testing.assert_allclose(ves, np.sort(np.concatenate([o["sdelki"]["ves"].to_numpy() / len(uch) for o in uch])), rtol=1e-15)
    rezult = sum(o["sdelki"]["rezultat"].sum() for o in uch) / len(uch)
    assert rez["sdelki"]["rezultat"].sum() == pytest.approx(rezult, abs=1e-12)


def test_vzaimozachet_polozhitelen_na_realnyh_signalah():
    r = rynok_zapret(K.ceny(7))
    z = {i: schet(VIDY[i], r)["sluzhebnoe"]["vzaimozachet"] for i in VIDY}
    assert z["zachet"] > 0.01 and min(z.values()) >= 0     # выход первого участника в 18:00 и отложенный вход второго — один бар


# ---------- порча будущего ----------

@pytest.mark.parametrize("imya", sorted(VIDY))
def test_porcha_cen_posle_T_ne_menyaet_pozicii_do_T(imya):
    op, T = VIDY[imya], 45 * SLOTY + 20
    a, b = schet(op, rynok_zapret(K.ceny(7))), schet(op, rynok_zapret(K.ceny(7, T, 99)))
    pa, pb = a["pozicii"], b["pozicii"]
    do_T = pa["vremya"] <= pa["vremya"].unique()[T]
    assert do_T.sum() > 0 and (pa["poz"][do_T] != 0).any()
    np.testing.assert_array_equal(pa["poz"][do_T].to_numpy(), pb["poz"][do_T].to_numpy())
    assert not np.array_equal(pa["poz"][~do_T].to_numpy(), pb["poz"][~do_T].to_numpy())
    den_T = pd.bdate_range("2021-03-01", periods=NDNEI)[45]
    da, db = a["dni"][a["dni"]["den"] < den_T].reset_index(drop=True), b["dni"][b["dni"]["den"] < den_T].reset_index(drop=True)
    pd.testing.assert_frame_equal(da, db)


# ---------- запрет входа перед отсечкой — у каждого участника по его бару ----------

def test_zapret_vhoda_pered_otsechkoj_u_kazhdogo_uchastnika():
    dni_z = set(range(5, NDNEI, 4))
    r0, r1 = rynok_zapret(K.ceny(7)), rynok_zapret(K.ceny(7), dni_z)
    rez, odin = schet(S5_1203, r1), odinochnye(S5_1203, r1)
    assert not all(np.array_equal(poz_bumagi(schet(S5_1203, r0), t), poz_bumagi(rez, t)) for t in r1["bumagi"])
    zap = np.repeat(np.isin(np.arange(NDNEI), list(dni_z)), SLOTY)
    for t in r1["bumagi"]:
        ozh = sum((1.0 / len(odin)) * poz_bumagi(o, t) for o in odin)
        np.testing.assert_array_equal(poz_bumagi(rez, t), ozh)
    for ok in uchastniki(S5_1203):                                                  # у каждого участника по его бару исполнения
        for t in r1["bumagi"]:
            b = r1["bary"][t]
            ispoln = np.append(b["zapret_div"].to_numpy(bool), False)[E._bar_ispolneniya(b, V.minuty(ok["vhod_s"]))]
            p = poz_bumagi(schet(ok, r1), t)
            pr = np.r_[0.0, p[:-1]]
            assert ispoln.any() and not ((np.abs(p) > np.abs(pr)) & ispoln & (pr == 0)).any()
    assert zap.any()


# ---------- top_n у участников свой ----------

def test_top_n_uchastnikov_ne_obshchij():
    r = rynok_zapret(K.ceny(7))
    op = {**S6, "top_n": 1, "portfel": [{"otkl_atr": 0.2}, {"otkl_atr": 0.3}, {"otkl_atr": 0.4}, {"otkl_atr": 0.5}]}
    rez, odin = schet(op, r), odinochnye(op, r)
    chislo = lambda x: sum((poz_bumagi(x, t) != 0).astype(int) for t in r["bumagi"])  # noqa: E731
    assert all(chislo(o).max() <= 1 for o in odin)
    assert chislo(rez).max() > 1
    assert sum(np.abs(poz_bumagi(rez, t)) for t in r["bumagi"]).max() <= 1.0 + 1e-12


# ---------- плечо по сумме ----------

def test_plecho_po_summe_portfelya(monkeypatch):
    """`razmer` ≤ 1 и доли 1/K: сумма выпуклая, превысить плечо может только участник, минуя собственную проверку (здесь — подмена `_odin`)."""
    r = rynok_zapret(K.ceny(7))
    monkeypatch.setattr(E, "N_BUMAG", 2)
    chislo = {"n": 2}

    def odin(rynok, op):
        poz = {t: np.zeros(len(rynok["bary"][t])) for t in rynok["bumagi"]}
        for t in "ABC"[:chislo["n"]]:
            poz[t][10:30] = 1.0                                                      # Σ|poz| = chislo / N
        return poz, D._pustye_sdelki(), None
    monkeypatch.setattr(D, "_odin", odin)
    op = {**S5, "portfel": [{"filtr_obem": 1.5}, {"filtr_obem": 2.0}]}
    assert D.poschitat(r, op)["dni"]["eksp"].max() > 0                               # Σ = N: в пределе
    chislo["n"] = 3
    with pytest.raises(E.OshibkaYadra):                                              # сумма долей 1 → Σ|poz| = 3 > 2
        D.poschitat(r, op)


# ---------- стресс и годовые Шарпы — по результату портфеля ----------

def _stavka(r):
    return pd.Series(0.05, index=pd.date_range(pd.Timestamp(r["dni"][0]) - pd.Timedelta(days=5), periods=NDNEI * 2))


def test_stress_obshchee_na_rezultate_portfelya_chitaet_sdelki_uchastnikov():
    r = rynok_zapret(K.ceny(7))
    rez, odin = schet(S5_1203, r), odinochnye(S5_1203, r)
    n = sum(len(o["sdelki"]) for o in odin)
    okno = (pd.Timestamp(r["dni"][0]), pd.Timestamp(r["dni"][-1]))
    assert n >= 20
    s = ST.stress_obshchee(rez, _stavka(r), list(r["bumagi"]), {"R": okno}, PK)
    assert s["sdelok_R"] == n == len(rez["sdelki"])
    assert s["ubrano_sdelok_5pct"] == max(1, round(0.05 * n)) and s["ubrano_sdelok"] == max(1, round(0.01 * n))
    dni1, k = ST.bez_luchshih_sdelok(rez["dni"], rez["sdelki"], okno)
    luch = rez["sdelki"].sort_values("rezultat", ascending=False).iloc[0]
    assert k == s["ubrano_sdelok"] and luch["rezultat"] > 0
    assert dni1["net"].sum() == pytest.approx(rez["dni"]["net"].sum() - rez["sdelki"].nlargest(k, "rezultat")["rezultat"].sum(), abs=1e-12)


def test_godovye_sharpy_po_dni_portfelya():
    r = rynok_zapret(K.ceny(7))
    rez = schet(S5_1203, r)
    okno = (pd.Timestamp(r["dni"][0]), pd.Timestamp(r["dni"][-1]))
    g = ST.sharpe_po_godam(rez["dni"], _stavka(r), okno, list(r["bumagi"]), PK, gody=(2021,))
    rp = PK.ryad_portfelya(rez["dni"], _stavka(r), okno, list(r["bumagi"]))
    ozh = PK.srez_goda(rp, pd.Timestamp(2021, 1, 1), pd.Timestamp(2021, 12, 31))["sharpe_ew"]
    assert np.isfinite(ozh) and g[2021] == pytest.approx(ozh, rel=1e-12)
    d2 = rez["dni"].copy()
    d2["net"] = d2["net"] * 1.5 + 0.001 * np.arange(len(d2)) % 7e-3                  # другой дневной ряд → другой Шарп: ряд берётся из `dni`
    assert ST.sharpe_po_godam(d2, _stavka(r), okno, list(r["bumagi"]), PK, gody=(2021,))[2021] != pytest.approx(g[2021], rel=1e-6)


# ---------- без поля — прежнее ----------

def test_bez_polya_pobitno_prezhnee():
    r = rynok_zapret(K.ceny(7))
    op = V.normalizovat(S5)
    poz, sd = P.schitat(r, op, None) if P.nuzhen(op) else D._Raschet(r, op, None).schitat()
    rez = D.poschitat(r, S5, s_poziciyami=True)
    for t in r["bumagi"]:
        np.testing.assert_array_equal(poz_bumagi(rez, t), poz[t])
        pd.testing.assert_frame_equal(rez["dni"].query("ticker == @t").reset_index(drop=True).drop(columns="ticker"),
                                      E.v_dni(r["bary"][t], poz[t]).reset_index(drop=True))
    assert set(rez["sluzhebnoe"]) == {"vynuzhdennyh_perenosov", "sekund"} and len(rez["sdelki"]) == len(sd)
