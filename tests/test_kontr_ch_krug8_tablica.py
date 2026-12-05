"""K11: таблицы круга 8 — сборка строк (попытки 235–258, столбцы как в KRUG_3.csv + столбцы U07), лучший без контроля U07, сводка, ничьи, параметры, якорь Z03, DSR (231 попытка в дисперсии),
текст итога; и, если счёт уже сделан, проверка готовых KRUG_8*.csv (мера, планка, вырожденность пересчитаны из показателей; якорь сошёлся). Без сети и без куба."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import krug2_tablicy as kt, krug3_tablicy as kt3, krug8_dop as dop, krug8_itog as itog, krug8_karta as k8, krug8_tablicy as kt8, krug_mera as km

DOCS = Path(__file__).resolve().parents[1] / "docs/plany/kontr/chestnyj"


def zn_ideal(ekspoziciya=None, sdvig=0.0):
    """Показатели «ровно по цели» (+ сдвиг доли отклонения Шарпа); экспозиции — заданные."""
    zn = {(s, k): c * (1 + sdvig if k == "sharpe_izbytochnyj" else 1) for s in ("S1", "S2") for k, c in zip(km.KL, km.CELI[s])}
    if ekspoziciya is not None:
        zn[("S1", "ekspoziciya_pct")], zn[("S2", "ekspoziciya_pct")] = ekspoziciya
    zn[("S1/S2", "korrelyaciya")] = 0.67
    return zn


MERY_U07 = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
KVANT = {c: float(i) for i, c in enumerate(kt.QUANTILI)}


def fake_res():
    """U01 — вырожденный (экспозиция 1 %); U07 — мера медиан 1 % (наименьшая, невырожденный: в «лучшие» входить не должен); U02 — сдвиг Шарпа 4 %, дальше растёт на 4 п. п.; +1 п. п. на исполнение."""
    res = {}
    for i, v in enumerate(k8.KARTA_8):
        for e in range(3):
            if v.nomer == k8.KONTROL:
                res[(v.nomer, e)] = {"zn": zn_ideal(None, 0.01), "vybory": {}, "poz": None, "mery": MERY_U07, "kvantili": KVANT, "povtory": []}
            else:
                res[(v.nomer, e)] = {"zn": zn_ideal((1.0, 1.0) if i == 0 else None, 0.0 if i == 0 else 0.04 * i + 0.01 * e), "vybory": {}, "poz": None}
    return res


@pytest.fixture(scope="module")
def df():
    return kt8.tablica_kruga(k8.KARTA_8, fake_res(), {v.nomer: "да" for v in k8.KARTA_8}, k8.KARTA_8)


def test_tablica_24_stroki_popytki_235_258_stolbcy_kak_v_KRUG_3_i_dop_U07(df):
    k3 = list(pd.read_csv(DOCS / "KRUG_3.csv").columns)
    assert len(df) == 24 and list(df.popytka) == list(range(235, 259))
    assert list(df.columns)[:len(k3)] == k3 and list(df.columns)[len(k3):] == ["mera_mediannyh_pct"] + list(kt.QUANTILI)
    assert list(df.variant[::3]) == [f"U{i:02d}" for i in range(1, 9)] and list(df.ispolnenie[:3]) == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"]
    assert df[df.variant != "U07"][list(kt.QUANTILI) + ["mera_mediannyh_pct"]].isna().all().all()


def test_U07_stroka_mediany_kvantili_mera_mediannyh(df):
    u = df[(df.variant == "U07") & (df.ispolnenie == "zakrytie_d")].iloc[0]
    assert abs(u.mera_pct - 30.0) < 1e-12 and u.planka == "нет", "mera_pct — медиана мер повторов"
    assert abs(u.mera_mediannyh_pct - 1.0) < 1e-9, "мера медиан показателей (сдвиг Шарпа 1 %)"
    assert [u[c] for c in kt.QUANTILI] == [float(i) for i in range(6)]


def test_mera_planka_vyrozhdennost_pereschitany_iz_pokazatelej(df):
    z1 = df[df.variant == "U01"]
    assert (z1.vyrozhdennyj == "да").all() and (df[df.variant != "U01"].vyrozhdennyj == "нет").all()
    z2 = df[(df.variant == "U02") & (df.ispolnenie == "zakrytie_d")].iloc[0]
    assert abs(z2.mera_pct - 4.0) < 1e-9 and z2.planka == "±5 %"


def test_luchshij_bez_kontrolya_U07_bez_vyrozhdennyh_nichya_po_popytke(df):
    assert kt8.luchshij(df) == "U02", "U07 (мера медиан 1 %, медиана мер 30 %) и вырожденный U01 в лучшие не входят"
    d1 = df.copy()
    d1.loc[(d1.variant == "U07") & (d1.ispolnenie == "zakrytie_d"), "mera_pct"] = 0.0
    assert kt8.luchshij(d1) == "U02", "контроль с нулевой мерой не лучший"
    d2 = df.copy()
    d2.loc[(d2.variant == "U04") & (d2.ispolnenie == "zakrytie_d"), "mera_pct"] = d2[(d2.variant == "U02") & (d2.ispolnenie == "zakrytie_d")].mera_pct.iloc[0]
    assert kt8.luchshij(d2) == "U02", "ничья по мере — меньший номер попытки"
    assert kt8.luchshij(df.assign(vyrozhdennyj="да")) is None
    d3 = df.copy()
    d3.loc[(d3.variant == "U07") & (d3.ispolnenie == "zakrytie_d"), "mera_pct"] = 0.0
    assert kt3.luchshij(d3) == "U07", "прежняя функция круга 3 контроль не знает (взяла бы U07) — поэтому у круга 8 своя"


def test_svodka_mediany_kontrol_ne_lushij(df):
    sv = kt8.svodka(df)
    assert list(sv.ispolnenie) == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"] and list(sv.luchshij_nevyrozhdennyj) == ["U02"] * 3 and list(sv.vyrozhdennyh_iz_7) == [1] * 3
    d0 = df[df.ispolnenie == "zakrytie_d"]
    assert abs(sv.mediana_mery_8_pct[0] - float(d0.mera_pct.median())) < 1e-12
    nev = d0[(d0.vyrozhdennyj == "нет") & (d0.variant != "U07")]
    assert abs(sv.mediana_mery_nevyrozhd_pct[0] - float(nev.mera_pct.median())) < 1e-12 and len(nev) == 6


def test_protiv_sluchajnogo_24_stroki_perc_ot_W13(df):
    p = kt3.protiv_sluchajnogo({8: df}, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv"))
    assert len(p) == 24 and set(p.krug) == {8} and (p.povtorov == 200).all() and p.perc_mera.between(0, 100).all()


def _vyb(oc_gruppy):
    return {("S1", "A", 2022): {"gruppy": oc_gruppy[0]}, ("S1", "B", 2022): {"gruppy": oc_gruppy[1]}, ("S2", "A", 2022): {"gruppy": oc_gruppy[2]}}


def test_tablica_nichej_izvestnyj_otvet_neskolko_grupp():
    g = [[np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0])],          # обе группы постоянны
         [np.array([2.0, 1.0, 1.0]), np.array([3.0, 3.0])],          # одна постоянна
         [np.array([-np.inf] * 4), np.array([1.0, 2.0])]]            # одна постоянна (−∞ равны)
    res = {(v.nomer, e): {"vybory": _vyb(g)} for v in k8.KARTA_8[:1] for e in range(3)}
    n = dop.tablica_nichej(k8.KARTA_8[:1], res)
    assert list(n.kletok) == [3] * 3 and np.allclose(n.dolya_kletok_vse_ocenki_ravny, 1 / 3) and np.allclose(n.dolya_kletok_hotya_by_v_odnoj_gruppe, 1.0)
    assert np.allclose(n.srednee_chislo_razlichnyh_ocenok, np.mean([(1 + 1) / 2, (2 + 1) / 2, (1 + 2) / 2])) and list(n.grupp_ocenok) == [2] * 3


def test_tablica_parametrov_U03_stroka_na_kletku_i_U02_stroka_na_kombinaciyu():
    r = {("S1", "AFLT", 2022): {"ks": np.array([0, 1, 2592, 0]), "gruppy": [np.array([0.5, 0.4, 0.3, 0.5])], "procent": 10}}
    res = {(v.nomer, e): {"vybory": r} for v in k8.KARTA_8 for e in range(3)}
    u3 = [v for v in k8.KARTA_8 if v.nomer == "U03"][0]
    p = kt8.tablica_parametrov(u3, res)
    assert len(p) == 3 and list(p.n_strok_nabora) == [4] * 3 and list(p.n_razlichnyh_kombinacij) == [3] * 3 and list(p.n_signalov) == [2] * 3
    assert np.allclose(p.dolya_modalnogo_signala, 3 / 4) and np.allclose(p.max_sharpe_okna, 0.5) and list(p.procent_verhnih_p) == [10] * 3
    u2 = [v for v in k8.KARTA_8 if v.nomer == "U02"][0]
    r2 = {("S1", "AFLT", 2022): {"top10": [(k, 1.0 * k) for k in range(50)], "rezerv": None}}
    p2 = kt8.tablica_parametrov(u2, {(u2.nomer, e): {"vybory": r2} for e in range(3)})
    assert len(p2) == 150 and set(p2.rang) == set(range(1, 51))


def test_popytki_sharpe_dlya_DSR_231_popytka(df):
    s = dop.popytki_sharpe(DOCS, df)
    assert len(s["S1"]) == len(s["S2"]) == 231 == k8.POPYTOK_PROSHLYH_V_DISPERSII + 24 and k8.N_POPYTOK == 258
    assert np.isfinite(s["S1"]).all() and np.isfinite(s["S2"]).all()
    assert pd.read_csv(DOCS / "KRUG_6.csv").shape[0] == 21 and sum(pd.read_csv(DOCS / f"KRUG_{i}.csv").shape[0] for i in range(1, 7)) == 207


# ---- якорь Z03 -----------------------------------------------------------------------------------------------------------------------------------
def _yakor_res():
    z = pd.read_csv(DOCS / "KRUG_5.csv").query("variant == 'Z03'")
    res = {}
    for e, r in enumerate(z.itertuples()):
        zn = {(s, k): getattr(r, f"{s}_{k}") for s in ("S1", "S2") for k in km.KL}
        zn[("S1/S2", "korrelyaciya")] = r.korr_S1_S2
        res[(k8.YAKOR.nomer, e)] = {"zn": zn, "vybory": {}, "poz": None}
    n5 = pd.read_csv(DOCS / "KRUG_5_nichi.csv").query("variant == 'Z03'")
    nichi = pd.DataFrame({"dolya_kletok_vse_ocenki_ravny": list(n5.dolya_kletok_vse_50_ocenok_ravny), "srednee_chislo_razlichnyh_ocenok": list(n5.srednee_chislo_razlichnyh_ocenok)})
    return res, nichi


def test_yakor_Z03_sovpadaet_na_ideale_i_ne_sovpadaet_pri_sdvige_na_1e_6():
    res, nichi = _yakor_res()
    y = dop.tablica_yakorya(res, DOCS, nichi)
    assert len(y) == 3 and y.ok.all() and (y.maks_raznica < 1e-9).all()
    res[(k8.YAKOR.nomer, 1)]["zn"][("S2", "sharpe_izbytochnyj")] += 1e-6
    assert list(dop.tablica_yakorya(res, DOCS, nichi).ok) == [True, False, True], "расхождение Шарпа 1e-6 — якорь обязан не сойтись"
    res, nichi = _yakor_res()
    nichi.loc[2, "dolya_kletok_vse_ocenki_ravny"] += 0.01
    assert list(dop.tablica_yakorya(res, DOCS, nichi).ok) == [True, True, False], "расхождение ничьих — тоже не сходится"


def test_itog_tekst_chitaemyj_i_ozhidanie(df):
    sv = kt8.svodka(df)
    protiv = kt3.protiv_sluchajnogo({8: df}, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv"))
    dsr = pd.DataFrame([{"variant": "U02", "strategiya": "S1", "ispolnenie": "zakrytie_d", "sharpe": 0.2, "ci95_nizh": -0.5, "ci95_verh": 0.9, "N_popytok": 258, "porog_SR0_god": 0.8, "DSR": 0.1,
                         "T_dnej": 1062, "popytok_v_dispersii": 231}])
    nichi = pd.DataFrame([{"variant": v.nomer, "ispolnenie": "zakrytie_d", "kletok": 136, "dolya_kletok_vse_ocenki_ravny": 0.3, "dolya_kletok_hotya_by_v_odnoj_gruppe": 0.5,
                           "srednee_chislo_razlichnyh_ocenok": 4.0, "grupp_ocenok": 1} for v in k8.KARTA_8])
    yakor = pd.DataFrame([{"ispolnenie": e, "maks_raznica": 0.0, "mera_krug8": 86.0, "ok": True} for e in ("zakrytie_d", "otkrytie_d1", "zakrytie_d1")])
    m = itog.mera_z03(pd.read_csv(DOCS / "KRUG_5.csv"))
    t = itog.tekst(df, sv, protiv, dsr, "U02", m, nichi, yakor, ["факт"])
    assert "258" in t and "| U02 |" in t and "U07" in t and "перцентил" in t and "Сбылось ли ожидание" in t and "1. Лучшая невырожденная мера" in t and "231" in t
    t0 = itog.tekst(df.assign(vyrozhdennyj="да"), sv, protiv, None, None, m, nichi, yakor)
    assert "Невырожденных вариантов при закрытии d нет" in t0
    assert 85.9 < m < 86.1, m


# ---- готовые таблицы (после счёта) ----------------------------------------------------------------------------------------------------------------
def _gotov(imya):
    f = DOCS / imya
    if not f.exists():
        pytest.skip(f"{imya} ещё не посчитан")
    return pd.read_csv(f)


def test_gotovye_KRUG_8_csv_pereschityvaetsya_iz_pokazatelej():
    d = _gotov("KRUG_8.csv")
    assert len(d) == 24 and list(d.popytka) == list(range(235, 259)) and list(d.chestnost) == ["да"] * 24
    for r in d.itertuples():
        zn = {(s, k): getattr(r, f"{s}_{k}") for s in ("S1", "S2") for k in km.KL}
        m = km.mera(km.otkloneniya(zn))
        if r.variant == k8.KONTROL:                                          # у U07 показатели — медианы, mera_pct — медиана мер, mera_mediannyh_pct — мера медиан
            assert abs(m - r.mera_mediannyh_pct) < 1e-6 and r.mera_q05 <= r.mera_pct <= r.mera_q95
        else:
            assert abs(m - r.mera_pct) < 1e-6 and km.planka(m) == r.planka
        assert (r.vyrozhdennyj == "да") == km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct)


def test_gotovye_pomoshchnye_tablicy():
    d = _gotov("KRUG_8.csv")
    p, n, u, y = _gotov("KRUG_8_protiv_sluchajnogo.csv"), _gotov("KRUG_8_nichi.csv"), _gotov("KRUG_8_u07_povtory.csv"), _gotov("KRUG_8_yakor.csv")
    assert len(p) == 24 and set(p.variant) == set(d.variant) and len(n) == 24 and set(n.variant) == set(d.variant) and len(u) == 150
    assert len(y) == 3 and y.ok.all() and (y.maks_raznica < 1e-9).all(), "якорь Z03 сошёлся со строками KRUG_5.csv"
    nomer = kt8.luchshij(d)
    if nomer is None:
        return
    assert nomer != k8.KONTROL
    t = _gotov("KRUG_8_luchshij_tikery.csv")
    assert len(t) == 17 * 2 * 3 and set(t.variant) == {nomer}
    s = _gotov("KRUG_8_luchshij_dsr.csv")
    assert (s.N_popytok == 258).all() and nomer in set(s.variant) and "Z03" in set(s.variant) and (s.popytok_v_dispersii == 231).all() and set(s.strategiya) == {"S1", "S2"}
    assert len(_gotov("KRUG_8_parametry.csv")) > 0 and (DOCS / "KRUG_8_itog.md").exists()
