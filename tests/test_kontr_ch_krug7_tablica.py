"""K11: таблицы круга 7 — сборка строк (попытки 208–234, столбцы как в KRUG_3.csv), сводка, лучший, перцентили, DSR (N = 234, дисперсия по всем доступным кругам), текст итога; и, если счёт уже сделан,
проверка готовых KRUG_7*.csv (мера, планка, вырожденность пересчитаны из показателей; число строк; N = 234). Без сети и без куба."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import krug2_tablicy as kt, krug3_tablicy as kt3, krug5_tablicy as kt5, krug7_itog as itog, krug7_karta as k7, krug7_tablicy as kt7, krug_mera as km

DOCS = Path(__file__).resolve().parents[1] / "docs/plany/kontr/chestnyj"


def zn_ideal(ekspoziciya=None, sdvig=0.0):
    """Показатели «ровно по цели» (+ сдвиг доли отклонения Шарпа); экспозиции — заданные."""
    zn = {(s, k): c * (1 + sdvig if k == "sharpe_izbytochnyj" else 1) for s in ("S1", "S2") for k, c in zip(km.KL, km.CELI[s])}
    if ekspoziciya is not None:
        zn[("S1", "ekspoziciya_pct")], zn[("S2", "ekspoziciya_pct")] = ekspoziciya
    zn[("S1/S2", "korrelyaciya")] = 0.67
    return zn


def fake_res():
    """T01 — вырожденный (экспозиция 1 %), остальные: сдвиг Шарпа T02 = 4 %, T03 = 8 %, дальше растёт на 4 п. п.; при каждом следующем исполнении +1 п. п."""
    return {(v.nomer, e): {"zn": zn_ideal((1.0, 1.0) if i == 0 else None, 0.0 if i == 0 else 0.04 * i + 0.01 * e), "vybory": {}, "poz": None} for i, v in enumerate(k7.KARTA_7) for e in range(3)}


@pytest.fixture(scope="module")
def df():
    return kt7.tablica_kruga(k7.KARTA_7, fake_res(), {v.nomer: "да" for v in k7.KARTA_7}, k7.KARTA_7)


def test_tablica_27_strok_popytki_208_234_stolbcy_kak_v_KRUG_3(df):
    assert len(df) == 27 and list(df.popytka) == list(range(208, 235))
    assert list(df.columns) == list(pd.read_csv(DOCS / "KRUG_3.csv").columns)
    assert list(df.variant[::3]) == [f"T{i:02d}" for i in range(1, 10)] and list(df.ispolnenie[:3]) == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"]
    assert df.kletok_s_rezervom.isna().all()


def test_mera_planka_vyrozhdennost_pereschitany_iz_pokazatelej(df):
    assert (df[df.variant == "T01"].vyrozhdennyj == "да").all() and (df[df.variant != "T01"].vyrozhdennyj == "нет").all()
    z2 = df[(df.variant == "T02") & (df.ispolnenie == "zakrytie_d")].iloc[0]
    assert abs(z2.mera_pct - 4.0) < 1e-9 and z2.planka == "±5 %"
    z1 = df[(df.variant == "T01") & (df.ispolnenie == "zakrytie_d")].iloc[0]
    assert abs(z1.mera_pct - (4.1 - 1.0) / 4.1 * 100) < 1e-9 and z1.planka == "нет"


def test_luchshij_vyrozhdennyj_ne_beretsya_i_nichya_po_nomeru_popytki(df):
    assert kt3.luchshij(df) == "T02"
    d1 = df.copy()
    d1.loc[(d1.variant == "T01") & (d1.ispolnenie == "zakrytie_d"), "mera_pct"] = 0.0
    assert kt3.luchshij(d1) == "T02"
    d2 = df.copy()
    d2.loc[(d2.variant == "T04") & (d2.ispolnenie == "zakrytie_d"), "mera_pct"] = d2[(d2.variant == "T02") & (d2.ispolnenie == "zakrytie_d")].mera_pct.iloc[0]
    assert kt3.luchshij(d2) == "T02", "ничья по мере — меньший номер попытки"
    assert kt3.luchshij(df.assign(vyrozhdennyj="да")) is None


def test_svodka_mediany(df):
    sv = kt5.svodka(df)
    assert list(sv.luchshij_nevyrozhdennyj) == ["T02"] * 3 and list(sv.vyrozhdennyh) == [1, 1, 1]
    nev = df[(df.ispolnenie == "zakrytie_d") & (df.vyrozhdennyj == "нет")]
    assert abs(sv.mediana_mery_nevyrozhd_pct[0] - float(nev.mera_pct.median())) < 1e-12


def test_protiv_sluchajnogo_27_strok(df):
    p = kt3.protiv_sluchajnogo({7: df}, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv"))
    assert len(p) == 27 and set(p.krug) == {7} and (p.povtorov == 200).all() and p.perc_mera.between(0, 100).all()


def test_popytki_sharpe_dlya_DSR_vse_dostupnye_krugi_234_popytki(df):
    s = kt7.popytki_sharpe(DOCS, df)
    assert len(s["S1"]) == len(s["S2"]) == 234 == k7.N_POPYTOK
    assert np.isfinite(s["S1"]).all() and np.isfinite(s["S2"]).all()
    assert set(kt7.prezhnie_tablicy(DOCS)) == {1, 2, 3, 4, 5, 6}


def test_luchshaya_proshlyh_Z03_iz_failov():
    variant, krug, mera = kt7.luchshaya_proshlyh(DOCS)
    assert (variant, krug) == ("Z03", 5) and 85.9 < mera < 86.0 and abs(mera - 85.983745) < 1e-5


def test_itog_tekst_chitaemyj_i_ozhidanie(df):
    sv = kt5.svodka(df)
    protiv = kt3.protiv_sluchajnogo({7: df}, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv"))
    dsr = pd.DataFrame([{"variant": "T02", "strategiya": "S1", "ispolnenie": "zakrytie_d", "sharpe": 0.2, "ci95_nizh": -0.5, "ci95_verh": 0.9, "N_popytok": 234, "porog_SR0_god": 0.8, "DSR": 0.1, "T_dnej": 1062, "popytok_v_dispersii": 234}])
    nichi = pd.DataFrame([{"variant": v.nomer, "ispolnenie": "zakrytie_d", "razmer_nabora": v.n, "kletok": 136, "dolya_kletok_vse_ocenki_ravny": 0.3, "srednee_chislo_razlichnyh_ocenok": 6.5} for v in k7.KARTA_7])
    yakor = pd.DataFrame([{"ispolnenie": e, "mera_pct": 85.98, "maks_raznica_s_Z03": 1e-12, "dolya_nichej": 0.29, "dolya_nichej_krug5": 0.29, "nabory_ravny_keshu_Z03": 136, "nabory_sravneno_s_keshem_Z03": 136} for e in ("zakrytie_d", "otkrytie_d1", "zakrytie_d1")])
    t = itog.tekst(df, sv, protiv, dsr, "T02", ("Z03", 5, 85.983745), nichi, yakor)
    assert "234" in t and "T02" in t and "| T01 |" in t and "перцентил" in t and "Сбылось ли ожидание" in t and "1. Лучшая невырожденная мера" in t and "Якорь" in t
    t0 = itog.tekst(df.assign(vyrozhdennyj="да"), sv, protiv, None, None, ("Z03", 5, 85.983745), nichi, yakor)
    assert "Невырожденных вариантов при закрытии d нет" in t0


# ---- готовые таблицы (после счёта) ----------------------------------------------------------------------------------------------------------------------
def _gotov(imya):
    f = DOCS / imya
    if not f.exists():
        pytest.skip(f"{imya} ещё не посчитан")
    return pd.read_csv(f)


def test_KRUG_7_csv_posle_scheta_pereschityvaetsya_iz_pokazatelej():
    d = _gotov("KRUG_7.csv")
    assert len(d) == 27 and list(d.popytka) == list(range(208, 235)) and list(d.chestnost) == ["да"] * 27 and list(d.columns) == list(pd.read_csv(DOCS / "KRUG_3.csv").columns)
    for r in d.itertuples():
        zn = {(s, k): getattr(r, f"{s}_{k}") for s in ("S1", "S2") for k in km.KL}
        m = km.mera(km.otkloneniya(zn))
        assert abs(m - r.mera_pct) < 1e-6 and km.planka(m) == r.planka
        assert (r.vyrozhdennyj == "да") == km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct)


def test_KRUG_7_pomoshchnye_tablicy_posle_scheta():
    d = _gotov("KRUG_7.csv")
    p, ni = _gotov("KRUG_7_protiv_sluchajnogo.csv"), _gotov("KRUG_7_nichi.csv")
    assert len(p) == 27 and set(p.variant) == set(d.variant) and len(ni) == 27 and ni.dolya_kletok_vse_ocenki_ravny.between(0, 1).all() and (ni.kletok == 136).all()
    nomer = kt3.luchshij(d)
    if nomer is None:
        return
    t = _gotov("KRUG_7_luchshij_tikery.csv")
    assert len(t) == 17 * 2 * 3 and set(t.variant) == {nomer}
    s = _gotov("KRUG_7_luchshij_dsr.csv")
    assert (s.N_popytok == 234).all() and nomer in set(s.variant) and "Z03" in set(s.variant) and (s.popytok_v_dispersii == 234).all() and set(s.strategiya) == {"S1", "S2"}
    par = _gotov("KRUG_7_parametry.csv")
    assert set(par.variant) == {nomer} and len(par) > 0
