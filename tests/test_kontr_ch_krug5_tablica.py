"""K10: таблицы круга 5 — сборка строк (попытки 160–186, столбцы как в KRUG_3.csv), сводка, лучший, перцентили, DSR, текст итога; и, если счёт уже сделан, проверка готовых KRUG_5*.csv
(мера, планка, вырожденность пересчитаны из показателей; число строк; N = 186). Без сети и без куба."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import krug2_tablicy as kt, krug3_tablicy as kt3, krug5_itog as itog, krug5_karta as k5, krug5_tablicy as kt5, krug_mera as km

DOCS = Path(__file__).resolve().parents[1] / "docs/plany/kontr/chestnyj"


def zn_ideal(ekspoziciya=None, sdvig=0.0):
    """Показатели «ровно по цели» (+ сдвиг доли отклонения Шарпа); экспозиции — заданные."""
    zn = {(s, k): c * (1 + sdvig if k == "sharpe_izbytochnyj" else 1) for s in ("S1", "S2") for k, c in zip(km.KL, km.CELI[s])}
    if ekspoziciya is not None:
        zn[("S1", "ekspoziciya_pct")], zn[("S2", "ekspoziciya_pct")] = ekspoziciya
    zn[("S1/S2", "korrelyaciya")] = 0.67
    return zn


def fake_res():
    """Z01 — вырожденный (экспозиция 1 %), остальные: сдвиг Шарпа Z02 = 4 %, Z03 = 8 %, дальше растёт на 4 п. п.; при каждом следующем исполнении +1 п. п."""
    res = {}
    for i, v in enumerate(k5.KARTA_5):
        for e in range(3):
            res[(v.nomer, e)] = {"zn": zn_ideal((1.0, 1.0) if i == 0 else None, 0.0 if i == 0 else 0.04 * i + 0.01 * e), "vybory": {}, "poz": None}
    return res


@pytest.fixture(scope="module")
def df():
    return kt5.tablica_kruga(k5.KARTA_5, fake_res(), {v.nomer: "да" for v in k5.KARTA_5}, k5.KARTA_5)


def test_tablica_27_strok_popytki_160_186_stolbcy_kak_v_KRUG_3(df):
    assert len(df) == 27 and list(df.popytka) == list(range(160, 187))
    assert list(df.columns) == list(pd.read_csv(DOCS / "KRUG_3.csv").columns)
    assert list(df.variant[::3]) == [f"Z{i:02d}" for i in range(1, 10)] and list(df.ispolnenie[:3]) == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"]
    assert df.kletok_s_rezervom.isna().all()


def test_mera_planka_vyrozhdennost_pereschitany_iz_pokazatelej(df):
    z1 = df[df.variant == "Z01"]
    assert (z1.vyrozhdennyj == "да").all() and (df[df.variant != "Z01"].vyrozhdennyj == "нет").all()
    z2 = df[(df.variant == "Z02") & (df.ispolnenie == "zakrytie_d")].iloc[0]
    assert abs(z2.mera_pct - 4.0) < 1e-9 and z2.planka == "±5 %"                        # сдвиг Шарпа 0,04 → отклонение 4 %
    z1 = df[(df.variant == "Z01") & (df.ispolnenie == "zakrytie_d")].iloc[0]
    assert abs(z1.mera_pct - (4.1 - 1.0) / 4.1 * 100) < 1e-9 and z1.planka == "нет"     # экспозиция 1 % против цели 4,1 %: −75,6 %


def test_luchshij_vyrozhdennyj_ne_beretsya_i_nichya_po_nomeru_popytki(df):
    assert kt3.luchshij(df) == "Z02"
    d1 = df.copy()
    d1.loc[(d1.variant == "Z01") & (d1.ispolnenie == "zakrytie_d"), "mera_pct"] = 0.0   # вырожденный с мерой 0 «лучшим» не считается
    assert kt3.luchshij(d1) == "Z02"
    d2 = df.copy()
    d2.loc[(d2.variant == "Z04") & (d2.ispolnenie == "zakrytie_d"), "mera_pct"] = d2[(d2.variant == "Z02") & (d2.ispolnenie == "zakrytie_d")].mera_pct.iloc[0]
    assert kt3.luchshij(d2) == "Z02", "ничья по мере — меньший номер попытки"
    assert kt3.luchshij(df.assign(vyrozhdennyj="да")) is None


def test_svodka_mediany_i_lishnie_stroki(df):
    sv = kt5.svodka(df)
    assert list(sv.ispolnenie) == ["zakrytie_d", "otkrytie_d1", "zakrytie_d1"] and list(sv.luchshij_nevyrozhdennyj) == ["Z02"] * 3
    assert list(sv.vyrozhdennyh) == [1, 1, 1] and abs(sv.mediana_mery_9_pct[0] - float(df[df.ispolnenie == "zakrytie_d"].mera_pct.median())) < 1e-12
    nev = df[(df.ispolnenie == "zakrytie_d") & (df.vyrozhdennyj == "нет")]
    assert abs(sv.mediana_mery_nevyrozhd_pct[0] - float(nev.mera_pct.median())) < 1e-12 and set(sv.columns) >= {"mediana_sharpe_S1_9", "mediana_sharpe_S2_9"}


def test_protiv_sluchajnogo_27_strok_perc_ot_W13(df):
    p = kt3.protiv_sluchajnogo({5: df}, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv"))
    assert len(p) == 27 and set(p.krug) == {5} and (p.povtorov == 200).all()
    assert p.perc_S1_sharpe.between(0, 100).all() and p.perc_mera.between(0, 100).all()


def test_tablica_nichej_izvestnyj_otvet():
    vyb = {("S1", "A", 2022): {"ocenki": np.array([1.0, 1.0, 1.0])}, ("S1", "B", 2022): {"ocenki": np.array([2.0, 1.0, 1.0])}, ("S2", "A", 2022): {"ocenki": np.array([-np.inf] * 4)}}
    res = {(v.nomer, e): {"vybory": vyb} for v in k5.KARTA_5[:1] for e in range(3)}
    n = kt5.tablica_nichej(k5.KARTA_5[:1], res)
    assert list(n.kletok) == [3] * 3 and np.allclose(n.dolya_kletok_vse_50_ocenok_ravny, 2 / 3) and np.allclose(n.srednee_chislo_razlichnyh_ocenok, (1 + 2 + 1) / 3)


def test_popytki_sharpe_dlya_DSR_156_izvestnyh_popytok(df):
    s = kt5.popytki_sharpe(DOCS, df)
    assert len(s["S1"]) == len(s["S2"]) == 156 == k5.POPYTOK_IZVESTNYH + 27 and k5.N_POPYTOK == 186
    assert np.isfinite(s["S1"]).all() and np.isfinite(s["S2"]).all()


def test_itog_tekst_chitaemyj_i_ozhidanie(df):
    sv = kt5.svodka(df)
    protiv = kt3.protiv_sluchajnogo({5: df}, pd.read_csv(DOCS / "KRUG_2_w13_povtory.csv"))
    dsr = pd.DataFrame([{"variant": "Z02", "strategiya": "S1", "ispolnenie": "zakrytie_d", "sharpe": 0.2, "ci95_nizh": -0.5, "ci95_verh": 0.9, "N_popytok": 186, "porog_SR0_god": 0.8, "DSR": 0.1, "T_dnej": 1062, "popytok_v_dispersii": 156}])
    m_x07 = itog.mera_x07(pd.read_csv(DOCS / "KRUG_3.csv"))
    t = itog.tekst(df, sv, protiv, dsr, "Z02", m_x07)
    assert "186" in t and "Z02" in t and "| Z01 |" in t and "перцентил" in t and "Сбылось ли ожидание" in t and "1. Лучшая невырожденная мера" in t
    t0 = itog.tekst(df.assign(vyrozhdennyj="да"), sv, protiv, None, None, m_x07)
    assert "Невырожденных вариантов при закрытии d нет" in t0
    assert 93.0 < m_x07 < 93.3, m_x07


# ---- готовые таблицы (после счёта) ----------------------------------------------------------------------------------------------------------------------
def _gotov(imya):
    f = DOCS / imya
    if not f.exists():
        pytest.skip(f"{imya} ещё не посчитан")
    return pd.read_csv(f)


def test_KRUG_5_csv_posle_scheta_pereschityvaetsya_iz_pokazatelej():
    d = _gotov("KRUG_5.csv")
    assert len(d) == 27 and list(d.popytka) == list(range(160, 187)) and list(d.chestnost) == ["да"] * 27
    for r in d.itertuples():
        zn = {(s, k): getattr(r, f"{s}_{k}") for s in ("S1", "S2") for k in km.KL}
        m = km.mera(km.otkloneniya(zn))
        assert abs(m - r.mera_pct) < 1e-6 and km.planka(m) == r.planka
        assert (r.vyrozhdennyj == "да") == km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct)


def test_KRUG_5_pomoshchnye_tablicy_posle_scheta():
    d = _gotov("KRUG_5.csv")
    p = _gotov("KRUG_5_protiv_sluchajnogo.csv")
    assert len(p) == 27 and set(p.variant) == set(d.variant)
    nomer = kt3.luchshij(d)
    if nomer is None:
        return
    t = _gotov("KRUG_5_luchshij_tikery.csv")
    assert len(t) == 17 * 2 * 3 and set(t.variant) == {nomer}
    s = _gotov("KRUG_5_luchshij_dsr.csv")
    assert (s.N_popytok == 186).all() and nomer in set(s.variant) and (s.popytok_v_dispersii == 156).all() and set(s.strategiya) == {"S1", "S2"}
    par = _gotov("KRUG_5_parametry.csv")
    assert set(par.variant) == {nomer} and par.groupby(["ispolnenie", "strategiya", "bumaga", "god"]).size().eq(50).all()
