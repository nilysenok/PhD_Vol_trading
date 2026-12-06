"""Ц11т: стыки листов круга 10 и дефект ядра (C_KONTRAKT_DOP3.md; разделы 1–3, 9).

Настоящие модули Ц2; данные — синтетика с известным ответом (рынок строится руками), в сеть и к настоящим данным не ходим.
Каталог модулей подменяется переменной C_DIAP_SKRIPTY (прогон мутаций).
Мутации (подкладываются в копии каталога): `sila_po` не доходит до второго правила; R3 в лестнице стоит не в 6-м столбце;
отложенный вход без поздней проверки выхода по времени (дефект LSRG); запрет входа в день отсечки не действует;
`top_n` второго правила не действует (лист Ц11в, свой тест).
"""
import os
import sys
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as DA  # noqa: E402
import c_dvizhok as D  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_posle as P  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402  (кадры и рынок)

KOM = 0.0005
TS = pd.Timestamp


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P)):
        monkeypatch.setitem(sys.modules, imya, m)


def bary_dnya(den, a="10:00", b="18:50", shag="10min"):
    return list(pd.date_range(f"{den} {a}", f"{den} {b}", freq=shag))


def lenta(vr, c, **extra):
    c = np.asarray(c, float)
    return C4.kadry(vr, np.r_[c[0], c[:-1]], c, **extra)          # открытие бара = закрытие предыдущего (разрывов нет)


def rynok(dfs, tf="M10"):
    r = C4.rynok_iz(dfs)
    r["tf"] = tf
    return r


def net_ruchnoj(c, poz, kom=KOM):
    """Σ poz[t]·ln(c[t]/c[t−1]) − комиссия·Σ|Δpoz|, независимо от кода."""
    c, p = np.asarray(c, float), np.asarray(poz, float)
    return sum(p[t] * log(c[t] / c[t - 1]) for t in range(1, len(c))) - kom * np.abs(np.diff(np.r_[0.0, p])).sum()


# ---------- дефект ядра: отложенный вход на первом баре следующего дня, равном времени выхода ----------

OP_LSRG = {"strategiya": "S6", "tf": "M10", "rezhim": "otskok", "storony": "long", "otkl_atr": 0.5, "perenos": True, "derzhat_dnej": 1,
           "vremya_vyhoda": "10:00", "vhod_s": "18:00", "okno_vhoda": ["17:00", "17:10"], "vyhod_uroven": False}


def _lsrg():
    """D1 — короткий день (последний бар 17:20); событие на баре 17:00 (индекс 42), вход по `vhod_s` = 18:00 — баров с таким началом нет,
    значит, на первом баре D2 (10:00), равном `vremya_vyhoda`. D2 — 10:00…11:00, D3 — 10:00…11:00."""
    vr = bary_dnya("2021-03-01", b="17:20") + bary_dnya("2021-03-02", b="11:00") + bary_dnya("2021-03-03", b="11:00")
    n1 = len(bary_dnya("2021-03-01", b="17:20"))
    c = np.full(len(vr), 100.0)
    c[42:n1], c[n1:] = 98.0, 99.5        # 17:00 — вход в зону (VWAP 100 − 0,5 · ATR 2 = 99); цена не меняется до конца
    return vr, c


def test_otlozhennyj_vhod_na_bar_vyhoda_vyhodit_po_vremeni_ne_ranshe_bara_vhoda():
    """Вход D2 10:00 (= vremya_vyhoda): решение о выходе по времени — на закрытии бара входа, исполнение — по открытию 10:10; позиция
    не висит до конца ряда (дефект LSRG: 75 188 баров)."""
    vr, c = _lsrg()
    r = rynok({"A": lenta(vr, c, vwap_den=100.0)})
    rez = D.poschitat(r, OP_LSRG, s_poziciyami=True)
    poz = rez["pozicii"]["poz"].to_numpy()
    d2 = len(bary_dnya("2021-03-01", b="17:20"))
    ozhid = np.zeros(len(vr))
    ozhid[d2] = 1.0
    np.testing.assert_allclose(poz, ozhid, atol=1e-12)
    (s,) = [x for _, x in rez["sdelki"].iterrows()]
    assert s["vhod"] == TS("2021-03-02 10:00") and s["vyhod"] == TS("2021-03-02 10:10") and s["prichina"] == "vremya"
    assert s["rezultat"] == pytest.approx(net_ruchnoj(c, ozhid), abs=1e-12)
    assert rez["dni"]["vhody"].sum() == 1 and rez["dni"]["net"].sum() == pytest.approx(s["rezultat"], abs=1e-12)


def test_otlozhennyj_vhod_vyhod_10_10_prezhnee_povedenie_ne_menyaetsya():
    """Выход 10:10 при том же входе работал и раньше (решение — на закрытии бара 10:00 = бар входа): правка его не меняет."""
    vr, c = _lsrg()
    r = rynok({"A": lenta(vr, c, vwap_den=100.0)})
    rez = D.poschitat(r, dict(OP_LSRG, vremya_vyhoda="10:10"), s_poziciyami=True)
    poz = rez["pozicii"]["poz"].to_numpy()
    d2 = len(bary_dnya("2021-03-01", b="17:20"))
    assert poz[d2] == 1 and poz[d2 + 1] == 0 and poz.sum() == 1
    assert rez["sdelki"].iloc[0]["vyhod"] == TS("2021-03-02 10:10")


# ---------- стык (б): sila_po действует на второе правило ----------

def _dva_pravila(sila_po):
    """H1, девять баров 10…18. База — пробой с недостижимым порогом (не торгует). Второе правило — отскок 1,0 ATR, `top_n` = 1: на баре 12:00
    события у A (отклонение 2,0 ATR, объём 1000) и B (1,25 ATR, объём 3000). По отклонению сильнее A, по объёму — B."""
    vr = bary_dnya("2021-03-01", "10:00", "18:00", "1h")
    cA = [100, 100, 96, 96, 96, 100, 100, 100, 100]
    cB = [100, 100, 97.5, 97.5, 97.5, 100, 100, 100, 100]
    vol = np.full(9, 1000.0)
    vB = vol.copy()
    vB[2] = 3000.0
    r = rynok({"A": lenta(vr, cA, vwap_den=100.0), "B": lenta(vr, cB, vwap_den=100.0)}, tf="H1")
    r["bary"]["B"]["volume"] = vB
    op = {"strategiya": "S6", "tf": "H1", "rezhim": "proboj", "otkl_atr": 3.0, "storony": "long", "sila_po": sila_po,
          "vtoroe": {"opisanie": {"rezhim": "otskok", "otkl_atr": 1.0, "storony": "long", "top_n": 1}, "ves_pervogo": 1.0}}
    poz = D.poschitat(r, op, s_poziciyami=True)["pozicii"]
    return {tk: poz.loc[poz["ticker"] == tk, "poz"].to_numpy() for tk in "AB"}


def test_sila_po_dohodit_do_vtorogo_pravila():
    ot, ob = _dva_pravila("otkl"), _dva_pravila("obem")
    tri = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0.0])
    np.testing.assert_array_equal(ot["A"], tri)
    assert not ot["B"].any()
    np.testing.assert_array_equal(ob["B"], tri)
    assert not ob["A"].any()


def _tri_bumagi(vtoroe_dop):
    vr = bary_dnya("2021-03-01", "10:00", "18:00", "1h")
    zakr = {"A": 96, "B": 97, "C": 97.5}              # отклонения 2,0 / 1,5 / 1,25 ATR на баре 12:00
    r = rynok({tk: lenta(vr, [100, 100, z, z, z, 100, 100, 100, 100], vwap_den=100.0) for tk, z in zakr.items()}, tf="H1")
    op = {"strategiya": "S6", "tf": "H1", "rezhim": "proboj", "otkl_atr": 3.0, "storony": "long",
          "vtoroe": {"opisanie": {"rezhim": "otskok", "otkl_atr": 1.0, "storony": "long", **vtoroe_dop}, "ves_pervogo": 1.0}}
    poz = D.poschitat(r, op, s_poziciyami=True)["pozicii"]
    return [tk for tk in "ABC" if poz.loc[poz["ticker"] == tk, "poz"].any()]


def test_top_n_vtorogo_pravila_dejstvuet_a_ves_vtorogo_otkaz():
    assert _tri_bumagi({}) == ["A", "B", "C"]
    assert _tri_bumagi({"top_n": 2}) == ["A", "B"]            # две сильнейшие по отклонению; мутация «top_n не действует» даёт все три
    with pytest.raises(V.OtkazVarianta):
        _tri_bumagi({"ves": "1/17"})


# ---------- стык (в): лестница `_uroven`, столбцы 5 и 6 — S5 от описания до сделок ----------

def _nedelya(otkryvayushchie):
    """H1, Пн–Пт 01–05.03.2021 + Пн 08.03: неделя 1 даёт H = 110, L = 90, C = 100; закрытия понедельника 2 — `otkryvayushchie` (9 штук)."""
    dni = ["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04", "2021-03-05", "2021-03-08"]
    vr = [t for d in dni for t in bary_dnya(d, "10:00", "18:00", "1h")]
    c = np.full(len(vr), 100.0)
    c[9 + 1], c[18 + 1] = 109.5, 90.5     # вторник 11:00 — high 110; среда 11:00 — low 90
    c[45:] = np.asarray(otkryvayushchie, float)
    return vr, c


OP_S5 = {"strategiya": "S5", "tf": "H1", "rezhim": "proboj", "podtverzhdenie": False, "urovni_vid": "fibo", "urovni_period": "ned",
         "vyhod_uroven": True}


@pytest.mark.parametrize("uroven, storona, zakr, vyhod_c", [
    ("R3", "long", [100, 100, 100, 121, 121, 119, 119, 119, 119], 119.0),            # R3 = 100 + 1,0 · 20 = 120
    ("S3", "obe", [100, 100, 100, 79, 79, 81, 81, 81, 81], 81.0)])                   # S3 = 100 − 1,0 · 20 = 80; короткая сделка
def test_s5_fibo_nedelya_R3_S3_ot_opisaniya_do_sdelok(uroven, storona, zakr, vyhod_c):
    """Вход пробоем уровня недели (R3/S3 Фибоначчи), выход «возврат за пробитый уровень» по лестнице из 7 столбцов (R3 — 6-й, S3 — 0-й)."""
    vr, c = _nedelya(zakr)
    r = rynok({"A": lenta(vr, c, atr=2.0)}, tf="H1")
    rez = D.poschitat(r, dict(OP_S5, urovni=[uroven], storony=storona), s_poziciyami=True)
    z = 1.0 if storona == "long" else -1.0
    ozhid = np.zeros(len(vr))
    ozhid[45 + 4:45 + 6] = z                         # решение на 13:00 (индекс 3), вход по открытию 14:00, выход решён на закрытии 15:00
    np.testing.assert_allclose(rez["pozicii"]["poz"].to_numpy(), ozhid, atol=1e-12)
    (s,) = [x for _, x in rez["sdelki"].iterrows()]
    assert s["prichina"] == "uroven" and s["vhod"] == TS("2021-03-08 14:00") and s["vyhod"] == TS("2021-03-08 16:00")
    assert s["cena_vhoda"] == zakr[3] and s["cena_vyhoda"] == vyhod_c
    assert s["rezultat"] == pytest.approx(net_ruchnoj(c, ozhid), abs=1e-12)


def test_s5_period_den_daet_drugie_urovni():
    """Тот же ряд с `urovni_period = "den"`: уровни пятницы (H = L = C ≈ 100) — события другие; значит, период и вид читает именно движок."""
    vr, c = _nedelya([100, 100, 100, 121, 121, 119, 119, 119, 119])
    r = rynok({"A": lenta(vr, c, atr=2.0)}, tf="H1")
    nedelya = D.poschitat(r, dict(OP_S5, urovni=["R3"], storony="long"), s_poziciyami=True)["pozicii"]["poz"].to_numpy()
    den = D.poschitat(r, dict(OP_S5, urovni=["R3"], storony="long", urovni_period="den"), s_poziciyami=True)["pozicii"]["poz"].to_numpy()
    assert nedelya.any() and not np.array_equal(nedelya, den)


# ---------- стык (г): S6 — вход с `vhod_s`, предел ночных, сила по объёму, окно выхода, дивиденд, запрет входа ----------

OP_S6 = {"strategiya": "S6", "tf": "M10", "rezhim": "otskok", "storony": "long", "otkl_atr": 0.5, "perenos": True, "derzhat_dnej": 2,
         "vremya_vyhoda": "10:00", "vyhod_okno": ["10:00", "10:30"], "okno_vhoda": ["17:00", "17:50"], "vhod_s": "18:00",
         "vyhod_uroven": False, "predel_nochi": 2, "sila_po": "obem"}


def _lenty_s6():
    """Три полных дня M10 (по 54 бара; 17:10 — индекс 43, 18:00 — 48; D3 начинается с 108). Цена 100, утро D3 — 101, 102, 103 (окно выхода).
    Событие «вход в зону» (закрытие 98) — на D1 17:10 у A, B, C (объёмы бара 1500/4000/3000) и на D3 17:10 у D и E (объёмы равны)."""
    vr = [t for d in ("2021-03-01", "2021-03-02", "2021-03-03") for t in bary_dnya(d)]
    n = len(vr)

    def tk(sobytie_d1, sobytie_d3, obem=1000.0, zapret_den=None, div_g=None):
        c = np.full(n, 100.0)
        c[108:111], c[111:] = (101.0, 102.0, 103.0), 103.0
        if sobytie_d1:
            c[43] = 98.0
        if sobytie_d3:
            c[108 + 43], c[108 + 44:] = 98.0, 100.0
        vol = np.full(n, 1000.0)
        vol[43] = obem
        zap, dv = np.zeros(n, bool), np.zeros(n)
        if zapret_den is not None:
            zap[zapret_den * 54:(zapret_den + 1) * 54] = True
        if div_g is not None:
            dv[div_g] = 0.02
        return lenta(vr, c, vwap_den=100.0, volume=vol, div=dv, zapret_div=zap)

    dfs = {"A": tk(True, False, 1500.0), "B": tk(True, False, 4000.0, zapret_den=1, div_g=108), "C": tk(True, False, 3000.0),
           "D": tk(False, True, zapret_den=2), "E": tk(False, True)}
    return vr, dfs


def test_s6_sostav_polej_krug10_izvestnyj_otvet():
    """События D1 17:10 у A, B, C (объёмы 1500/4000/3000) → отложены на 18:00 → предел 2 по объёму: B и C (по алфавиту были бы A и B).
    Держат два дня; выход D3 10:00 окном: 2/3, 1/3, 0. B: дивиденд 0,02 цены (последний день D2 — запретный) зачтён 0,87·0,02 на баре отсечки.
    D3 17:10: событие у D (D3 — запретный день, вход 18:00 в нём снят) и у E (входит): запрет работает по бару исполнения."""
    vr, dfs = _lenty_s6()
    r = rynok(dfs)
    rez = D.poschitat(r, OP_S6, s_poziciyami=True)
    poz = {tk: g["poz"].to_numpy() for tk, g in rez["pozicii"].groupby("ticker")}
    n = len(vr)
    noch = np.zeros(n)
    noch[48:108], noch[108], noch[109] = 1.0, 2 / 3, 1 / 3
    for tk in "BC":
        np.testing.assert_allclose(poz[tk], noch, atol=1e-12)
    e = np.zeros(n)
    e[108 + 48:] = 1.0
    np.testing.assert_allclose(poz["E"], e, atol=1e-12)
    assert not poz["A"].any() and not poz["D"].any()
    c = dfs["A"]["close"].to_numpy()
    dni = rez["dni"]
    chist = lambda tk: float(dni.loc[dni["ticker"] == tk, "net"].sum())  # noqa: E731
    assert chist("C") == pytest.approx(net_ruchnoj(c, noch), abs=1e-12)
    assert chist("B") == pytest.approx(net_ruchnoj(c, noch) + 0.87 * 0.02 * noch[107], abs=1e-12)
    assert chist("E") == pytest.approx(net_ruchnoj(c, e), abs=1e-12)
    sd = rez["sdelki"]
    assert sd.loc[sd["ticker"] == "B", "rezultat"].sum() == pytest.approx(chist("B"), abs=1e-12)
    for tk in "ABCDE":                             # инвариант запрета: на барах запретного дня позиция не растёт
        z = dfs[tk]["zapret_div"].to_numpy()
        p = poz[tk]
        assert (np.abs(p[1:][z[1:]]) <= np.abs(p[:-1][z[1:]]) + 1e-12).all()


# ---------- окно V26 новой строки vorota.csv — срез ряда окна V (один способ с пакетом лучшего) ----------

def test_v26_novoj_stroki_ravno_srezu_ryada_okna_V_kak_v_pakete_luchshego(tmp_path):
    import c_vorota as VO
    import c_pokazateli as PK
    import luchshij_c_tablicy as LT
    import test_c_progon as P
    import test_c_vorota as TV
    m = TV.gotov(tmp_path)
    z = VO.otkryt(1, papka=tmp_path, **m)
    dni = pd.read_parquet(tmp_path / "vorota/1/dni.parquet")
    stavka = P.Dannye().stavka("proverka", "osnovnoj")
    (g,) = LT.sharpe_po_godam(dni, stavka, P.OKNA["V"], ["A", "B"], [2026])
    assert int(z["V26_n_dnej"]) == g["n_dnej"] > 0
    assert float(z["V26_sharpe_ew"]) == pytest.approx(g["sharpe_ew"], abs=1e-6)
    assert float(z["V26_dohodnost_pct"]) == pytest.approx(g["dohodnost_pct"], abs=1e-6)
    srez = PK.srez_goda(PK.ryad_portfelya(dni, stavka, P.OKNA["V"], ["A", "B"]), *P.OKNA["V26"])
    assert srez["sharpe_ew"] == pytest.approx(g["sharpe_ew"], abs=1e-12)
    assert all(z[f"V26_{k}"] != "" for k in ("prosadka_pct", "dolya_pribylnyh_dnej_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "vhodov"))


# ---------- стык (а): таблица дивидендов и синтетика ----------

def test_dividendy_pusty_tolko_u_sinteticheskih_putej():
    puti = dict(DA.PUTI)
    assert DA._dividendy_pusty(puti, "H1", None) is False                                    # настоящие данные — таблица читается
    assert DA._dividendy_pusty(puti, "H1", {"kesh": "x"}) is False                           # подменён только кэш
    assert DA._dividendy_pusty(dict(puti, H1="s.parquet"), "H1", {"H1": "s.parquet"}) is False   # подменены бары, но IMOEX настоящий
    sint = dict(puti, H1="s.parquet", imoex="i.parquet")
    assert DA._dividendy_pusty(sint, "H1", {"H1": "s.parquet", "imoex": "i.parquet"}) is True
    assert DA._dividendy_pusty(dict(sint, dividendy="d.csv"), "H1", {"H1": "s", "imoex": "i", "dividendy": "d.csv"}) is False
