"""Ц4, Т4.1–Т4.5: три новых поля варианта `derzhat_dnej`, `filtr_shirina`, `razmer` (контракт C_KONTRAKT.md, раздел 8).

Настоящие модули Ц2 (`c_variant`, `c_signaly`, `c_ispolnenie`, `c_dvizhok`); `rynok` строится руками (формат раздела 2.1), данные — только синтетика.
Каталог модулей можно подменить переменной окружения C_DIAP_SKRIPTY (прогон подложенных ошибок).
Мутации (таблица — C4_OTCHET.md): выход в день D+k−1; выход по закрытию вместо открытия; счёт `filtr_shirina` по всему дню;
комиссия без множителя; проверка `perenos` убрана; Т2.5-порча после T ловит заглядывание вперёд.
"""
import os
import sys
import types
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvizhok as D  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402

KOM = 0.0005
D1, D2, D3 = "2021-03-01", "2021-03-02", "2021-03-03"


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    """`c_dvizhok` берёт соседей по имени из sys.modules, numba ищет там модуль ядра: чужой тест мог оставить подмену."""
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O)):
        monkeypatch.setitem(sys.modules, imya, m)


def chasy(den, c0, c1):
    return [f"{den} {h:02d}:00" for h in range(c0, c1 + 1)]


def kadry(vr, o, c, atr=2.0, **extra):
    vr = pd.DatetimeIndex(pd.to_datetime(vr))
    o, c = np.asarray(o, float), np.asarray(c, float)
    d = pd.DataFrame({"vremya": vr, "den": vr.normalize(), "open": o, "close": c})
    d["high"], d["low"] = np.maximum(o, c) + 0.5, np.minimum(o, c) - 0.5
    d["volume"], d["atr"], d["obem_sr"] = 1000.0, atr, 1000.0
    for imya in ("S2", "S1", "P", "R1", "R2", "vwap_den", "vwap_ned", "vwap_mes"):
        d[imya] = np.nan
    for imya in ("tr_bum_50", "tr_bum_100", "tr_bum_200", "tr_rynok_50", "tr_rynok_100", "tr_rynok_200"):
        d[imya] = np.int8(1)
    for k, v in extra.items():
        d[k] = v
    return d


def rynok_iz(dfs):
    setka = pd.DatetimeIndex(sorted(set().union(*[set(d["vremya"]) for d in dfs.values()])))
    dni = pd.DatetimeIndex(sorted(set().union(*[set(d["den"]) for d in dfs.values()])))
    bary = {}
    for tk, d in dfs.items():
        d = d.copy()
        d["i_setki"], d["i_dnya"] = setka.get_indexer(d["vremya"]), dni.get_indexer(d["den"])
        bary[tk] = d
    return {"v": 1, "tf": "H1", "bumagi": sorted(dfs), "bary": bary, "setka": setka, "dni": dni, "klyuch": "c4"}


def ev(n, spec=None):
    napr, sila = np.zeros(n, np.int8), np.zeros(n)
    for i, (s, v) in (spec or {}).items():
        napr[i], sila[i] = s, v
    return {"napr": napr, "sila": sila, "i_urovnya": np.full(n, -1, np.int8), "napr_syroj": napr.copy()}


def op6(**kw):
    return {"strategiya": "S6", "perenos": True, "vyhod_uroven": False, **kw}


def schet(dfs, op, spec):
    r = rynok_iz(dfs)
    poz, sd = E.pozicii(r, op, {tk: ev(len(d), spec.get(tk)) for tk, d in dfs.items()})
    return r, poz, sd


def ploskaya(vr, o_posle=None, c_posle=None, ot=None):
    """Цена 100 везде; с индекса `ot` открытие/закрытие — `o_posle`/`c_posle` (разрыв и тело бара)."""
    o, c = np.full(len(vr), 100.0), np.full(len(vr), 100.0)
    if ot is not None:
        o[ot:], c[ot:] = o_posle, c_posle
    return kadry(vr, o, c)


# ---------- Т4.1 derzhat_dnej ----------

def test_t41_vyhod_v_18_00_dnya_D_plyus_1_komissiya_v_den_vyhoda():
    vr = chasy(D1, 10, 18) + chasy(D2, 10, 18)
    o, c = np.full(18, 100.0), np.full(18, 100.0)
    o[17], c[17] = 110.0, 120.0                      # открытие бара 18:00 дня D+1 — разрыв +10 % (достаётся позиции), тело бара — нет
    r, poz, sd = schet({"A": kadry(vr, o, c)}, op6(derzhat_dnej=1), {"A": {2: (1, 1.0)}})
    assert list(poz["A"]) == [0] * 3 + [1] * 14 + [0]    # вход по открытию 13:00, держится ночь, 0 с открытия 18:00 дня D+1
    d = E.v_dni(r["bary"]["A"], poz["A"])
    assert list(d["komissiya"]) == [pytest.approx(KOM)] * 2 and list(d["vhody"]) == [1, 0]
    assert d["net"].iloc[0] == pytest.approx(-KOM, abs=1e-12)
    assert d["net"].iloc[1] == pytest.approx(log(110 / 100) - KOM, abs=1e-12)    # выход по открытию, не по закрытию
    assert d["eksp"].iloc[1] == pytest.approx(1.0)                              # ночной перенос занимает день D+1
    s = sd.iloc[0]
    assert len(sd) == 1 and s["prichina"] == "vremya" and s["vyhod"] == pd.Timestamp(f"{D2} 18:00") and s["cena_vyhoda"] == 110
    assert s["rezultat"] == pytest.approx(d["net"].sum(), abs=1e-12)
    assert E.chislo_vynuzhdennyh(sd, "18:00") == 0


def test_t41_vremya_vyhoda_10_00_vyhod_po_otkrytiyu_pervogo_bara_D_plyus_1():
    vr = chasy(D1, 10, 18) + chasy(D2, 10, 18)
    r, poz, sd = schet({"A": ploskaya(vr, 105.0, 105.0, 9)}, op6(derzhat_dnej=1, vremya_vyhoda="10:00"), {"A": {2: (1, 1.0)}})
    assert list(poz["A"]) == [0] * 3 + [1] * 6 + [0] * 9    # решение на последнем баре дня D, 0 с 10:00 дня D+1
    d = E.v_dni(r["bary"]["A"], poz["A"])
    assert d["net"].iloc[1] == pytest.approx(log(105 / 100) - KOM, abs=1e-12) and d["komissiya"].iloc[1] == pytest.approx(KOM)
    assert d["net"].iloc[0] == pytest.approx(-KOM, abs=1e-12)
    assert sd.iloc[0]["vyhod"] == pd.Timestamp(f"{D2} 10:00") and E.chislo_vynuzhdennyh(sd, "10:00") == 0


def test_t41_propusk_dnya_u_bumagi_schet_po_ee_dnyam():
    vr_a = chasy(D1, 10, 18) + chasy(D3, 10, 18)            # у A нет 02.03
    vr_b = chasy(D1, 10, 18) + chasy(D2, 10, 18) + chasy(D3, 10, 18)
    _, poz, sd = schet({"A": ploskaya(vr_a), "B": ploskaya(vr_b)}, op6(derzhat_dnej=1), {"A": {2: (1, 1.0)}, "B": {2: (1, 1.0)}})
    assert list(poz["A"]) == [0] * 3 + [1] * 14 + [0]
    assert list(poz["B"]) == [0] * 3 + [1] * 14 + [0] * 10
    vyhod = dict(zip(sd["ticker"], sd["vyhod"]))
    assert vyhod == {"A": pd.Timestamp(f"{D3} 18:00"), "B": pd.Timestamp(f"{D2} 18:00")}
    _, poz2, _ = schet({"B": ploskaya(vr_b)}, op6(derzhat_dnej=2), {"B": {2: (1, 1.0)}})
    assert list(poz2["B"]) == [0] * 3 + [1] * 23 + [0]      # k = 2: выход 18:00 дня D+2


def test_t41_net_bara_posle_vremeni_vyhoda_v_dne_D_plyus_k_vynuzhdennyj_perenos():
    vr = chasy(D1, 10, 18) + chasy(D2, 10, 16) + chasy(D3, 10, 12)    # 02.03 — до 16:00: бара с началом ≥ 18:00 нет
    r, poz, sd = schet({"A": ploskaya(vr, 90.0, 90.0, 16)}, op6(derzhat_dnej=1), {"A": {2: (1, 1.0)}})
    assert list(poz["A"]) == [0] * 3 + [1] * 13 + [0] * 3     # выход по открытию следующего бара бумаги (10:00 дня D+2)
    assert sd.iloc[0]["prichina"] == "vremya" and sd.iloc[0]["vyhod"] == pd.Timestamp(f"{D3} 10:00")
    assert E.chislo_vynuzhdennyh(sd, "18:00") == 1


def test_t41_ostalnye_vyhody_ranshe_derzhat():
    vr = chasy(D1, 10, 18) + chasy(D2, 10, 18)
    _, poz, sd = schet({"A": ploskaya(vr)}, op6(derzhat_dnej=1, maks_barov=3), {"A": {2: (1, 1.0)}})
    assert list(poz["A"][:7]) == [0, 0, 0, 1, 1, 1, 0] and sd.iloc[0]["prichina"] == "maks_barov"


def _lenta(vr, dips=None):
    """Цена 100, VWAP 100, ATR 2: провал до 97 на баре i даёт событие S6 (отскок, длинное) на этом баре."""
    c = np.full(len(vr), 100.0)
    for i, v in (dips or {}).items():
        c[i] = v
    return kadry(vr, np.r_[c[0], c[:-1]], c, vwap_den=100.0)


def test_t41_schetchik_vynuzhdennyh_v_poschitat():
    for chasti, ozhid in (((9, 9), 0), ((9, 7, 3), 1)):
        vr = sum([chasy(f"2021-03-0{i + 1}", 10, 9 + n) for i, n in enumerate(chasti)], [])
        res = D.poschitat(rynok_iz({"A": _lenta(vr, {1: 97.0})}), {"strategiya": "S6", "perenos": True, "derzhat_dnej": 1,
                                                                    "vyhod_uroven": False})
        assert len(res["sdelki"]) == 1 and res["sdelki"].iloc[0]["prichina"] == "vremya"
        assert res["sluzhebnoe"]["vynuzhdennyh_perenosov"] == ozhid


# ---------- Т4.2 derzhat_dnej только при perenos=true; прочие проверки полей ----------

@pytest.mark.parametrize("pole", [{"derzhat_dnej": 1}, {"derzhat_dnej": 5, "perenos": False}])
def test_t42_derzhat_bez_perenosa_otkaz(pole):
    for s in ("S5", "S6"):
        with pytest.raises(V.OtkazVarianta):
            V.normalizovat({"strategiya": s, **pole})
    with pytest.raises(V.OtkazVarianta):
        D.poschitat(rynok_iz({"A": ploskaya(chasy(D1, 10, 18))}), {"strategiya": "S6", **pole})


NEPRAVILNYE = [{"derzhat_dnej": 0}, {"derzhat_dnej": 21}, {"derzhat_dnej": 1.5}, {"derzhat_dnej": "1"}, {"derzhat_dnej": True},
               {"filtr_shirina": 1}, {"filtr_shirina": 18}, {"filtr_shirina": 2.5}, {"filtr_shirina": True},
               {"razmer": 0}, {"razmer": -0.1}, {"razmer": 1.1}, {"razmer": float("nan")}, {"razmer": "0.5"}, {"razmer": True}]


@pytest.mark.parametrize("pole", NEPRAVILNYE, ids=range(len(NEPRAVILNYE)))
def test_novye_polya_otkaz(pole):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat({"strategiya": "S6", "perenos": True, **pole})


def test_novye_polya_umolchaniya_hash_i_kandidaty():
    k = V.normalizovat({"strategiya": "S5"})
    assert (k["derzhat_dnej"], k["filtr_shirina"], k["razmer"]) == (None, None, 1.0)
    polnoe = {"strategiya": "S5", "perenos": True, "derzhat_dnej": 20, "filtr_shirina": 17, "razmer": 0.25}
    assert V.normalizovat(polnoe)["razmer"] == 0.25 and V.normalizovat(polnoe)["derzhat_dnej"] == 20
    assert V.hash_opisaniya({"strategiya": "S5", "razmer": 1}) == V.hash_opisaniya({"strategiya": "S5", "razmer": 1.0}) == V.hash_opisaniya({"strategiya": "S5"})
    assert isinstance(V.normalizovat({"strategiya": "S5", "razmer": 1})["razmer"], float)
    h = {V.hash_opisaniya({"strategiya": "S6", "perenos": True, **x}) for x in ({}, {"razmer": 0.5}, {"filtr_shirina": 2}, {"derzhat_dnej": 1})}
    assert len(h) == 4
    assert V.hash_opisaniya({"strategiya": "S6", "perenos": True, "derzhat_dnej": 2}) == V.hash_opisaniya(
        {"strategiya": "S6", "perenos": True, "derzhat_dnej": 2.0})
    vyb = dict(po="vse", okno_dnej=60, shag="god", kriterij="summa")
    baza = {"strategiya": "S6", "perenos": True}
    ok = V.normalizovat(dict(baza, vybor=dict(vyb, kandidaty=[{"filtr_shirina": 3}, {"derzhat_dnej": 2}])))
    assert ok["vybor"]["kandidaty"] == [{"filtr_shirina": 3}, {"derzhat_dnej": 2}]
    for plohaya in ([{"razmer": 0.5}, {}], [{"perenos": False}, {}]):
        with pytest.raises(V.OtkazVarianta):
            V.normalizovat(dict(baza, derzhat_dnej=1, vybor=dict(vyb, kandidaty=plohaya)))
    with pytest.raises(V.OtkazVarianta):   # база без переноса: замена с derzhat_dnej, но без perenos
        V.normalizovat({"strategiya": "S6", "vybor": dict(vyb, kandidaty=[{"derzhat_dnej": 2}, {}])})
    assert V.normalizovat({"strategiya": "S6", "vybor": dict(vyb, kandidaty=[{"derzhat_dnej": 2, "perenos": True}, {}])})


# ---------- Т4.3 filtr_shirina ----------

VR = chasy(D1, 10, 18)


def _tri(dips, op=None):
    dfs = {tk: _lenta(VR, d) for tk, d in dips.items()}
    res = D.poschitat(rynok_iz(dfs), {"strategiya": "S6", "vyhod_uroven": False, "filtr_shirina": 2, **(op or {})}, s_poziciyami=True)
    return res["pozicii"].pivot(index="vremya", columns="ticker", values="poz").to_numpy().T.tolist(), res


def test_t43_tri_bumagi_sobytiya_11_12_14_porog_2():
    p, res = _tri({"A": {1: 97.0}, "B": {2: 97.0}, "C": {4: 97.0}})
    assert p[0] == [0.0] * 9                                    # A: на 11:00 событие одно — не входит
    assert p[1] == [0, 0, 0, 1, 1, 1, 1, 1, 0]                  # B: на 12:00 у A и B — входит (исполнение 13:00)
    assert p[2] == [0, 0, 0, 0, 0, 1, 1, 1, 0]                  # C: на 14:00 уже три — входит
    assert sorted(res["sdelki"]["ticker"]) == ["B", "C"]
    p0, _ = _tri({"A": {1: 97.0}, "B": {2: 97.0}, "C": {4: 97.0}}, {"filtr_shirina": None})
    assert p0[0] == [0, 0, 1, 1, 1, 1, 1, 1, 0]                 # без фильтра A входит


def test_t43_odin_bar_porog_vklyuchaet_eto_i_storony_ne_smeshivayutsya():
    p, _ = _tri({"A": {2: 97.0}, "B": {2: 97.0}, "C": {}})
    assert p[0][3] == 1 and p[1][3] == 1 and not any(p[2])      # два события на одном баре: «включая эту» — оба входят
    p3, _ = _tri({"A": {2: 97.0}, "B": {2: 97.0}, "C": {}}, {"filtr_shirina": 3})
    assert not any(any(x) for x in p3)
    ps, _ = _tri({"A": {1: 97.0}, "B": {2: 103.0}, "C": {4: 97.0}})   # B — короткое событие, чужая сторона
    assert not any(ps[0]) and not any(ps[1]) and ps[2][5] == 1


def test_t43_dni_ne_summiruyutsya():
    vr = chasy(D1, 10, 18) + chasy(D2, 10, 18)
    dfs = {"A": _lenta(vr, {1: 97.0}), "B": _lenta(vr, {10: 97.0})}
    res = D.poschitat(rynok_iz(dfs), {"strategiya": "S6", "vyhod_uroven": False, "filtr_shirina": 2})
    assert len(res["sdelki"]) == 0


def test_t43_porcha_pozdnih_barov_ne_menyaet_resheniya():
    baza = {"A": {1: 97.0}, "B": {2: 97.0}, "C": {4: 97.0}}
    isporchen = {"A": {1: 97.0}, "B": {2: 97.0}, "C": {}}      # C в 14:00 события нет — позже T=13:00
    pa, _ = _tri(baza)
    pb, _ = _tri(isporchen)
    assert [r[:4] for r in pa] == [r[:4] for r in pb] and pa[1][3] == 1 and not any(pa[0])


# ---------- Т4.4 razmer ----------

BUM8 = "ABCDEFGH"


def _dlinnaya(seed, ndnej=140, bumagi=BUM8):
    rng = np.random.default_rng(seed)
    vr = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in pd.bdate_range("2021-01-04", periods=ndnej) for h in range(10, 19)])
    chasti = []
    for tk in bumagi:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(vr))))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.001, len(vr)))
        chasti.append(pd.DataFrame({"ticker": tk, "vremya": vr, "open": o, "close": c,
                                    "volume": rng.integers(100, 1000, len(vr)).astype(float)}))
    return pd.concat(chasti, ignore_index=True)


def _rynok_sluchajnyj(dlinnaya):
    """VWAP дня — накопленное среднее закрытий дня (причинное), ATR — 1 % цены первого бара: события часты и не смотрят вперёд."""
    dfs = {}
    for tk, x in dlinnaya.groupby("ticker"):
        x = x.drop(columns="ticker").reset_index(drop=True)
        den = x["vremya"].dt.normalize()
        w = (x["close"].groupby(den).cumsum() / (x.groupby(den).cumcount() + 1)).to_numpy()
        dfs[tk] = kadry(x["vremya"], x["open"], x["close"], atr=0.01 * x["close"].iloc[0], vwap_den=w)
        dfs[tk]["volume"] = x["volume"].to_numpy()
    return rynok_iz(dfs)


@pytest.mark.parametrize("dop", [{}, {"top_n": 3, "ves": "1/N"}, {"derzhat_dnej": 2, "filtr_shirina": 2}])
def test_t44_razmer_masshtabiruet_net_eksp_komissiyu_sharpe_tot_zhe(dop):
    r = _rynok_sluchajnyj(_dlinnaya(3))
    op = {"strategiya": "S6", "otkl_atr": 0.3, "perenos": True, "vyhod_uroven": False, "maks_barov": 4, **dop}
    a, b = D.poschitat(r, op), D.poschitat(r, dict(op, razmer=0.25))
    assert len(a["sdelki"]) > 20 and a["hash"] != b["hash"]
    for kol in ("net", "eksp", "komissiya", "oborot"):
        np.testing.assert_allclose(b["dni"][kol].to_numpy(), 0.25 * a["dni"][kol].to_numpy(), rtol=1e-12, atol=1e-15)
    assert (a["dni"]["vhody"] == b["dni"]["vhody"]).all() and a["dni"]["komissiya"].sum() > 0
    np.testing.assert_allclose(b["sdelki"]["ves"], 0.25 * a["sdelki"]["ves"], rtol=1e-12)
    np.testing.assert_allclose(b["sdelki"]["rezultat"], 0.25 * a["sdelki"]["rezultat"], rtol=1e-12, atol=1e-15)
    ra, rb = (x["dni"].groupby("den")["net"].sum() / 17 for x in (a, b))
    assert ra.mean() / ra.std(ddof=1) == pytest.approx(rb.mean() / rb.std(ddof=1), rel=1e-10)


def test_vybor_bumaga_s_top_n_filtr_shirina_vhodnoe_pole_derzhat_vyhodnoe():
    r = _rynok_sluchajnyj(_dlinnaya(5))
    op = {"strategiya": "S6", "otkl_atr": 0.3, "perenos": True, "vyhod_uroven": False, "top_n": 3, "derzhat_dnej": 1}

    def vyb(kand):
        return {"kandidaty": kand, "po": "bumaga", "okno_dnej": 60, "shag": "mesyac", "kriterij": "summa"}
    res = D.poschitat(r, dict(op, vybor=vyb([{"filtr_shirina": 2}, {"filtr_shirina": 3}])), s_poziciyami=True)
    assert (res["pozicii"]["poz"] != 0).any()
    with pytest.raises(V.OtkazVarianta):     # derzhat_dnej — поле выхода: выходы общие
        D.poschitat(r, dict(op, vybor=vyb([{"derzhat_dnej": 2}, {"derzhat_dnej": 3}])))


# ---------- Т4.5 порча после T не меняет позиции до T (Т2.5 с тремя новыми полями) ----------

def _variant(rng):
    op = {"strategiya": "S6", "otkl_atr": float(rng.choice([0.2, 0.3, 0.5])), "vyhod_uroven": bool(rng.integers(2)), "perenos": True,
          "derzhat_dnej": [None, 1, 2, 3][int(rng.integers(4))], "filtr_shirina": [None, 2, 3, 4][int(rng.integers(4))],
          "razmer": float(rng.choice([0.25, 0.5, 1.0]))}
    if rng.random() < 0.5:
        op["top_n"], op["ves"] = int(rng.integers(2, 5)), str(rng.choice(["1/17", "1/N"]))
    if rng.random() < 0.4:
        op["vybor"] = {"kandidaty": [{"otkl_atr": 0.2}, {"filtr_shirina": 3, "derzhat_dnej": 2}], "po": "vse", "okno_dnej": 60,
                       "shag": "mesyac", "kriterij": "summa"}
    return op


def _isportit(d, T, rng):
    d = d.copy()
    m = (d["vremya"] >= T).to_numpy()
    for c in ("open", "close"):
        d.loc[m, c] = d.loc[m, c].to_numpy() * np.exp(rng.normal(0, 0.05, m.sum()))
    d.loc[m, "volume"] = rng.integers(1, 10 ** 6, m.sum()).astype(float)
    return d


@pytest.mark.parametrize("seed", range(10))
def test_t45_porcha_budushchego_ne_menyaet_pozicii_do_T(seed):
    rng = np.random.default_rng(seed)
    dl, op = _dlinnaya(200 + seed), _variant(rng)
    setka = pd.DatetimeIndex(np.unique(dl["vremya"]))
    T = setka[int(len(setka) * rng.uniform(0.4, 0.95))]
    a = D.poschitat(_rynok_sluchajnyj(dl), op, s_poziciyami=True)
    b = D.poschitat(_rynok_sluchajnyj(_isportit(dl, T, rng)), op, s_poziciyami=True)
    pa, pb = (r["pozicii"][r["pozicii"]["vremya"] <= T].reset_index(drop=True) for r in (a, b))
    assert pa.equals(pb) and (pa["poz"] != 0).any(), op
    da, db = (r["dni"][r["dni"]["den"] < T.normalize()].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(da, db, check_exact=True)
    ka = ["ticker", "vhod", "storona", "ves", "cena_vhoda"]
    sa, sb = (r["sdelki"][r["sdelki"]["vhod"] < T][ka].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(sa, sb, check_exact=True)


# ---------- гигиена: sys.modules после test_c_dvizhok.test_poryadok_vybor_dopusk_top_n ----------

def test_dvizhok_ne_ostavlyaet_podmen_v_sys_modules():
    import test_c_dvizhok as TD
    pered = {k: id(v) for k, v in sys.modules.items() if k.startswith("c_")}
    mp = pytest.MonkeyPatch()
    for imya, m in TD.PODMENA.items():           # как фикстура `podmena`
        mp.setitem(sys.modules, imya, m)
    try:
        TD.test_poryadok_vybor_dopusk_top_n(types.SimpleNamespace(rynok=TD._rynok_ruchnoj), mp)
    finally:
        mp.undo()
    posle = {k: id(v) for k, v in sys.modules.items() if k.startswith("c_")}
    assert posle == pered
