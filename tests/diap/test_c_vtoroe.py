"""Ц5б: поле `vtoroe` — второе правило внутри варианта (отчёт c8_analiz_S6.md, раздел 4; контракт C_KONTRAKT.md, 2.2).

Итог на баре: poz = razmer · max(ves_pervogo · poz1, poz2) по уже сдвинутым позициям двух обычных прогонов ядра.
Настоящие модули Ц2; `rynok` строится руками, данные — только синтетика. Каталог модулей подменяется переменной C_DIAP_SKRIPTY.
Мутации (таблица — C5b_OTCHET.md): сумма вместо максимума; сочетание до сдвига на бар; `ves_pervogo` не применён; `razmer` не
применён; второе правило наследует поля базы; приоритет причин выхода; хэш без `ves_pervogo`; проверка плеча убрана;
в канон пишется `vtoroe: null` (меняет хэши прежних вариантов).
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
import c_dvizhok as D  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402  (кадры, рынок, порча баров — общие помощники)

KOM = 0.0005
# закрытия одного дня 10:00…18:00; открытие бара = закрытие предыдущего (разрывов нет); VWAP дня = 100, ATR = 2
ZAKR = [100, 102, 97, 97, 97, 97, 100, 100, 100]
# база (S6 пробой, long): событие на баре 1 → poz1 на барах 2…4; второе (S6 отскок, long): событие на баре 2 → poz2 на барах 3…6
POZ1 = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0.0])
POZ2 = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0.0])


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O)):
        monkeypatch.setitem(sys.modules, imya, m)


def lenta(zakr=ZAKR):
    c = np.asarray(zakr, float)
    return C4.kadry(C4.chasy(C4.D1, 10, 10 + len(c) - 1), np.r_[c[0], c[:-1]], c, vwap_den=100.0)


def variant(vp=1.0, vtoroe=None, **baza):
    op = {"strategiya": "S6", "tf": "H1", "rezhim": "proboj", "otkl_atr": 0.5, "storony": "long", "perenos": True,
          "vyhod_uroven": False, "maks_barov": 3}
    op.update(baza)
    op["vtoroe"] = {"opisanie": {"rezhim": "otskok", "otkl_atr": 1.0, "storony": "long", **(vtoroe or {})}, "ves_pervogo": vp}
    return op


def schet(op, zakr=ZAKR):
    return D.poschitat(C4.rynok_iz({"A": lenta(zakr)}), op, s_poziciyami=True)


def net_ruchnoj(poz, zakr=ZAKR, kom=KOM):
    c, p = np.asarray(zakr, float), np.asarray(poz, float)
    return sum(p[t] * log(c[t] / c[t - 1]) for t in range(1, len(c))) - kom * np.abs(np.diff(np.r_[0.0, p])).sum()


# ---------- известный ответ ----------

def test_dve_chasti_po_otdelnosti_kak_zadumano():
    """Опора теста: позиции базы и второго правила по отдельности — именно те, что нарисованы в ZAKR."""
    r1 = schet(dict(variant(), vtoroe=None))["pozicii"]["poz"].to_numpy()
    op2 = {"strategiya": "S6", "tf": "H1", "rezhim": "otskok", "otkl_atr": 1.0, "storony": "long"}
    r2 = schet(op2)["pozicii"]["poz"].to_numpy()
    np.testing.assert_array_equal(r1, POZ1)
    np.testing.assert_array_equal(r2, POZ2)


@pytest.mark.parametrize("vp", [1.0, 0.5, 0.25])
def test_poz_ravna_max_ves_pervogo_poz1_poz2_net_i_komissiya_po_itogu(vp):
    res = schet(variant(vp))
    poz = res["pozicii"]["poz"].to_numpy()
    ozhid = np.maximum(vp * POZ1, POZ2)
    np.testing.assert_allclose(poz, ozhid, atol=1e-15)
    assert poz[1] == 0 and poz[2] == vp * 1.0   # позиция появляется на баре после сигнала (сигнал базы на баре 1)
    d = res["dni"].iloc[0]
    assert d["net"] == pytest.approx(net_ruchnoj(ozhid), abs=1e-12)
    assert d["oborot"] == pytest.approx(np.abs(np.diff(np.r_[0.0, ozhid])).sum())
    assert d["komissiya"] == pytest.approx(KOM * d["oborot"]) and d["vhody"] == 1
    assert d["eksp"] == pytest.approx(np.abs(ozhid).mean())


def test_summa_dala_by_drugoj_otvet():
    """Контроль самого теста: сумма позиций отличается от максимума на барах, где правила пересекаются."""
    assert not np.allclose(POZ1 + POZ2, np.maximum(POZ1, POZ2))
    assert (POZ1 * POZ2).sum() == 2


def test_razmer_umnozhaet_itog_posle_max():
    a, b = schet(variant(0.5)), schet(variant(0.5, razmer=0.5))
    np.testing.assert_allclose(b["pozicii"]["poz"], 0.5 * a["pozicii"]["poz"], atol=1e-15)
    for kol in ("net", "eksp", "komissiya", "oborot"):
        assert b["dni"][kol].iloc[0] == pytest.approx(0.5 * a["dni"][kol].iloc[0], abs=1e-15)
    assert b["sdelki"]["ves"].iloc[0] == pytest.approx(0.25)


def test_sdelka_otrezok_nenulevoj_itogovoj_pozicii_i_tozhdestvo_s_net():
    res = schet(variant(0.5))
    sd = res["sdelki"]
    assert len(sd) == 1
    s = sd.iloc[0]
    assert s["vhod"] == pd.Timestamp("2021-03-01 12:00") and s["vyhod"] == pd.Timestamp("2021-03-01 17:00")
    assert (s["barov"], s["storona"], s["ves"]) == (5, "long", 0.5) and s["cena_vhoda"] == 102 and s["cena_vyhoda"] == 100
    assert s["rezultat"] == pytest.approx(res["dni"]["net"].sum(), abs=1e-12)


def test_prichina_vyhoda_u_pravila_obnulivshegosya_poslednim():
    assert schet(variant(1.0))["sdelki"]["prichina"].iloc[0] == "uroven"          # второе правило вышло на баре 6, база — на 4
    sd = schet(variant(1.0, maks_barov=6))["sdelki"].iloc[0]                       # база держит до бара 7 и вышла последней
    assert sd["prichina"] == "maks_barov" and sd["vyhod"] == pd.Timestamp("2021-03-01 18:00")
    sd = schet(variant(1.0, maks_barov=5))["sdelki"].iloc[0]                       # оба решили выйти на баре 6: при равенстве — база
    assert sd["prichina"] == "maks_barov" and sd["vyhod"] == pd.Timestamp("2021-03-01 17:00")


def test_vtoroe_ne_nasleduet_polya_bazy():
    """У базы maks_barov=3; если бы второе правило его унаследовало, poz2 закончилась бы на баре 5, а не 6."""
    poz = schet(variant(0.5))["pozicii"]["poz"].to_numpy()
    assert poz[6] == 1.0 and poz[7] == 0


def test_vtoroe_ne_nasleduet_top_n_i_ves_bazy():
    """Обе бумаги одновременно дают событие второго правила; у базы top_n=1 — к второму правилу он не относится."""
    zakr = [100, 100, 97, 97, 97, 97, 97, 100, 100]
    r = C4.rynok_iz({"A": lenta(zakr), "B": lenta(zakr)})
    poz = D.poschitat(r, variant(1.0, top_n=1), s_poziciyami=True)["pozicii"]
    for tk in "AB":
        np.testing.assert_array_equal(poz.loc[poz["ticker"] == tk, "poz"], [0, 0, 0, 1, 1, 1, 1, 1, 0])


def test_k3_vtoroe_ne_nasleduet_okno_vhoda_bazy_beret_umolchanie_kontrakta():
    """К3 (c9_analiz_chestnost_kod.md): у базы окно входа [11:00, 12:00) — событие второго правила в 12:00 в него не попадает, но у второго
    правила окно по умолчанию [10:00, 17:00). Унаследуй оно окно базы — позиция 2 пропала бы и итог был бы POZ1."""
    res = schet(variant(0.5, okno_vhoda=["11:00", "12:00"]))
    np.testing.assert_allclose(res["pozicii"]["poz"].to_numpy(), np.maximum(0.5 * POZ1, POZ2), atol=1e-15)
    sama_baza = schet(dict(variant(0.5, okno_vhoda=["11:00", "12:00"]), vtoroe=None))["pozicii"]["poz"].to_numpy()
    np.testing.assert_array_equal(sama_baza, POZ1)                                     # база с этим окном входит (событие в 11:00)
    assert V.normalizovat(variant(0.5, okno_vhoda=["11:00", "12:00"]))["vtoroe"]["opisanie"]["okno_vhoda"] == ["10:00", "17:00"]


def test_k3_vtoroe_ne_nasleduet_filtr_obema_bazy():
    """У базы filtr_obem=2,0 (объём 1000 < 2·obem_sr = 2000) — база не входит вовсе; у второго правила фильтра нет, его позиция — POZ2.
    Унаследуй оно фильтр объёма — позиций не было бы совсем."""
    res = schet(variant(1.0, filtr_obem=2.0))
    np.testing.assert_array_equal(res["pozicii"]["poz"].to_numpy(), POZ2)
    assert V.normalizovat(variant(1.0, filtr_obem=2.0))["vtoroe"]["opisanie"]["filtr_obem"] is None


def test_k3_vtoroe_beret_svoi_polya_a_ne_umolchaniya_bazy():
    """Контроль К3: свои поля второго правила (окно, фильтр объёма) действуют, умолчания контракта — только для не названных."""
    res = schet(variant(1.0, vtoroe={"filtr_obem": 2.0}))
    np.testing.assert_array_equal(res["pozicii"]["poz"].to_numpy(), POZ1)              # второе правило с фильтром 2,0 молчит — итог = база
    res = schet(variant(1.0, vtoroe={"okno_vhoda": ["10:00", "12:00"]}))
    np.testing.assert_array_equal(res["pozicii"]["poz"].to_numpy(), POZ1)              # событие 12:00 вне его окна [10:00, 12:00)


def test_bez_vtoroe_prezhnij_put():
    op = dict(variant(), vtoroe=None)
    assert "vtoroe" not in V.normalizovat(op)
    np.testing.assert_array_equal(schet(op)["pozicii"]["poz"], POZ1)


# ---------- плечо ----------

def _dve_bumagi(b_pereseka):
    a = lenta([100, 102, 102, 102, 102, 102, 102, 100, 100])
    b = lenta([100, 100, 97, 97, 97, 97, 97, 100, 100] if b_pereseka else [100] * 9)
    return C4.rynok_iz({"A": a, "B": b})


def test_plecho_sverh_17_otkaz_yadra():
    op = variant(1.0, top_n=1, ves="1/N", maks_barov=5)
    with pytest.raises(E.OshibkaYadra):
        D.poschitat(_dve_bumagi(True), op)              # A: 17 с бара 2, B: 1 с бара 3 → 18/17
    res = D.poschitat(_dve_bumagi(False), op, s_poziciyami=True)    # B молчит — одна позиция 17, не больше
    assert res["pozicii"]["poz"].max() == pytest.approx(17.0)


# ---------- описание и хэш ----------

def test_hash_bez_vtoroe_ne_izmenilsya():
    """Канон без `vtoroe` не содержит ключа: хэши вариантов до Ц5б прежние (значение посчитано кодом до правки)."""
    assert V.hash_opisaniya({"strategiya": "S5"}) == "3347857da443983b"
    assert V.hash_opisaniya({"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long"}) == "7f3acd959e73b1e0"
    assert V.hash_opisaniya({"strategiya": "S5", "vtoroe": None}) == V.hash_opisaniya({"strategiya": "S5"})


@pytest.mark.parametrize("izm", [{"ves_pervogo": 0.5}, {"opisanie": {"otkl_atr": 1.25}}, {"opisanie": {"rezhim": "proboj"}},
                                 {"opisanie": {"filtr_obem": 2.0}}, {"opisanie": {"vyhod_uroven": False}},
                                 {"opisanie": {"maks_barov": 4}}, {"opisanie": {"okno_vhoda": ["11:00", "16:00"]}},
                                 {"opisanie": {"vremya_vyhoda": "17:00"}}, {"opisanie": {"vwap": "ned"}},
                                 {"opisanie": {"filtr_rynok": "vyshe"}}, {"opisanie": {"perenos": True}}])
def test_hash_menyaetsya_ot_lyubogo_polya_vtorogo_pravila(izm):
    a = variant(1.0)
    b = {**a, "vtoroe": {"ves_pervogo": a["vtoroe"]["ves_pervogo"], **{**a["vtoroe"], **izm}}}
    if "opisanie" in izm:
        b["vtoroe"]["opisanie"] = {**a["vtoroe"]["opisanie"], **izm["opisanie"]}
    assert V.hash_opisaniya(a) != V.hash_opisaniya(b) != V.hash_opisaniya(dict(a, vtoroe=None))


def test_normalizaciya_idempotentna_umolchaniya_vtorogo_pravila_i_edinica_float():
    a = variant(1)                                                   # ves_pervogo=1 (int) и 1.0 — один хэш
    assert V.hash_opisaniya(a) == V.hash_opisaniya(variant(1.0))
    k = V.normalizovat(a)
    assert V.normalizovat(k) == k and type(k["vtoroe"]["ves_pervogo"]) is float
    vo = k["vtoroe"]["opisanie"]
    assert vo["vremya_vyhoda"] == "18:00" and vo["perenos"] is False and vo["vyhod_uroven"] is True and vo["maks_barov"] is None
    assert not {"strategiya", "tf", "top_n", "ves", "razmer", "dopusk_bumagi", "vybor", "vtoroe"} & set(vo)   # у второго правила — умолчания
    bez = {"opisanie": {"rezhim": "otskok", "otkl_atr": 1.0, "storony": "long"}}
    assert V.normalizovat(dict(a, vtoroe=bez))["vtoroe"]["ves_pervogo"] == 1.0   # умолчание ves_pervogo


OB = {"rezhim": "otskok", "storony": "long"}


@pytest.mark.parametrize("op", [
    dict(variant(), vtoroe=5), dict(variant(), vtoroe={}), dict(variant(), vtoroe={"ves_pervogo": 1.0}),
    dict(variant(), vtoroe={"opisanie": OB, "lishnee": 1}), dict(variant(), vtoroe={"opisanie": [1]}),
    *[dict(variant(), vtoroe={"opisanie": {**OB, p: v}}) for p, v in (
        ("strategiya", "S6"), ("tf", "H1"), ("top_n", 2), ("ves", "1/17"), ("dopusk_bumagi", None), ("vybor", None),
        ("razmer", 1.0), ("vtoroe", None))],
    dict(variant(), vtoroe={"opisanie": {"rezhim": "otskok"}}),                          # storony по умолчанию «obe»
    dict(variant(), vtoroe={"opisanie": {"rezhim": "otskok", "storony": "obe"}}),
    dict(variant(storony="obe")),
    dict(variant(dopusk_bumagi={"okno_dnej": 20, "porog": 0.0})),
    dict(variant(vybor={"kandidaty": [{"otkl_atr": 0.3}, {"otkl_atr": 0.4}], "po": "vse", "okno_dnej": 60, "shag": "mesyac",
                        "kriterij": "summa"})),
    variant(0.0), variant(1.5), variant(-0.1), variant("1"), variant(True), variant(float("nan")),
    dict(variant(), vtoroe={"opisanie": {**OB, "urovni": ["S1"]}}),                      # поле S5 в S6
    dict(variant(), vtoroe={"opisanie": {**OB, "otkl_atr": -1.0}}),
    dict(variant(), vtoroe={"opisanie": {**OB, "derzhat_dnej": 1}}),                     # derzhat_dnej без perenos
])
def test_otkaz(op):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(op)


def test_vtoroe_v_kandidatah_vybor_zapreshchen():
    op = {"strategiya": "S6", "storony": "long", "vybor": {"kandidaty": [{"otkl_atr": 0.3}, {"vtoroe": variant()["vtoroe"]}],
                                                           "po": "vse", "okno_dnej": 60, "shag": "mesyac", "kriterij": "summa"}}
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(op)


def test_s5_vtoroe_s_urovnyami_dopustimo_i_hash_zavisit_ot_urovnej():
    a = {"strategiya": "S5", "storony": "long", "vtoroe": {"opisanie": {"storony": "long", "urovni": ["S1"]}}}
    b = {"strategiya": "S5", "storony": "long", "vtoroe": {"opisanie": {"storony": "long", "urovni": ["S1", "P"]}}}
    assert V.normalizovat(a)["vtoroe"]["opisanie"]["urovni"] == ["S1"] and V.hash_opisaniya(a) != V.hash_opisaniya(b)


# ---------- случайные варианты: тождество и Т2.5 ----------

def _sluchajnyj(rng):
    vtoroe = {"rezhim": str(rng.choice(["otskok", "proboj"])), "otkl_atr": float(rng.choice([0.2, 0.3, 0.5])), "storony": "long",
              "vyhod_uroven": bool(rng.integers(2))}
    if rng.random() < 0.5:
        vtoroe["filtr_obem"] = 1.0
    if rng.random() < 0.3:
        vtoroe.update(perenos=True, derzhat_dnej=int(rng.integers(1, 3)))
    op = {"strategiya": "S6", "tf": "H1", "rezhim": str(rng.choice(["otskok", "proboj"])), "storony": "long", "perenos": True,
          "otkl_atr": float(rng.choice([0.2, 0.3, 0.5])), "vyhod_uroven": bool(rng.integers(2)),
          "razmer": float(rng.choice([0.25, 1.0])), "vtoroe": {"opisanie": vtoroe, "ves_pervogo": float(rng.choice([0.5, 1.0]))}}
    if rng.random() < 0.5:
        op["top_n"] = int(rng.integers(2, 5))
    if rng.random() < 0.5:
        op["maks_barov"] = int(rng.integers(2, 6))
    return op


@pytest.mark.parametrize("seed", range(8))
def test_sluchajnye_varianty_tozhdestvo_rezultat_net_i_max_pozicij(seed):
    rng = np.random.default_rng(300 + seed)
    r, op = C4._rynok_sluchajnyj(C4._dlinnaya(40 + seed, ndnej=100)), _sluchajnyj(rng)
    res = D.poschitat(r, op, s_poziciyami=True)
    assert len(res["sdelki"]) > 5, op
    for tk in r["bumagi"]:
        ob = res["sdelki"].loc[res["sdelki"]["ticker"] == tk, "rezultat"].sum()
        assert ob == pytest.approx(res["dni"].loc[res["dni"]["ticker"] == tk, "net"].sum(), abs=1e-9)
    p1 = D.poschitat(r, dict(op, vtoroe=None, razmer=1.0), s_poziciyami=True)["pozicii"]["poz"].to_numpy()
    v2 = {"strategiya": "S6", "tf": "H1", **op["vtoroe"]["opisanie"]}
    p2 = D.poschitat(r, v2, s_poziciyami=True)["pozicii"]["poz"].to_numpy()
    itog = res["pozicii"]["poz"].to_numpy()
    np.testing.assert_allclose(itog, op["razmer"] * np.maximum(op["vtoroe"]["ves_pervogo"] * p1, p2), atol=1e-12)
    assert (np.abs(itog) > 0).sum() > (np.abs(op["razmer"] * p1) > 0).sum() * 0.5


@pytest.mark.parametrize("seed", range(10))
def test_t25_porcha_budushchego_ne_menyaet_pozicii_do_T(seed):
    rng = np.random.default_rng(400 + seed)
    dl, op = C4._dlinnaya(500 + seed), _sluchajnyj(rng)
    setka = pd.DatetimeIndex(np.unique(dl["vremya"]))
    T = setka[int(len(setka) * rng.uniform(0.4, 0.95))]
    a = D.poschitat(C4._rynok_sluchajnyj(dl), op, s_poziciyami=True)
    b = D.poschitat(C4._rynok_sluchajnyj(C4._isportit(dl, T, rng)), op, s_poziciyami=True)
    pa, pb = (r["pozicii"][r["pozicii"]["vremya"] <= T].reset_index(drop=True) for r in (a, b))
    assert pa.equals(pb) and (pa["poz"] != 0).any(), op
    da, db = (r["dni"][r["dni"]["den"] < T.normalize()].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(da, db, check_exact=True)
    ka = ["ticker", "vhod", "storona", "ves", "cena_vhoda"]
    sa, sb = (r["sdelki"][r["sdelki"]["vhod"] < T][ka].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(sa, sb, check_exact=True)
