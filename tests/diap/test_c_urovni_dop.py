"""Ц11г: уровни S5 других семейств и периодов, объём того же времени дня, `sila_po` (C_KONTRAKT_DOP3.md, разделы 2, 3).

Мутации (проверены временной правкой кода): уровни из текущей недели (period берёт текущий, а не прошлый); среднее объёма
с текущим днём; среднее объёма по всем барам, а не того же времени.
Новые поля описания проверяет c_variant (лист Ц11в): здесь `normalizovat` пропускает их мимо себя, чтобы тест не зависел от соседа.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("C_SKRIPTY", str(KOREN / "scripts/diap")))
import c_signaly as S  # noqa: E402
import c_urovni_dop as U  # noqa: E402

NOVYE = ("urovni_vid", "urovni_period", "sila_po", "filtr_obem_vremya")


@pytest.fixture(autouse=True)
def _novye_polya(monkeypatch):
    real = S.normalizovat

    def f(op):
        svoi = {k: op[k] for k in NOVYE if k in op}
        if "urovni" in op and set(op["urovni"]) & {"S3", "R3"}:
            svoi["urovni"] = op["urovni"]
        kanon = real({k: v for k, v in op.items() if k not in svoi})
        return {**kanon, **svoi}

    monkeypatch.setattr(S, "normalizovat", f)


def bary(vremena, high, low, close, volume=1000.0, **kol):
    n = len(vremena)
    d = pd.DataFrame({"vremya": pd.to_datetime(vremena), "high": np.asarray(high, float), "low": np.asarray(low, float),
                      "close": np.asarray(close, float)})
    d["open"] = d["close"]
    d["volume"] = volume if np.isscalar(volume) else np.asarray(volume, float)
    d["atr"] = 2.0
    d["obem_sr"] = 1000.0
    d["den"] = d["vremya"].dt.normalize()
    for imya in ("S2", "S1", "P", "R1", "R2"):
        d[imya] = np.nan
    for k, v in kol.items():
        d[k] = v
    assert len(d) == n
    return d


def den1_den2():
    """День 1 — H 110, L 90, C 100; день 2 — три бара. Столбцы S2…R2 дня 2 — классика от тех же H, L, C."""
    t = ["2021-03-01 10:00", "2021-03-02 10:00", "2021-03-02 11:00", "2021-03-02 12:00"]
    d = bary(t, [110, 80, 80, 80], [90, 79, 79, 79], [100, 79.5, 79.5, 79.5])
    for imya, x in (("S2", 80.0), ("S1", 90.0), ("P", 100.0), ("R1", 110.0), ("R2", 120.0)):
        d[imya] = [np.nan, x, x, x]
    return d


def kol(m, imya):
    return m[:, U.NAZVANIYA.index(imya)]


# ---- семейства уровней: H 110, L 90, C 100 ----

def test_klass_den_R3_S3_i_staroe_pobitno():
    d = den1_den2()
    m = U.matrica_urovnej(d, {})
    assert m.shape == (4, 7) and np.isnan(m[0]).all()
    assert np.allclose(kol(m, "R3")[1:], 130.0) and np.allclose(kol(m, "S3")[1:], 70.0)
    for imya in ("S2", "S1", "P", "R1", "R2"):
        assert (kol(m, imya)[1:] == d[imya].to_numpy()[1:]).all()  # побитно из rynok


def test_fibo():
    m = U.matrica_urovnej(den1_den2(), {"urovni_vid": "fibo"})
    r = {u: kol(m, u)[1] for u in ("S3", "S2", "S1", "P", "R1", "R2", "R3")}
    assert np.allclose([r["R1"], r["R2"], r["R3"]], [107.64, 112.36, 120.0])
    assert np.allclose([r["S1"], r["S2"], r["S3"]], [92.36, 87.64, 80.0]) and r["P"] == 100.0


def test_kamarilya():
    m = U.matrica_urovnej(den1_den2(), {"urovni_vid": "kamarilya"})
    assert np.allclose([kol(m, u)[2] for u in ("R1", "R2", "R3")], [101.8333333, 103.6666667, 105.5])
    assert np.allclose([kol(m, u)[2] for u in ("S1", "S2", "S3")], [98.1666667, 96.3333333, 94.5])
    assert np.allclose(kol(m, "P")[1:], 100.0)  # P = C прошлого дня


def test_vudi_P_s_zakrytiem_proshlogo_dnya():
    d = den1_den2()
    d.loc[0, "close"] = 104.0
    m = U.matrica_urovnej(d, {"urovni_vid": "vudi"})
    P = (110 + 90 + 2 * 104) / 4
    assert np.isclose(kol(m, "P")[1], P) and np.isclose(kol(m, "R1")[1], 2 * P - 90)
    assert np.isclose(kol(m, "R3")[1], 110 + 2 * (P - 90)) and np.isclose(kol(m, "S3")[1], 90 - 2 * (110 - P))


# ---- неделя и месяц: только прошлый период ----

def test_nedelya_po_proshloj_nedele():
    dni = ["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04", "2021-03-05", "2021-03-08", "2021-03-09", "2021-03-10"]
    high = [101, 110, 103, 104, 105, 200, 300, 400]
    low = [99, 98, 90, 97, 96, 150, 160, 170]
    close = [100, 101, 102, 103, 104, 180, 190, 195]
    d = bary([x + " 10:00" for x in dni], high, low, close)
    H, L, C = U.hlc_proshlogo(d, "ned")
    assert np.isnan(H[:5]).all()
    assert (H[5:] == 110).all() and (L[5:] == 90).all() and (C[5:] == 104).all()  # не текущая неделя 200/150/180
    m = U.matrica_urovnej(d, {"urovni_vid": "kamarilya", "urovni_period": "ned"})
    assert np.allclose(kol(m, "P")[5:], 104.0) and np.allclose(kol(m, "R3")[5:], 104 + 1.1 * 20 / 4)


def test_mesyac_po_proshlomu_mesyacu():
    dni = ["2021-02-22", "2021-02-26", "2021-03-01", "2021-03-15", "2021-04-01"]
    d = bary([x + " 10:00" for x in dni], [120, 130, 300, 310, 500], [100, 95, 250, 260, 400], [110, 112, 280, 290, 450])
    H, L, C = U.hlc_proshlogo(d, "mes")
    assert np.isnan(H[:2]).all()
    assert list(H[2:]) == [130, 130, 310] and list(L[2:]) == [95, 95, 250] and list(C[2:]) == [112, 112, 290]


def test_den_period_proshlyj_den():
    H, L, C = U.hlc_proshlogo(den1_den2(), "den")
    assert np.isnan(H[0]) and (H[1:] == 110).all() and (L[1:] == 90).all() and (C[1:] == 100).all()


# ---- объём того же времени дня ----

def kadry_obema():
    """Четыре дня; 10:00 — объёмы 100, 200, 300, 1000; 11:00 — 5000 на днях 1, 3, 4 (в день 2 бара 11:00 нет)."""
    t, v = [], []
    for den, v10, v11 in (("01", 100, 5000), ("02", 200, None), ("03", 300, 5000), ("04", 1000, 5000)):
        t.append(f"2021-03-{den} 10:00"), v.append(v10)
        if v11 is not None:
            t.append(f"2021-03-{den} 11:00"), v.append(v11)
    return bary(t, 1, 1, 1, volume=v)


def test_srednij_obem_togo_zhe_vremeni():
    d = kadry_obema()
    sr = U.obem_sr_vremya(d, 2)
    t10 = d["vremya"].dt.hour.to_numpy() == 10
    assert np.isnan(sr[t10][:2]).all()
    assert np.allclose(sr[t10][2:], [150.0, 250.0])  # без текущего дня; бары 11:00 в среднее 10:00 не входят
    t11 = ~t10
    assert np.isnan(sr[t11][:2]).all() and sr[t11][2] == 5000.0  # день без бара 11:00 пропущен: дни 1 и 3


def test_filtr_obem_vremya_maska_i_nehvatka_dnej():
    d = kadry_obema()
    m2 = U.maska_obema_vremya(d, {"k": 2.0, "dnej": 2})
    t10 = d["vremya"].dt.hour.to_numpy() == 10
    assert list(m2[t10]) == [False, False, True, True]  # 300 ≥ 2·150, 1000 ≥ 2·250; первые дни — мало истории
    assert list(U.maska_obema_vremya(d, {"k": 5.0, "dnej": 2})[t10][2:]) == [False, False]  # 300 < 750, 1000 < 1250
    assert not U.maska_obema_vremya(d, {"k": 0.1, "dnej": 3})[t10][:3].any()  # трёх дней истории ещё нет


# ---- события: уровни S3, R3 и sila_po ----

def s5(**kw):
    return {"strategiya": "S5", "okno_vhoda": ["00:00", "23:59"], "podtverzhdenie": False, **kw}


def test_sobytie_S3_i_R3_nomera_5_6():
    d = den1_den2()
    d["close"] = [100, 72, 71, 71]
    d["low"] = [90, 71, 69, 70.5]
    d["high"] = [110, 72.5, 71.5, 71.5]
    r = S.sobytiya(d, s5(urovni=["S3"]))
    assert list(r["napr"]) == [0, 0, 1, 0] and r["i_urovnya"][2] == 5 and np.isclose(r["sila"][2], 0.5)
    d["close"], d["low"], d["high"] = [100, 129, 128, 128], [90, 128, 127, 127], [110, 129.5, 131, 128.5]
    r = S.sobytiya(d, s5(urovni=["R3"]))
    assert list(r["napr"]) == [0, 0, -1, 0] and r["i_urovnya"][2] == 6 and np.isclose(r["sila"][2], 1.0)


def test_sobytie_po_fibo_R3_120():
    d = den1_den2()
    d["close"], d["low"], d["high"] = [100, 119, 118, 118], [90, 118, 117, 117], [110, 119.5, 121, 118.5]
    r = S.sobytiya(d, s5(urovni=["R3"], urovni_vid="fibo"))
    assert list(r["napr"]) == [0, 0, -1, 0] and np.isclose(r["sila"][2], 1.0)  # |118 − 120| / 2
    assert not S.sobytiya(d, s5(urovni=["R3"]))["napr"].any()  # у klass R3 = 130: события нет


def test_filtr_obem_vremya_v_sobytiyah():
    d = kadry_obema()
    d["S2"], d["S1"], d["P"], d["R1"], d["R2"] = 0.5, 0.5, 0.5, 0.5, 0.5
    d["low"], d["high"] = 0.4, 2.0
    d["close"] = np.tile([1.0, 2.0], len(d))[:len(d)]
    sam = S.sobytiya(d, s5(urovni=["P"]))["napr"]
    s_f = S.sobytiya(d, s5(urovni=["P"], filtr_obem_vremya={"k": 2.0, "dnej": 2}))["napr"]
    assert (sam != 0).sum() == 6
    assert list(s_f != 0) == [False, False, False, True, False, True, False]  # 300 ≥ 2·150 и 1000 ≥ 2·250 на 10:00


def test_sila_po_obem():
    d = den1_den2()
    d["close"], d["low"], d["high"] = [100, 72, 71, 71], [90, 71, 69, 70.5], [110, 72.5, 71.5, 71.5]
    d["volume"] = [1.0, 1.0, 2500.0, 1.0]
    d["obem_sr"] = [np.nan, 1000.0, 1000.0, 1000.0]
    otkl = S.sobytiya(d, s5(urovni=["S3"]))
    obem = S.sobytiya(d, s5(urovni=["S3"], sila_po="obem"))
    assert np.isclose(otkl["sila"][2], 0.5) and np.isclose(obem["sila"][2], 2.5)
    assert list(obem["napr"]) == list(otkl["napr"])  # меняется только сила
    d["obem_sr"] = np.nan
    assert S.sobytiya(d, s5(urovni=["S3"], sila_po="obem"))["sila"][2] == 0.0  # NaN — 0


def test_sila_po_obem_togo_zhe_vremeni():
    d = kadry_obema()
    sila = U.sila_obem(d, {"filtr_obem_vremya": {"k": 1.0, "dnej": 2}})
    t10 = d["vremya"].dt.hour.to_numpy() == 10
    assert np.allclose(sila[t10], [0.0, 0.0, 300 / 150, 1000 / 250])  # NaN — 0
