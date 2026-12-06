"""Ц2б: `c_otbor` — допуск бумаги по окну (Т2.10) и выбор параметров по окну (Т2.11); контракт C_KONTRAKT.md, раздел 3, п. 9, 10.

Известные ответы — руками на малых рядах; «честная половина» — перебор случайных таблиц против медленной эталонной реализации
(циклы, `np.std`) и порча всех значений с дня D: решения до D (и в самом D) не меняются.
Каталог модулей можно подменить переменной окружения C_DIAP_SKRIPTY (так прогоняются подложенные ошибки, см. отчёт листа).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_otbor as O  # noqa: E402

DNI = pd.bdate_range("2021-01-04", periods=10)
VYBOR = {"kandidaty": [{}, {}], "po": "bumaga", "okno_dnej": 60, "shag": "mesyac", "kriterij": "summa"}


def _tab(znacheniya, dni=DNI, bumagi=("A",)):
    return pd.DataFrame(np.asarray(znacheniya, dtype=float).reshape(len(dni), -1), index=dni, columns=list(bumagi))


# ---------- maska_dopuska (Т2.10) ----------

def test_maska_ruchnoj_primer():
    net = _tab([1, 1, 1, -5, 0, 0, 0, 3, -3, 0.5])
    m = O.maska_dopuska(net, DNI, 3, 0.0)["A"].tolist()
    # день i видит суммы дней i-3…i-1: i=3 → 3; i=4 → -3; i=5 → -4; i=6 → -5; i=7 → 0 (строго > 0: нет); i=8 → 3; i=9 → 0
    assert m == [False, False, False, True, False, False, False, False, True, False]


def test_maska_okno_nepolnoe_false_dazhe_pri_ogromnoj_pribyli():
    m = O.maska_dopuska(_tab([100.0] * 10), DNI, 4, -1e9)["A"].tolist()
    assert m == [False] * 4 + [True] * 6


def test_maska_porog_strogij():
    net = _tab([0.25] * 10)  # сумма окна 3 дня = 0.75 ровно
    assert not O.maska_dopuska(net, DNI, 3, 0.75)["A"].iloc[3:].any()
    assert O.maska_dopuska(net, DNI, 3, 0.7499)["A"].iloc[3:].all()


def test_maska_porcha_dnya_D_ne_menyaet_maski_dnya_D():
    """Т2.10: «бумажная» доходность дня D не входит в решение дня D; она входит в решение следующего дня."""
    net = _tab([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    isporcheno = net.copy()
    isporcheno.iloc[6] = -50.0
    a, b = O.maska_dopuska(net, DNI, 3, 0.0)["A"], O.maska_dopuska(isporcheno, DNI, 3, 0.0)["A"]
    assert a.iloc[:7].tolist() == b.iloc[:7].tolist()
    assert a.iloc[7] and not b.iloc[7]  # день 7 уже видит порчу дня 6


def test_maska_dni_bez_stroki_ravny_nulyu_i_stolbcy_nezavisimy():
    dni = pd.bdate_range("2021-01-04", periods=6)
    tab = pd.DataFrame({"A": [1.0, 1.0, 1.0], "B": [-1.0, -1.0, -1.0]}, index=dni[[0, 2, 4]])
    m = O.maska_dopuska(tab, dni, 2, 0.0)
    assert m["A"].tolist() == [False, False, True, True, True, True]  # суммы окон: 1+0, 0+1, 1+0 …
    assert not m["B"].any()


def test_maska_otkazy():
    with pytest.raises(ValueError):
        O.maska_dopuska(_tab([0.0] * 10), DNI, 0, 0.0)
    with pytest.raises(ValueError):
        O.maska_dopuska(_tab([0.0] * 10), DNI[::-1], 3, 0.0)


# ---------- nomer_perioda ----------

def test_nomer_perioda_mesyac_i_god():
    dni = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-29", "2021-02-01", "2022-01-03"])
    assert O.nomer_perioda(dni, "mesyac").tolist() == [0, 0, 1, 1, 2, 3]
    assert O.nomer_perioda(dni, "god").tolist() == [0, 0, 1, 1, 1, 2]
    with pytest.raises(ValueError):
        O.nomer_perioda(dni, "nedelya")


# ---------- vybor_kandidatov (Т2.11) ----------

def _dni_dvuh_mesyacev():
    return pd.bdate_range("2021-01-04", "2021-03-31")


def _vybor(**kw):
    return dict(VYBOR, okno_dnej=2, **kw)  # окно 2 — только для функции отбора (проверка контракта — в c_variant)


def test_vybor_summa_ruchnoj_primer():
    dni = _dni_dvuh_mesyacev()
    n = len(dni)
    a = pd.DataFrame(0.0, index=dni, columns=["X", "Y"])
    b = a.copy()
    a.iloc[:, 0], b.iloc[:, 0] = 0.01, -0.01   # X: в начале у кандидата 0 плюс; у Y обратное
    a.iloc[:, 1], b.iloc[:, 1] = -0.01, 0.01
    r = O.vybor_kandidatov([a, b], dni, _vybor(kriterij="summa"))
    fev = dni.get_loc(pd.Timestamp("2021-02-01"))
    assert (r.iloc[:2] == -1).all().all()           # окно неполное: период 0 начинается в день 0
    assert (r.iloc[2:fev] == -1).all().all()        # тот же период (январь), номер не меняется
    assert (r.iloc[fev:][["X"]] == 0).all().all() and (r.iloc[fev:][["Y"]] == 1).all().all()
    assert r.shape == (n, 2) and r.dtypes.eq(np.int64).all()


def test_vybor_vse_beret_luchshij_po_srednemu():
    dni = _dni_dvuh_mesyacev()
    a = pd.DataFrame({"X": 0.03, "Y": -0.01}, index=dni)   # среднее оценок по бумагам: 0.01 в день
    b = pd.DataFrame({"X": -0.02, "Y": 0.015}, index=dni)  # −0.0025 в день
    po_bumage = O.vybor_kandidatov([a, b], dni, _vybor(kriterij="summa", po="bumaga"))
    vse = O.vybor_kandidatov([a, b], dni, _vybor(kriterij="summa", po="vse"))
    fev = dni.get_loc(pd.Timestamp("2021-02-01"))
    assert po_bumage.iloc[fev].tolist() == [0, 1]
    assert vse.iloc[fev].tolist() == [0, 0]


def test_vybor_ravenstvo_menshij_nomer_i_nulevoj_razbros():
    dni = _dni_dvuh_mesyacev()
    nol = pd.DataFrame(0.0, index=dni, columns=["X"])
    postoyannyj = pd.DataFrame(0.01, index=dni, columns=["X"])  # std = 0 → оценка sharp 0, как у нулевого
    r = O.vybor_kandidatov([nol, postoyannyj, nol.copy()], dni, _vybor(kriterij="sharp"))
    assert r["X"].iloc[-1] == 0


def test_vybor_sharp_ddof_1():
    """Оценка sharp: mean/std(ddof=1)·√252; ряд (1,−1) и ряд (3,1) различаются только по знаку/разбросу: сверка с числом."""
    dni = pd.bdate_range("2021-01-04", "2021-02-26")
    ryad0 = np.resize([2.0, 0.0], len(dni))      # mean 1, std(ddof=1) для окна 2 = √2 → оценка √252/√2
    ryad1 = np.resize([0.5, 0.5], len(dni))      # std 0 → 0
    r = O.vybor_kandidatov([pd.DataFrame({"X": ryad1}, index=dni), pd.DataFrame({"X": ryad0}, index=dni)], dni, _vybor(kriterij="sharp"))
    assert r["X"].iloc[-1] == 1
    o = O._ocenki(np.array([[[2.0], [0.0]]]), "sharp")
    assert o[0, 0] == pytest.approx(1.0 / np.sqrt(2.0) * np.sqrt(252.0), rel=1e-12)


def test_vybor_okno_ne_vklyuchaet_pervyj_den_perioda():
    """Т2.11: оценка периода — по дням строго раньше его первого дня."""
    dni = _dni_dvuh_mesyacev()
    fev = dni.get_loc(pd.Timestamp("2021-02-01"))
    a = pd.DataFrame(0.0, index=dni, columns=["X"])
    b = pd.DataFrame(0.0, index=dni, columns=["X"])
    a.iloc[fev - 2 : fev] = 0.01       # кандидат 0 лучше на двух днях окна
    b.iloc[fev] = 5.0                  # у кандидата 1 огромная прибыль в сам первый день периода
    assert O.vybor_kandidatov([a, b], dni, _vybor(kriterij="summa"))["X"].iloc[fev] == 0
    assert O.vybor_kandidatov([a, b], dni, _vybor(kriterij="summa"))["X"].iloc[fev + 1] == 0


def test_vybor_nepolnoe_okno_daet_minus_odin_i_otkazy():
    dni = _dni_dvuh_mesyacev()
    a = pd.DataFrame(0.01, index=dni, columns=["X"])
    r = O.vybor_kandidatov([a, a * 2], dni, dict(_vybor(kriterij="summa"), okno_dnej=50))  # 50 дней: к 1 марта прошло только 40
    assert (r == -1).all().all()
    with pytest.raises(ValueError):
        O.vybor_kandidatov([], dni, _vybor(kriterij="summa"))
    with pytest.raises(ValueError):
        O.vybor_kandidatov([a, a], dni, _vybor(kriterij="mediana"))


# ---------- честная половина: перебор против эталона и порча будущего ----------

def _sluchajnye(seed):
    rng = np.random.default_rng(seed)
    dni = pd.bdate_range("2019-01-01", periods=int(rng.integers(150, 300)))
    dni = dni[np.sort(rng.choice(len(dni), size=len(dni) - 10, replace=False))]  # дыры в календаре
    k, b = int(rng.integers(2, 5)), int(rng.integers(1, 4))
    bumagi = list("ABC")[:b]
    tabl = []
    for _ in range(k):
        v = rng.normal(0, 0.01, size=(len(dni), b)) * (rng.random((len(dni), b)) < 0.4)  # много нулей: бумага не торгует
        tabl.append(pd.DataFrame(v, index=dni, columns=bumagi))
    if k > 2:
        tabl[2] = tabl[0].copy()  # точное равенство кандидатов
    vybor = {"kandidaty": [{}] * k, "po": rng.choice(["bumaga", "vse"]), "okno_dnej": int(rng.integers(5, 60)),
             "shag": rng.choice(["mesyac", "god"]), "kriterij": rng.choice(["sharp", "summa"])}
    return dni, tabl, vybor


def _etalon(tabl, dni, vybor):
    """Медленно и в лоб: циклы, np.std; первый день периода — по группировке pandas."""
    okno, b = vybor["okno_dnej"], tabl[0].shape[1]
    kl = (dni.year * 100 + (dni.month if vybor["shag"] == "mesyac" else 0)).to_numpy()
    res = np.full((len(dni), b), -1)
    nachala = [i for i in range(len(dni)) if i == 0 or kl[i] != kl[i - 1]]
    for j, i0 in enumerate(nachala):
        i1 = nachala[j + 1] if j + 1 < len(nachala) else len(dni)
        if i0 < okno:
            continue
        o = np.zeros((len(tabl), b))
        for c, t in enumerate(tabl):
            for q in range(b):
                x = t.iloc[i0 - okno : i0, q].to_numpy()
                if vybor["kriterij"] == "summa":
                    o[c, q] = x.sum()
                else:
                    s = np.std(x, ddof=1)
                    o[c, q] = 0.0 if s <= 1e-12 else x.mean() / s * np.sqrt(252)
        if vybor["po"] == "vse":
            m = o.mean(axis=1)
            res[i0:i1, :] = min(range(len(tabl)), key=lambda c: (-m[c], c))
        else:
            for q in range(b):
                res[i0:i1, q] = min(range(len(tabl)), key=lambda c: (-o[c, q], c))
    return res


@pytest.mark.parametrize("seed", range(40))
def test_vybor_perebor_protiv_etalona_i_porcha_budushchego(seed):
    dni, tabl, vybor = _sluchajnye(seed)
    r = O.vybor_kandidatov(tabl, dni, vybor)
    assert (r.to_numpy() == _etalon(tabl, dni, vybor)).all()
    # Т2.11: порча всех значений с дня d0 (случайный первый день периода) не меняет выбор периодов, начавшихся не позже d0
    rng = np.random.default_rng(1000 + seed)
    pid = O.nomer_perioda(dni, vybor["shag"])
    nachala = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    i0 = int(rng.choice(nachala))
    isporcheno = []
    for t in tabl:
        t2 = t.copy()
        t2.iloc[i0:] = rng.normal(0, 1.0, size=t2.iloc[i0:].shape)
        isporcheno.append(t2)
    r2 = O.vybor_kandidatov(isporcheno, dni, vybor)
    konec = int(np.searchsorted(pid, pid[i0], side="right"))  # конец периода d0 включительно
    assert (r.iloc[:konec].to_numpy() == r2.iloc[:konec].to_numpy()).all()


@pytest.mark.parametrize("seed", range(40))
def test_maska_perebor_protiv_etalona_i_porcha_budushchego(seed):
    rng = np.random.default_rng(seed)
    dni = pd.bdate_range("2019-01-01", periods=int(rng.integers(60, 200)))
    dni = dni[np.sort(rng.choice(len(dni), size=len(dni) - 5, replace=False))]
    okno, porog = int(rng.integers(1, 40)), float(rng.choice([0.0, 0.01, -0.02]))
    net = pd.DataFrame(rng.normal(0, 0.01, size=(len(dni), 3)) * (rng.random((len(dni), 3)) < 0.5), index=dni, columns=list("ABC"))
    m = O.maska_dopuska(net, dni, okno, porog)
    for i in range(len(dni)):
        for q in range(3):
            ozhid = i >= okno and net.iloc[i - okno : i, q].sum() > porog
            assert m.iloc[i, q] == ozhid
    d = int(rng.integers(0, len(dni)))
    net2 = net.copy()
    net2.iloc[d:] = rng.normal(0, 1.0, size=net2.iloc[d:].shape)
    assert (O.maska_dopuska(net2, dni, okno, porog).iloc[: d + 1].to_numpy() == m.iloc[: d + 1].to_numpy()).all()
