"""G4: движок отбора M1 по известному ответу на синтетическом кэше — каждое значение полей варианта."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_otbor as M  # noqa: E402
import test_m_sintez as S  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

TIKERY = ("AAA", "BBB")


@pytest.fixture(scope="module")
def kesh():
    return S.kesh_iz_cen({t: S.ceny(10 + i) for i, t in enumerate(TIKERY)})


def _vybor_dvizhka(kesh, v, t, k):
    """Конфигурации, выбранные движком на k-й дате переотбора (через карту отбора)."""
    karta = []
    M.pozicii_strategii(kesh, "S5", M.normirovat(v), karta=karta)
    return [c for (s, tt, d, c) in karta if tt == t][k]


def _etalon_vybor(kesh, t, k, v, iT=None):
    v = M.normirovat(v)
    Ts = M.daty_pereotbora(v)
    iT = data_v_indeks(kesh.daty(t), Ts[k])
    a = M.okno_otbora(kesh.daty(t), Ts[k], v, None, kesh.warmup)[0]
    return S.otbor_etalon(kesh, t, iT, v, a), v


@pytest.mark.parametrize("kr", ["sharp", "dohodnost", "dohodnost_k_prosadke", "dolya_pribylnyh_let"])
@pytest.mark.parametrize("comm", [0.0005, 0.0040])
def test_m_kriterij_i_komissiya(kesh, kr, comm):
    v = {"kriterij": kr, "komissiya_otbora": comm, "ansambl": 5}
    for k in (0, 2):
        sc, nv = _etalon_vybor(kesh, "AAA", k, v)
        assert _vybor_dvizhka(kesh, v, "AAA", k) == S.top_etalon(sc, 5, lambda x: True)


@pytest.mark.parametrize("K", [1, 5, 10, 20])
def test_m_ansambl_chislo_i_golos(kesh, K):
    v = {"ansambl": K}
    sc, nv = _etalon_vybor(kesh, "BBB", 1, v)
    vyb = _vybor_dvizhka(kesh, v, "BBB", 1)
    assert vyb == S.top_etalon(sc, K, lambda x: True) and len(vyb) == min(K, 12)
    it = M.pozicii_strategii(kesh, "S5", M.normirovat(v), tikery=["BBB"])["BBB"]
    pos, index = kesh.poz("S5", "BBB")
    Ts = M.daty_pereotbora(nv)
    i0, i1 = (data_v_indeks(kesh.daty("BBB"), Ts[1]), data_v_indeks(kesh.daty("BBB"), Ts[2]))
    P = np.array([pos[index[c]][i0:i1] for c in vyb], dtype=float)
    ozhid = (np.abs(P).mean(axis=0) > 0.5) * np.sign(P.sum(axis=0))
    assert np.array_equal(it[1][i0 - it[0]:i1 - it[0]], ozhid)


def _ruchnoj_kesh():
    """Строки: P = sign(lr) (идеал), H = идеал по чётным барам, Z = 0, N = −идеал."""
    n = len(S.DNI)
    t = np.arange(n)
    lr = 0.01 * (1.5 + np.sin(t)) * np.where(t % 3 == 0, -1.0, 1.0)
    P = np.sign(lr).astype(np.int8)
    H = np.where(t % 2 == 0, P, 0).astype(np.int8)
    rows = np.array([P, H, np.zeros(n, np.int8), -P])
    return S.kesh_iz_rjadov({"AAA": rows}, {"AAA": lr}), rows


def test_m_izvestnyj_otvet_ruchnoj_kesh():
    k, rows = _ruchnoj_kesh()
    pos = lambda K: M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": K}), tikery=["AAA"])["AAA"]
    i0, p1 = pos(1)
    assert np.array_equal(p1, rows[0][i0:])  # лучшая по Шарпу — идеальная
    i0, p5 = pos(5)  # все четыре строки: P и −P взаимно гасятся, на чётных барах большинство (3 из 4) за H, на нечётных 2 из 4 — не больше половины
    assert np.array_equal(p5, rows[1][i0:])
    for kr in ("dohodnost", "dohodnost_k_prosadke", "dolya_pribylnyh_let"):
        v = M.normirovat({"ansambl": 1, "kriterij": kr})
        assert np.array_equal(M.pozicii_strategii(k, "S5", v, tikery=["AAA"])["AAA"][1], rows[0][i0:])


def test_m_min_sdelok_isklyuchaet_malosdelochnye():
    n = len(S.DNI)
    lr = 0.01 * (1.5 + np.sin(np.arange(n)))
    redk = np.zeros(n, np.int8)
    redk[400:900] = 1  # одна сделка, прибыльная
    chasto = np.where(np.arange(n) % 2 == 0, -1, 0).astype(np.int8)  # сотни сделок, убыточных
    k = S.kesh_iz_rjadov({"AAA": np.array([redk, chasto])}, {"AAA": lr})
    karta0, karta1 = [], []
    M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": 1}), karta=karta0)
    M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": 1, "min_sdelok": 5}), karta=karta1)
    assert karta0[-1][3] == [0] and karta1[-1][3] == [1]  # с порогом остаётся только строка с ≥ 5 входами
    karta2 = []
    M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": 1, "min_sdelok": 10 ** 6}), karta=karta2)
    assert all(x[3] == [] for x in karta2)  # порог выше всех: бумага без позиций


def test_m_sostav_tolko_pribylnye():
    n = len(S.DNI)
    lr = np.where(np.arange(n) % 2 == 0, -0.01, 0.003)
    plohoj = np.where(np.arange(n) % 2 == 0, 1, 0).astype(np.int8)  # лучшая из доступных, но убыточная на окне
    k = S.kesh_iz_rjadov({"AAA": np.array([plohoj])}, {"AAA": lr})
    c = {"komissiya_otbora": 0.0005}
    vse = M.pozicii_strategii(k, "S5", M.normirovat({**c, "sostav": "vse"}), tikery=["AAA"])["AAA"][1]
    pr = M.pozicii_strategii(k, "S5", M.normirovat({**c, "sostav": "tolko_pribylnye_na_okne"}), tikery=["AAA"])["AAA"][1]
    assert np.abs(vse).sum() > 0 and np.abs(pr).sum() == 0
    ok = np.where(np.arange(n) % 2 == 0, 0, 1).astype(np.int8)  # прибыльная: берёт только +0,003
    k2 = S.kesh_iz_rjadov({"AAA": np.array([ok])}, {"AAA": lr})
    p2 = M.pozicii_strategii(k2, "S5", M.normirovat({**c, "sostav": "tolko_pribylnye_na_okne"}), tikery=["AAA"])["AAA"][1]
    assert np.abs(p2).sum() > 0


def test_m_ob_ekt_obshchie_i_po_bumage():
    n = len(S.DNI)
    t = np.arange(n)
    lr_a = 0.01 * (1.5 + np.sin(t)) * np.where(t % 3 == 0, -1.0, 1.0)
    lr_b = -lr_a
    sa = np.sign(lr_a).astype(np.int8)
    # строки: 0 — идеал для A и антиидеал для B; 1 — наоборот; 2 — слабая, но для обеих неплохая
    sl = np.where(t % 5 == 0, sa, 0).astype(np.int8)
    nul = np.zeros(n, np.int8)
    k = S.kesh_iz_rjadov({"AAA": np.array([sa, -sa, sl, nul]), "BBB": np.array([sa, -sa, -sl, nul])},
                         {"AAA": lr_a, "BBB": lr_b})
    ks, ko = [], []
    M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": 1}), karta=ks)
    M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": 1, "ob_ekt": "obshchie"}), karta=ko)
    po = {tt: c for (s, tt, d, c) in ks if d == ks[0][2]}
    assert po["AAA"] == [0] and po["BBB"] == [0 + 1] and po["BBB"] != po["AAA"]
    ob = {tt: c for (s, tt, d, c) in ko if d == ko[0][2]}
    assert ob["AAA"] == ob["BBB"] == [2]  # одни параметры на все бумаги; средний ранг 2,0 против 2,5 и 3,0
    sc = S.srednij_rang(k, ["AAA", "BBB"], data_v_indeks(k.daty("AAA"), M.daty_pereotbora(M.normirovat({}))[0]),
                        M.normirovat({"ansambl": 1}))
    assert ob["AAA"] == [int(np.argmin(sc))]  # эталон: лучший средний ранг


@pytest.mark.parametrize("per,chislo", [("god", 5), ("polgoda", 9), ("kvartal", 17)])
def test_m_pereotbor_daty_i_otrezki(kesh, per, chislo):
    v = M.normirovat({"pereotbor": per})
    Ts = M.daty_pereotbora(v)
    assert len(Ts) == chislo and Ts[0] == pd.Timestamp("2022-01-01") and Ts[-1] == pd.Timestamp("2026-01-01")
    it = M.pozicii_strategii(kesh, "S5", v, tikery=["AAA"])["AAA"]
    assert it[0] == data_v_indeks(kesh.daty("AAA"), "2022-01-01") and len(it[1]) == len(kesh.daty("AAA")) - it[0]
    vf = M.normirovat({"okno": "fiks_do_2021", "pereotbor": per})
    assert [str(d.date()) for d in M.daty_pereotbora(vf)] == ["2022-01-01"]


def test_m_okna_poslednie_n_let_i_rasshir(kesh):
    d = kesh.daty("AAA")
    T = pd.Timestamp("2024-01-01")
    for okno, let in (("poslednie_2_let", 2), ("poslednie_3_let", 3), ("poslednie_5_let", 5)):
        a, b = M.okno_otbora(d, T, M.normirovat({"okno": okno}), None, 20)
        assert a == data_v_indeks(d, T - pd.DateOffset(years=let)) and b == data_v_indeks(d, T) - 1
    a, b = M.okno_otbora(d, T, M.normirovat({}), None, 20)
    assert a == 20 and b == data_v_indeks(d, T) - 1


def test_m_setka_uzkaya_ogranichivaet_vybor(kesh):
    v = {"setka": "uzkaya", "setka_uslovie": {"sig.L": [20], "rm.napr": [1]}, "ansambl": 20}
    karta = []
    M.pozicii_strategii(kesh, "S5", M.normirovat(v), karta=karta)
    ok = {c for c in range(12) if kesh.opisat_konfig("S5", c)["sig"]["L"] == 20 and kesh.opisat_konfig("S5", c)["rm"]["napr"] == 1}
    assert all(set(x[3]) <= ok and len(x[3]) == len(ok) for x in karta)
    with pytest.raises(ValueError):
        M.normirovat({"setka": "uzkaya"})
    with pytest.raises(ValueError):
        M.normirovat({"kriterij": "vydumka"})
    with pytest.raises(ValueError):
        M.normirovat({"neizvestnoe": 1})
