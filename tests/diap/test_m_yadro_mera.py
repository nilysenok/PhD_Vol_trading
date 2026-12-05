"""G4 (продолжение): ядра движка против независимого numpy, портфельные показатели против l7_ocenka.ocenit, мера и планки,
реестр попыток, отказ на датах после 03.02.2026."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import l7_ocenka as O  # noqa: E402
import m_chtenie as C  # noqa: E402
import m_granicy as G  # noqa: E402
import m_otbor as M  # noqa: E402
import m_yadro as YD  # noqa: E402
import test_m_sintez as S  # noqa: E402


def _god_id(n):
    return (pd.DatetimeIndex(S.DNI[:n]).year - 2000).values.astype(np.int64)


def test_m_yadro_statistiki_okna_protiv_numpy():
    r = np.random.default_rng(3)
    n = 900
    lr = r.normal(0, 0.01, n)
    pos = r.integers(-1, 2, (6, n)).astype(np.int8)
    pos[5] = 0
    a, b, comm = 40, 700, 0.002
    st = YD.statistiki_okna(pos, lr, _god_id(n), a, b, comm)
    for u in range(6):
        net = S.chistaya(pos[u, a:b].astype(float), lr[a:b], comm)
        cum = np.cumsum(net)
        assert st[u, 0] == pytest.approx(net.mean(), abs=1e-14) and st[u, 1] == pytest.approx(net.std(ddof=1), abs=1e-12)
        assert st[u, 2] == pytest.approx(net.sum(), abs=1e-12)
        assert st[u, 3] == pytest.approx((np.maximum.accumulate(cum) - cum).max(), abs=1e-12)
        assert st[u, 4] == S.vhody(pos[u, a:b]) and st[u, 5] == (pos[u, a:b] != 0).sum()
    sh = YD.ocenki(st, b - a, "sharp")[0]
    assert sh[5] == 0.0  # плоский ряд: Шарп 0, а не NaN
    assert YD.ocenki(YD.statistiki_okna(-pos, lr, _god_id(n), a, b, 0.0), b - a, "sharp")[0][0] == pytest.approx(
        -YD.ocenki(YD.statistiki_okna(pos, lr, _god_id(n), a, b, 0.0), b - a, "sharp")[0][0])  # знак позиции → знак Шарпа


def test_m_yadro_pustaya_i_korotkaya_lenta():
    pos = np.ones((2, 50), dtype=np.int8)
    st = YD.statistiki_okna(pos, np.full(50, 0.01), _god_id(50), 10, 11, 0.001)
    assert (st == 0).all()  # окно из одного бара: нули, не деление на ноль
    st = YD.statistiki_okna(pos, np.zeros(50), _god_id(50), 0, 50, 0.001)
    assert YD.ocenki(st, 50, "sharp")[0][0] <= 0.0 and np.isfinite(st).all()


def test_m_yadro_pribylnye_gody_i_porog_60_barov():
    n = 900
    god = _god_id(n)
    lr = np.where(god == god[0], 0.01, -0.01)  # первый год в плюсе, остальные в минусе
    st = YD.statistiki_okna(np.ones((1, n), dtype=np.int8), lr, god, 0, n, 0.0)
    assert st[0, 6] == 1 and st[0, 7] == len(np.unique(god[(np.bincount(god - god[0])[god - god[0]]) >= 60]))


def test_m_granicy_portfel_protiv_ocenit():
    ceny = {t: S.ceny(40 + i) for i, t in enumerate(("AAA", "BBB", "CCC"))}
    kesh = S.kesh_iz_cen(ceny)
    rf = M.stavka_klyuchevaya()
    cfgs = [0, 3, 7, 11]
    tab, po_tk = G.pokazateli_konfigov(kesh, "S5", rf, cfgs, po_bumagam=True, razmer_porcii=3)
    for i, c in enumerate(cfgs):
        itog = G.itog_pozicij(kesh, "S5", {t: [c] for t in kesh.tikery})
        fr = M.tablica_pozicij(kesh, itog, "S5_PivotPoints", "x")
        ozhid = O.ocenit(fr, rf, "S5", O.P1_END)[2]
        for j, k in enumerate(G.KOLONKI6):
            # допуск 5e-6: таблицы позиций l7 округляют дневную доходность до 8 знаков (V41:1442), ядро — нет
            assert tab[i, j] == pytest.approx(float(ozhid[k]), abs=5e-6, rel=5e-6), (c, k)
        t0 = "AAA"  # одна бумага = портфель из одной бумаги
        fr1 = fr[fr["ticker"] == t0]
        o1 = O.ocenit(fr1, rf, "S5", O.P1_END)[2]
        assert po_tk[t0][i, 0] == pytest.approx(float(o1["sharpe_ew"]), abs=5e-6, rel=5e-6)
        assert po_tk[t0][i, 3] == pytest.approx(float(o1["sdelok_vhodov_v_god"]), abs=1e-9)


def test_m_granicy_dyry_v_kalendare_bumagi_pustaya_data_kak_nol():
    """У одной бумаги нет части дат периода (как у IRAO, LSRG…): в портфеле на этих датах вклад 0, делитель по-прежнему 3."""
    ceny = {t: S.ceny(60 + i) for i, t in enumerate(("AAA", "BBB", "CCC"))}
    ok = np.ones(len(S.DNI), dtype=bool)
    ok[np.arange(len(S.DNI)) % 37 == 5] = False  # у CCC выброшена каждая 37-я дата
    pos = {t: S.pozicii_igr(c) for t, c in ceny.items()}
    lr = {t: S.lr_iz_cen(c) for t, c in ceny.items()}
    pos["CCC"], lr["CCC"] = pos["CCC"][:, ok], lr["CCC"][ok]
    kesh = S.kesh_iz_rjadov(pos, lr, 20, S.ANAL, S.RAZMERY, dni={"CCC": S.DNI[ok]})
    rf = M.stavka_klyuchevaya()
    tab = G.pokazateli_konfigov(kesh, "S5", rf, [2, 9])
    for i, c in enumerate([2, 9]):
        fr = M.tablica_pozicij(kesh, G.itog_pozicij(kesh, "S5", {t: [c] for t in kesh.tikery}), "S5_PivotPoints", "x")
        ozhid = O.ocenit(fr, rf, "S5", O.P1_END)[2]
        for j, k in enumerate(G.KOLONKI6[:3]):
            assert tab[i, j] == pytest.approx(float(ozhid[k]), abs=5e-6, rel=5e-6), (c, k)


CELI = {"S5":[1.28, 1.8, 1.1, 0.74, -1.9, 57.8], "S6": [2.06, 3.7, 3.1, 2.0, -4.7, 61.4]}


def test_m_mera_cel_ravna_nulyu_i_planka_P5():
    otkl, m, pl = M.mera(CELI, CELI)
    assert m == 0.0 and pl == "П5" and len(otkl) == 12


@pytest.mark.parametrize("sdvig,planka", [(0.04, "П5"), (0.09, "П10"), (0.19, "П20"), (0.45, "П50")])
def test_m_mera_planki_po_poryadku(sdvig, planka):
    z = {s: list(v) for s, v in CELI.items()}
    z["S6"][3] = CELI["S6"][3] * (1 + sdvig)
    otkl, m, pl = M.mera(z, CELI)
    assert m == pytest.approx(sdvig) and pl == planka and max(otkl) == m


def test_m_mera_perepytannyj_znak_i_sharp_nizhe_nulya():
    z = {s: list(v) for s, v in CELI.items()}
    z["S5"][4] = 1.9  # просадка с обратным знаком: отклонение |1,9 − (−1,9)| / 1,9 = 200 %
    otkl, m, pl = M.mera(z, CELI)
    assert m == pytest.approx(2.0) and pl == "П0"
    z["S6"][0] = -0.1
    assert M.mera(z, CELI)[2] == "нет"  # Шарп S6 ниже нуля: ни одной планки
    z["S6"][0] = 0.0
    assert M.mera(z, CELI)[2] == "нет"  # ровно ноль — не «выше нуля»


def test_m_celi_v_faile_ravny_zapisi_vladelca():
    assert M.prochitat_celi() == CELI


def test_m_reestr_dopolnyaet_ne_dubliruet_i_pomechaet_chestnost(tmp_path):
    put = tmp_path / "reestr.csv"
    z = {s: list(v) for s, v in CELI.items()}
    otkl, m, pl = M.mera(z, CELI)
    v1, v2 = M.normirovat({}), M.normirovat({"nechestnoe_okno": True})
    assert M.zapisat_reestr(v1, z, otkl, m, pl, 3, put) == (True, 1)
    assert M.zapisat_reestr(v1, z, otkl, m, pl, 3, put) == (False, 1)  # тот же вариант — без дубля
    assert M.zapisat_reestr(v2, z, otkl, m, pl, 3, put) == (True, 2)
    f = pd.read_csv(put)
    assert list(f["chestnyj"]) == ["да", "нет"] and list(f["krug"]) == [3, 3] and f["hash"].nunique() == 2
    # смена формата реестра (M2, M3): прежнее ожидание 3 + 12 + 12 + 4 = 31 столбец; M2 — 32 (справа strategiya); M3 — 33
    # (справа ещё klyuch_vhodov — правило Д5)
    assert f.shape[1] == 3 + 12 + 12 + 4 + 2 and list(f.columns)[-2:] == ["strategiya", "klyuch_vhodov"]
    assert M.hash_opisaniya(v1) == M.hash_opisaniya(M.normirovat(dict(v1)))


def test_m_otkaz_dat_posle_03_02_2026():
    c = S.ceny(5)
    lr = S.lr_iz_cen(c)
    ryad = np.vstack([np.append(S.DNI.astype(np.int64), S.DNI[-1].astype(np.int64) + 1).astype(float),
                      np.append(c, c[-1]), np.append(lr, 0.0)])
    with pytest.raises(C.OtkazDat):
        C.Kesh(poz={}, ryady={"AAA": ryad}, razmery={"S5": (1, 1, 1)})
    import l7_raschet as R
    d = pd.DataFrame({"date": pd.to_datetime(["2026-02-03", "2026-02-04"])})
    with pytest.raises(Exception):
        R.proverit_daty(d, "цены")
