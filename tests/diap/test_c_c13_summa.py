"""Ц18б: сумма портфеля (ДОП6 раздел 2): `slozhit` на ручных позициях двух-трёх участников на 6 барах, `schitat` с подставным `odin`.
Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию): вес участника не применён; сделка портфеля — серия суммарной позиции;
`razmer` применён дважды."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_portfel as P  # noqa: E402
import c_variant as V  # noqa: E402

KOL = ["ticker", "vhod", "vyhod", "storona", "ves", "cena_vhoda", "cena_vyhoda", "barov", "rezultat", "prichina"]
KOMISSIYA = 0.0005


def _sdelki(stroki):
    """(ticker, vhod, vyhod, ves, rezultat) → журнал со столбцами раздела 2.3."""
    return pd.DataFrame([[t, pd.Timestamp(a), pd.Timestamp(b), "long", w, 100.0, 101.0, 2, r, "vremya"] for t, a, b, w, r in stroki], columns=KOL).astype(
        {"ves": "float64", "rezultat": "float64", "barov": "int64"})


PUSTO = _sdelki([]).iloc[0:0]


def _poz(*xs):
    return np.array(xs, dtype=float)


def _dve(razmer_ne_ispolzuetsya=None):
    p1, p2 = {"A": _poz(0, 1, 1, 0, 0, 0)}, {"A": _poz(0, 0, 0, 1, 1, 0)}
    s1 = _sdelki([("A", "2022-01-03 10:00", "2022-01-03 12:00", 1.0, 0.02)])
    s2 = _sdelki([("A", "2022-01-03 13:00", "2022-01-03 15:00", 1.0, -0.01), ("A", "2022-01-04 10:00", "2022-01-04 11:00", 0.5, 0.03)])
    return [(p1, s1, None, "h1"), (p2, s2, "tabl", "h2")]


# ---------- позиции ----------
def test_pozicii_srednyaya_s_razmerom():
    poz, _, _ = P.slozhit(_dve(), 0.5)
    assert np.allclose(poz["A"], 0.5 * _poz(0, 0.5, 0.5, 0.5, 0.5, 0))


def test_pozicii_razmer_1():
    poz, _, _ = P.slozhit(_dve(), 1.0)
    assert np.allclose(poz["A"], _poz(0, 0.5, 0.5, 0.5, 0.5, 0))


def test_pozicii_tri_uchastnika_dolya_tret_i_dve_bumagi():
    a = [{"X": _poz(1, 1, 0, 0, 0, 0), "Y": _poz(0, 0, 0, 0, 0, 0)}, {"X": _poz(0, 1, 1, 0, 0, 0), "Y": _poz(0, 0, 2, 2, 0, 0)},
         {"X": _poz(0, 0, 1, 1, 0, 0), "Y": _poz(1, 1, 1, 1, 1, 1)}]
    poz, _, sl = P.slozhit([(p, PUSTO, None, f"h{i}") for i, p in enumerate(a)], 1.0)
    assert np.allclose(poz["X"], _poz(1, 2, 2, 1, 0, 0) / 3) and np.allclose(poz["Y"], _poz(1, 1, 3, 3, 1, 1) / 3)
    assert [c["dolya"] for c in sl["portfel"]] == [pytest.approx(1 / 3)] * 3


def test_odin_uchastnik_dolya_1_ravno_odinochnomu():
    p = {"A": _poz(0, 0.3, 0.3, 0, 0.1, 0)}
    s = _sdelki([("A", "2022-01-03 10:00", "2022-01-03 12:00", 0.3, 0.02)])
    poz, sd, sl = P.slozhit([(p, s, None, "h")], 1.0)
    assert np.array_equal(poz["A"], p["A"]) and sd.equals(s) and sl["vzaimozachet"] == 0.0


def test_raznye_nabory_bumag_otkaz():
    with pytest.raises(V.OtkazVarianta):
        P.slozhit([({"A": _poz(0, 1)}, PUSTO, None, "a"), ({"B": _poz(0, 1)}, PUSTO, None, "b")], 1.0)
    with pytest.raises(V.OtkazVarianta):
        P.slozhit([], 1.0)


# ---------- журнал ----------
def test_zhurnal_stroki_uchastnikov_s_vesom_i_rezultatom_na_razmer_k():
    _, sd, _ = P.slozhit(_dve(), 0.5)
    assert len(sd) == 3  # Σ сделок участников; слитная серия суммарной позиции — одна, сделкой не считается
    k = 0.5 / 2
    assert sorted(sd["ves"]) == pytest.approx(sorted([1.0 * k, 1.0 * k, 0.5 * k]))
    assert sorted(sd["rezultat"]) == pytest.approx(sorted([0.02 * k, -0.01 * k, 0.03 * k]))
    assert list(sd.columns) == KOL and "uchastnik" not in sd.columns


def test_zhurnal_poryadok_po_vhodu_i_ticker_ustojchivo():
    _, sd, _ = P.slozhit(_dve(), 1.0)
    assert list(pd.to_datetime(sd["vhod"])) == sorted(pd.to_datetime(sd["vhod"]))
    s = _sdelki([("B", "2022-01-03 10:00", "2022-01-03 11:00", 1.0, 0.1), ("A", "2022-01-03 10:00", "2022-01-03 11:00", 1.0, 0.2)])
    _, sd, _ = P.slozhit([({"A": _poz(0, 1), "B": _poz(0, 1)}, s, None, "a"), ({"A": _poz(0, 1), "B": _poz(0, 1)}, PUSTO, None, "b")], 1.0)
    assert list(sd["ticker"]) == ["A", "B"]


def test_zhurnal_ishodnye_sdelki_ne_izmeneny():
    chasti = _dve()
    do = [c[1].copy() for c in chasti]
    P.slozhit(chasti, 0.5)
    assert all(a.equals(b) for a, (_, b, _, _) in zip(do, chasti))


def test_zhurnal_pustoj_u_vseh_sohranyaet_stolbcy():
    _, sd, _ = P.slozhit([({"A": _poz(0, 1)}, PUSTO, None, "a"), ({"A": _poz(0, 1)}, PUSTO, None, "b")], 1.0)
    assert len(sd) == 0 and list(sd.columns) == KOL


# ---------- взаимозачёт ----------
def test_vzaimozachet_vyhod_odnogo_vhod_drugogo_na_odnom_bare():
    _, _, sl = P.slozhit(_dve(), 1.0)
    # Σ|Δ(poz_k/2)| = 0,5+0,5+0,5+0,5 = 2,0; |Δ суммы| = 0,5+0,5 = 1,0 (на баре 3 выход и вход гасятся)
    assert sl["vzaimozachet"] == pytest.approx(KOMISSIYA * 1.0, abs=1e-15)
    _, _, sl = P.slozhit(_dve(), 0.5)
    assert sl["vzaimozachet"] == pytest.approx(KOMISSIYA * 0.5, abs=1e-15)


def test_vzaimozachet_nol_bez_vstrechnyh_izmenenij():
    a = [{"A": _poz(0, 1, 1, 0, 0, 0)}, {"A": _poz(0, 1, 1, 0, 0, 0)}]
    _, _, sl = P.slozhit([(p, PUSTO, None, f"h{i}") for i, p in enumerate(a)], 1.0)
    assert sl["vzaimozachet"] == pytest.approx(0.0, abs=1e-15)
    b = [{"A": _poz(0, 1, 1, 0, 0, 0)}, {"A": _poz(0, 0, 1, 1, 0, 0)}]  # выход и вход на разных барах — зачёта нет
    _, _, sl = P.slozhit([(p, PUSTO, None, f"h{i}") for i, p in enumerate(b)], 1.0)
    assert sl["vzaimozachet"] == pytest.approx(0.0, abs=1e-15)


def test_vzaimozachet_summiruetsya_po_bumagam_i_neotricatelen():
    a = [{"A": _poz(0, 1, 0, 0), "B": _poz(1, 0, 0, 1)}, {"A": _poz(0, 0, 1, 0), "B": _poz(0, 1, 1, 0)}]
    _, _, sl = P.slozhit([(p, PUSTO, None, f"h{i}") for i, p in enumerate(a)], 1.0)
    # A: участники 1,0 + 1,0, сумма [0,.5,.5,0] → 1,0, V_A = 1,0; B: [1,0,0,1]/2 → 1,5 и [0,1,1,0]/2 → 1,0, сумма [.5,.5,.5,.5] → 0,5, V_B = 2,0
    assert sl["vzaimozachet"] == pytest.approx(KOMISSIYA * 3.0, abs=1e-15)


def test_sluzhebnoe_portfel_hashi_doli_sdelki_tablica():
    _, _, sl = P.slozhit(_dve(), 1.0)
    assert [(c["hash"], c["dolya"], c["sdelok"], c["otbor_bumag"]) for c in sl["portfel"]] == [("h1", 0.5, 1, None), ("h2", 0.5, 2, "tabl")]


# ---------- schitat с подставным odin ----------
def _op(**p):
    return {"strategiya": "S5", "storony": "long", **p}


def test_schitat_zovet_odin_po_uchastniku_s_razmerom_1_i_skladyvaet():
    op = _op(razmer=0.5, portfel=[{"filtr_obem": 2.0}, {"filtr_obem": 3.0}])
    vyzovy = []
    poz = {2.0: {"A": _poz(0, 1, 1, 0)}, 3.0: {"A": _poz(0, 0, 1, 1)}}

    def odin(rynok, ok):
        vyzovy.append((rynok, ok["razmer"], ok["filtr_obem"], "portfel" in ok))
        return poz[ok["filtr_obem"]], PUSTO, None

    res, sd, sl = P.schitat("RYNOK", V.normalizovat(op), odin)
    assert sorted(v[1:] for v in vyzovy) == [(1.0, 2.0, False), (1.0, 3.0, False)] and all(v[0] == "RYNOK" for v in vyzovy)
    assert np.allclose(res["A"], 0.5 * _poz(0, 0.5, 1, 0.5)) and len(sd) == 0
    assert [c["hash"] for c in sl["portfel"]] == [P.hash_kanona(u) for u in P.uchastniki(op)]
    assert sl["vynuzhdennyh_perenosov"] == 0


def test_schitat_vynuzhdennye_perenosy_po_uchastnikam():
    op = _op(rezhim="proboj", perenos=True, derzhat_dnej=1, vremya_vyhoda="10:00", portfel=[{"filtr_obem": 2.0}, {"filtr_obem": 3.0}])
    s = _sdelki([("A", "2022-01-03 15:00", "2022-01-04 09:00", 1.0, 0.0)])
    s["prichina"] = "vremya"
    _, _, sl = P.schitat(None, V.normalizovat(op), lambda r, ok: ({"A": _poz(0, 1)}, s if ok["filtr_obem"] == 2.0 else PUSTO, None))
    assert sl["vynuzhdennyh_perenosov"] == 1


def test_schitat_bez_portfelya_otkaz():
    with pytest.raises(V.OtkazVarianta):
        P.schitat(None, V.normalizovat(_op()), lambda r, ok: ({}, PUSTO, None))
