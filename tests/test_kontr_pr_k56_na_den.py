"""K56: `ves.na_den` {byudzhet B, predel c} — вес каждой сделки дня = min(c, B / n), n — число сделок стратегии в день D по всем бумагам после всех отборов (в том числе `zapas_do_celi`).
Известные ответы на 17 бумагах: n = 1…5 в разные дни одного прогона, оба исполнения; показатели (позиция, доход, комиссия, столбцы сделок) — прежним кодом веса, поэтому равны базе × вес дня."""
import numpy as np
import pytest

import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k56 as H

B, C = 5.0, 3.0
NA = {"na_den": {"byudzhet": B, "predel": C}}
BU = H.BUMAGI


def plan_n(vid="L", dnej=5):
    """День i (0…dnej−1) — сделки у первых i + 1 бумаг."""
    return {t: [(vid if j <= i else None) for i in range(dnej)] for j, t in enumerate(BU[:dnej])}


def ozhidaemyj(n, b=B, c=C):
    return min(c, b / n)


@pytest.mark.parametrize("e", [0, 1])
def test_ves_dnya_ravno_min_predela_i_byudzheta_na_n_pri_n_ot_1_do_5(e):
    x = H.baru(H.seriya(plan_n()), H.p_ves(NA))
    po_dnyam = {}
    for t in BU[:5]:
        for d, w in zip(H.dni_sdelok(x, e, t), H.vesa(x, e, t)):
            po_dnyam.setdefault(d, []).append(w)
    assert sorted(po_dnyam) == [0, 1, 2, 3, 4]
    for d, ws in po_dnyam.items():
        n = d + 1
        assert len(ws) == n and all(w == pytest.approx(ozhidaemyj(n), abs=1e-8) for w in ws)         # `vesa` округляет до 9 знаков
    assert [round(po_dnyam[d][0], 9) for d in range(5)] == [3.0, 2.5, round(5 / 3, 9), 1.25, 1.0]      # n = 1: предел 3 (не бюджет 5)


@pytest.mark.parametrize("e", [0, 1])
def test_pokazateli_ravny_baze_na_ves_dnya(e):
    dni = H.seriya(plan_n("W"))
    base, x = H.baru(dni, T.pravila()), H.baru(dni, H.p_ves(NA))
    for t in BU[:5]:
        sb, sx = H.stroki(base, e, t), H.stroki(x, e, t)
        w = np.array([ozhidaemyj(d + 1) for d in H.dni_sdelok(x, e, t)])
        assert len(sb) == len(sx) and sx[:, :2].tolist() == sb[:, :2].tolist()          # те же сделки: бар входа и сторона
        assert np.allclose(sx[:, 2], w * sb[:, 2], rtol=1e-12, atol=0) and np.allclose(sx[:, 3], w * sb[:, 3], rtol=1e-12, atol=0)
        assert sb[:, 2].max() > 0.01 and np.allclose(H.vesa(x, e, t), w, rtol=1e-12)
        for i in (1, 2):                                                                 # gro, kom
            assert np.allclose(x[i][e][t], _po_barnym(base[i][e][t], w, sb[:, 0]), rtol=1e-12, atol=0)


def _po_barnym(b, w, bary_vhoda):
    """Ожидание: ряд базы, умноженный на вес дня сделки (сделка занимает один день: дни бара — по номеру бара // 12)."""
    out = np.zeros_like(b)
    for ie, wk in zip(bary_vhoda.astype(int), w):
        lo = (ie // H.NB) * H.NB
        out[lo:lo + H.NB] = wk * b[lo:lo + H.NB]
    return out


@pytest.mark.parametrize("e", [0, 1])
def test_n_posle_otbora_zapas_do_celi(e):
    """Четыре бумаги дают сигнал; у двух разрыв мал (z = 1,6) и запас до цели ниже порога — сделок две, n = 2 (а не 4)."""
    o3, o16 = T49.otkr(3.0), T49.otkr(1.6)
    z3, z16 = (101.0 - o3) / 2 / o3 * 100.0, (101.0 - o16) / 2 / o16 * 100.0
    x_porog = (z3 + z16) / 2
    assert z16 < x_porog < z3
    plan = {t: [("L", 3.0 if i < 2 else 1.6)] for i, t in enumerate(BU[:4])}
    dni = H.seriya(plan)
    bez = H.baru(dni, H.p_ves({"na_den": {"byudzhet": 5.0, "predel": 5.0}}))
    s = H.baru(dni, H.p_ves({"na_den": {"byudzhet": 5.0, "predel": 5.0}}, zapas_do_celi=x_porog))
    assert [len(H.stroki(bez, e, t)) for t in BU[:4]] == [1, 1, 1, 1] and [H.vesa(bez, e, t) for t in BU[:4]] == [[1.25]] * 4
    assert [len(H.stroki(s, e, t)) for t in BU[:4]] == [1, 1, 0, 0] and [H.vesa(s, e, t) for t in BU[:2]] == [[2.5]] * 2


@pytest.mark.parametrize("e", [0, 1])
def test_dni_bez_sdelok_ne_v_schete_i_sdelki_odnoj_bumagi_n_ravno_1(e):
    x = H.baru(H.seriya({"AFLT": ["L", None, None, "L"]}), H.p_ves(NA))
    assert H.dni_sdelok(x, e, "AFLT") == [0, 3] and H.vesa(x, e, "AFLT") == [C, C]


def test_pustaya_lenta_bez_sdelok_nulevye_ryady():
    x = H.baru(H.seriya({"AFLT": [None, None]}), H.p_ves(NA))
    for e in (0, 1):
        assert all(len(H.stroki(x, e, t)) == 0 and not x[0][e][t].any() and not x[1][e][t].any() and not x[2][e][t].any() for t in BU)


def test_ves_odnoj_bumagi_po_dnyam_sovpadaet_s_nomerom_dnya_a_ne_s_bumagoj():
    x = H.baru(H.seriya(plan_n("W")), H.p_ves(NA))
    for e in (0, 1):
        assert H.vesa(x, e, "AFLT") == [C, 2.5, round(5 / 3, 9), 1.25, 1.0] and H.vesa(x, e, "ALRS") == [2.5, round(5 / 3, 9), 1.25, 1.0]
