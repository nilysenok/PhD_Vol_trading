"""K57: `ves.po_sigme` {okno, znak, predel c} — множитель сделки min(c, m / σ_i) (`obratno`) либо min(c, σ_i / m) (`pryamo`); σ_i — как у `sila = z` по `okno` дням до D (день D не входит),
m — медиана σ по всем бумагам состава с определённой σ в день D, включая саму. Известные ответы считаются независимо (`kontr_pr_k57.sigma_ruchnaya`, `mnozhitel_ruchnoj`: циклы и сортировка)."""
import math

import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T51
import kontr_pr_k57 as H
import kontr_pr_k56 as H56

B = H.BUMAGI
# σ растёт с номером бумаги: i < 8 — малая, i = 8 — медианная (её σ — медиана всех 17), i > 8 — большая
AMP = {t: (0.004 + 0.001 * i if i < 8 else 0.02 if i == 8 else 0.05 + 0.005 * i) for i, t in enumerate(B)}


def sigmy(plan, amp, k):
    """σ всех бумаг на день k плана (закрытия: история и открытия дней 0…k−1 по независимому пересчёту)."""
    out = []
    for t in B:
        cl = H.istoriya(amp.get(t, 0.01))
        for i in range(k):
            sp = (plan.get(t) or [None] * (k + 1))[i]
            if sp is not None:
                z = 3.0 if isinstance(sp, str) else sp[1]
                cl.append(cl[-1] * math.exp(-z * H56.sig20(cl)))
            else:
                cl.append(cl[-1])
        out.append(H.sigma_ruchnaya(cl, H.OKNO) if len(set(cl[-H.OKNO - 1:])) > 1 else None)
    return out


def ozhidaemye(plan, amp, znak, predel, tiker, k):
    """Множитель сделки бумаги tiker в день k: m — по сортировке σ бумаг с определённой σ (включая саму)."""
    s = sigmy(plan, amp, k)
    opr = [x for x in s if x is not None]
    return H.mnozhitel_ruchnoj(opr, opr.index(s[B.index(tiker)]), znak, predel)


def p_(znak="obratno", c=1.3, okno=20, mnozhitel=1.0, **kw):
    return H.p_ves({"mnozhitel": mnozhitel, "po_sigme": {"okno": okno, "znak": znak, "predel": c}}, **kw)


def vesa_dnya(x, e, tikery, k=0):
    return [round(H56.vesa(x, e, t)[k], 9) for t in tikery]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("znak,c", [("obratno", 1.3), ("obratno", 3.0), ("pryamo", 1.3), ("pryamo", 3.0), ("obratno", 0.8)])
def test_izvestnyj_otvet_tri_bumagi_odin_den(znak, c, e):
    """Малая σ (i = 0), медианная (i = 8, множитель 1), большая (i = 16): множители совпадают с независимым пересчётом; предел c действует."""
    tik = [B[0], B[8], B[16]]
    plan = {t: ["L"] for t in tik}
    x = H56.baru(H.seriya(plan, AMP), p_(znak, c))
    ozh = [round(ozhidaemye(plan, AMP, znak, c, t, 0), 9) for t in tik]
    assert vesa_dnya(x, e, tik) == ozh
    if (znak, c) == ("obratno", 3.0):
        assert ozh[1] == 1.0 and 1.0 < ozh[0] <= 3.0 and ozh[2] < 1.0       # малая σ — вес больше, большая — меньше
    if (znak, c) == ("pryamo", 1.3):
        assert ozh[1] == 1.0 and ozh[0] < 1.0 and ozh[2] == 1.3             # предел действует: σ_16 / m больше 1,3


def test_predel_deistvuet_i_znak_menyaet_storonu():
    tik = [B[0], B[16]]
    plan = {t: ["L"] for t in tik}
    ob = [ozhidaemye(plan, AMP, "obratno", 1.3, t, 0) for t in tik]
    pr = [ozhidaemye(plan, AMP, "pryamo", 1.3, t, 0) for t in tik]
    assert ob[0] == 1.3 and ob[1] < 1.0 and pr[0] < 1.0 and pr[1] == 1.3


@pytest.mark.parametrize("e", [0, 1])
def test_nesk_dnej_sigma_po_dnyam_do_D(e):
    """Три дня подряд у трёх бумаг: σ каждый день считается по закрытиям дней до D (открытия сделок прошлых дней входят)."""
    tik = [B[0], B[8], B[16]]
    plan = {t: ["L", "L", "L"] for t in tik}
    x = H56.baru(H.seriya(plan, AMP), p_("obratno", 3.0))
    for k in range(3):
        assert vesa_dnya(x, e, tik, k) == [round(ozhidaemye(plan, AMP, "obratno", 3.0, t, k), 9) for t in tik]


def test_mediana_po_bumagam_s_opredelennoj_sigme():
    """У бумаги B[16] плоская история (σ не определена): она не входит в медиану (16 значений: среднее двух средних), сама сделки не даёт."""
    amp = {**AMP, B[16]: 0.0}
    tik = [B[0], B[8]]
    plan = {t: ["L"] for t in tik}
    x = H56.baru(H.seriya(plan, amp), p_("obratno", 3.0))
    assert vesa_dnya(x, 0, tik) == [round(ozhidaemye(plan, amp, "obratno", 3.0, t, 0), 9) for t in tik]
    assert ozhidaemye(plan, amp, "obratno", 3.0, B[8], 0) != 1.0                  # медиана 16 значений — между σ_7 и σ_9 (не σ_8)


def test_mnozhitel_ravnyj_nol_signalov_i_pustaya_lenta():
    x = H56.baru(H.seriya({B[0]: [None, None]}, AMP), p_())
    assert all(len(H56.stroki(x, e, t)) == 0 for e in (0, 1) for t in B)


@pytest.mark.parametrize("e", [0, 1])
def test_ves_mnozhitel_primenyaetsya_poverh_v_obshchem_schete(e):
    """`ves.mnozhitel` умножает позицию и комиссию поверх множителя по σ (общий счёт `barnye_ryady`): позиция в день входа = mnozhitel · множитель."""
    import pandas as pd
    import kontr_pr_k51 as T
    from moex_volatility.kontr.pravila import pokazateli_schet as ps
    per = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
    tik = [B[0], B[16]]
    plan = {t: ["L"] for t in tik}
    dni = H.seriya(plan, AMP)
    x1 = ps.barnye_ryady(T.istochnik(dni), "S1", p_("obratno", 1.3, mnozhitel=1.0), (e,), per, B, K.COMM, False, 0, per.nachalo)
    x2 = ps.barnye_ryady(T.istochnik(dni), "S1", p_("obratno", 1.3, mnozhitel=2.5, maks_signalov=5), (e,), per, B, K.COMM, False, 0, per.nachalo)
    for t in tik:
        i = H.D0 * H.NB + 3
        assert x2[0][e][t][i] == pytest.approx(2.5 * x1[0][e][t][i], rel=1e-12) and abs(x1[0][e][t][i]) > 0


@pytest.mark.parametrize("e", [0, 1])
def test_posle_ishod_dnya_po_sdelkam_s_mnozhitelem(e):
    """Исход дня у `posle` — сумма результатов сделок с их множителями по σ. День 0: X (малая σ, множитель 8 — предел) убыточна, Y (большая σ, множитель < 1) прибыльна: сумма без множителей > 0,
    с множителями < 0 → день убыточный, вес дня 1 = koef · множитель (mutant «исход без множителей» даёт вес без koef)."""
    X, Y = B[0], B[1]
    amp = {X: 0.0005, Y: 0.05}                                                             # остальные 15 бумаг — 0,01: медианная σ
    plan = {X: ["L", "L"], Y: ["W", "L"]}
    ves = {"mnozhitel": 1.0, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 8.0}, "posle": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}}
    x = H56.baru(H.seriya(plan, amp), H.p_ves(ves, maks_signalov=2), comm=0.005)             # комиссия 0,5 %: убыток X (−2 · комиссия) с множителем 8 перевешивает прибыль Y
    m0 = [ozhidaemye(plan, amp, "obratno", 8.0, t, 0) for t in (X, Y)]
    assert m0[0] == 8.0 and m0[1] < 0.6                                                    # предел действует на X; множитель Y < 1
    ish0 = sum(float(r[2] - r[3]) for t in (X, Y) for r in H56.stroki(x, e, t)[:1])
    base = H56.baru(H.seriya(plan, amp), T51.pravila(maks_signalov=2), comm=0.005)
    r_ed = [float(H56.stroki(base, e, t)[0, 2] - H56.stroki(base, e, t)[0, 3]) for t in (X, Y)]
    assert sum(r_ed) > 0 and ish0 < 0                                                      # без множителей день прибыльный, с множителями — убыточный
    w1 = [float(H56.stroki(x, e, t)[1, 3]) / (2 * 0.005) for t in (X, Y)]                  # вес — по комиссии сделки (комиссия 0,005)
    assert [round(w, 9) for w in w1] == [round(0.5 * ozhidaemye(plan, amp, "obratno", 8.0, t, 1), 9) for t in (X, Y)]
