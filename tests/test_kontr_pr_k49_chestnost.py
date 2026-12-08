"""K49, честность: порча баров после момента решения и будущих дней не меняет отбор и размер. `ves.po_sile` — размер известен на открытии дня D (σ — 20 дней до D); `uderzhanie_dnej` — вход и цена входа
не зависят от баров удержания; `vtoroj_den` — решение о сделке D+1 принимается по данным дня D целиком, вход — по первому бару D+1 (баров D+1 после первого это не меняет). Контроли: порча
момента решения / истории — результат меняется. Порча — случайные бары (`T48.sluchajnyj_bar`) начиная с бара f + 2 дня D (f + 1 — второй бар, вход при «следующем баре») и во всех следующих днях."""
import copy

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T


def isportit(dd, k, bar, seed):
    """Копия дней dd: в дне k — бары с номера bar, во всех следующих днях — все бары случайные (100 ± до 30 %)."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(dd)
    for j in range(k, len(dd)):
        for i in range(bar if j == k else 0, 12):
            out[j][i] = T48.sluchajnyj_bar(rng, 100.0 * rng.uniform(0.7, 1.3))
    return out


def pervaya(dd, p, e):
    """Первая сделка: (бар входа, цена входа, сторона, размер или None)."""
    x = T.sd(T.ist(dd), p, e)
    t = x[0]
    return (int(t[0]), float(t[1]), int(t[4]), float(t[5]) if len(t) > 5 else None)


SC = {
    "po_sile_maks_dlinnaya": (lambda: T.dni20(1.95, -1, T.pl(T.otkr(1.95)), T.pl(T.otkr(1.95))), T.pravila(pr_kw={"ves": {"po_sile": {"maks": 1.5}}}, okno=20), 24),
    "po_sile_stupen_korotkaya": (lambda: T.dni20(3.2, +1, T.pl(T.otkr(3.2, 1)), T.pl(T.otkr(3.2, 1))), T.pravila(pr_kw={"ves": {"po_sile": {"stupen": {"ot": 3.0, "mnozhitel": 2.0}}}}, okno=20), 24),
    "uderzhanie_1": (lambda: T.dni(T.pl(97.0), T.pl(97.0)), T.pravila(uderzhanie_dnej=1), 6),
    "uderzhanie_2": (lambda: T.dni(T.pl(97.0), T.pl(97.0)), T.pravila(uderzhanie_dnej=2), 6),
    "vtoroj_den_blok": (lambda: T.dni(T.pl(97.0), T.pl(97.0)), T.pravila(vtoroj_den="dobavit"), 6),
}


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(SC))
def test_porcha_posle_momenta_resheniya_ne_menyaet_otbor_i_razmer(imya, e, seed):
    dd, p, k = SC[imya][0](), SC[imya][1], SC[imya][2]
    assert pervaya(isportit(dd, k, e + 2, seed), p, e) == pervaya(dd, p, e)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
def test_vtoroj_den_reshenie_po_dannym_dnya_d_vhod_po_pervomu_baru_d1(e, seed):
    """Порча баров D+1 после первого (после второго при e = 1) и дней после D+1 не меняет сделку второго дня (бар и цена входа, сторона)."""
    dd = T.dni(T.pl(97.0), T.pl(97.0))
    p = T.pravila(vtoroj_den="tolko")
    ref = T.sd(T.ist(dd), p, e)
    bad = T.sd(T.ist(isportit(dd, 7, e + 2, seed)), p, e)
    assert ref and bad and (bad[0][0], bad[0][1], bad[0][4]) == (ref[0][0], ref[0][1], ref[0][4]) == (84 + e, 97.0, 1)


@pytest.mark.parametrize("seed", range(5))
def test_vtoroj_den_sdelka_d1_zavisit_ot_dnya_d_kontrol(seed):
    """Контроль: порча баров дня D (после момента решения D) меняет решение о сделке D+1 — оно принимается по данным D (честно для входа в D+1)."""
    dd = T.dni(T.pl(97.0), T.pl(97.0))
    p = T.pravila(vtoroj_den="tolko")
    ref = T.sd(T.ist(dd), p)
    dd2 = copy.deepcopy(dd)
    dd2[6][5] = (T.VNIZ, 99.5, T.VNIZ, T.VNIZ)                           # цель дня D достигнута — второго дня нет
    assert ref and T.sd(T.ist(dd2), p) == []


def test_kontrol_porcha_momenta_resheniya_menyaet_otbor():
    dd = T.dni20(1.95, -1, T.pl(T.otkr(1.95)))
    p = T.pravila(pr_kw={"ves": {"po_sile": {"maks": 1.5}}}, okno=20)
    ref = pervaya(dd, p, 0)
    dd2 = copy.deepcopy(dd)
    dd2[24][0] = (T.otkr(2.2), T.otkr(2.2), T.otkr(2.2), T.otkr(2.2))      # другое открытие — другая сила, другой размер и цена входа
    assert pervaya(dd2, p, 0) != ref and pervaya(dd2, p, 0)[3] == pytest.approx(2.2 / 1.5)
    dd3 = copy.deepcopy(dd)
    dd3[22] = K.pl(150.0)                                                # история σ изменилась — другой размер (или сделки нет)
    assert T.sd(T.ist(dd3), p) == [] or pervaya(dd3, p, 0)[3] != ref[3]


def test_kontrol_uderzhanie_rezultat_zavisit_ot_bud_dnej_a_vhod_net():
    dd = T.dni(T.pl(97.0), T.pl(97.0))
    a = T.sd(T.ist(dd), T.pravila(uderzhanie_dnej=1))[0]
    dd2 = copy.deepcopy(dd)
    dd2[7] = T.pl(95.0)
    b = T.sd(T.ist(dd2), T.pravila(uderzhanie_dnej=1))[0]
    assert a[:2] == b[:2] and a[3] != b[3]                              # вход тот же, выход (результат) — другой: он честно зависит от дней удержания
