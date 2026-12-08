"""K50, честность: порча баров после момента решения не меняет отбор. `maks_signalov_storony` — решение по открытию первого бара дня D и дням ≤ D−1 (порча баров дня D с номера 2 и всех следующих дней
не меняет число сигналов по сторонам и исполненные сделки); `cel_storon` — бар, цена входа и сторона не зависят от баров после бара входа; `povtor` — порча баров после бара входа повтора не меняет факт
и цену повторного входа (решение — по закрытию бара k, вход по закрытию k либо по открытию k+1). Контроли: порча момента решения меняет результат."""
import copy

import pytest

import kontr_pr_k28 as K
import kontr_pr_k37 as H
import kontr_pr_k50 as T

VN = T.VN
VN4 = (VN, VN, VN, VN)
SHEST = {"AFLT": T.SHORT, "ALRS": T.SHORT, "HYDR": T.SHORT, "IRAO": T.SHORT, "LKOH": T.LONG, "SBER": T.LONG}


def vhody(x, e, do=84):
    """{тикер: [(бар входа, сторона), …]} сделок до бара `do` (день D = бары 72…83)."""
    return {t: [(float(r[0]), float(r[1])) for r in a if r[0] < do] for t, a in x[e].items() if len(a) and a[0, 0] < do}


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("n", [3, 4])
def test_maks_signalov_storony_porcha_posle_resheniya_ne_menyaet_otbor(n, e, seed):
    por = lambda t, dni: T.isportit(dni, 6, 2, seed)
    ref = T.sd17(SHEST, {"maks_signalov_storony": n})
    bad = T.sd17(SHEST, {"maks_signalov_storony": n}, porcha=por)
    assert vhody(bad, e) == vhody(ref, e) and vhody(ref, e)                                       # отбор есть и тот же


def test_kontrol_maks_signalov_storony_otkrytie_dnya_d_menyaet_otbor():
    ref = T.sd17(SHEST, {"maks_signalov_storony": 3})
    bez = T.sd17({**SHEST, "AFLT": 0.0}, {"maks_signalov_storony": 3})                           # один из четырёх сигналов вверх пропал: 3 ≤ 3 — продажи идут
    assert sorted(vhody(ref, 0)) == ["LKOH", "SBER"] and sorted(vhody(bez, 0)) == ["ALRS", "HYDR", "IRAO", "LKOH", "SBER"]


def plain_dd(day):
    return T.dd_(day, K.pl(95.0))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("sc", ["dlinnaya", "korotkaya"])
def test_cel_storon_vhod_ne_zavisit_ot_barov_posle_vhoda(sc, e, seed):
    p = T.T.pravila(cel_storon={"dlinnye": 0.25, "korotkie": 0.5})
    vv = T.T.VVERH
    dd = plain_dd(T.den(VN, b1=(VN, 98.0, VN, VN))) if sc == "dlinnaya" else plain_dd(T.den(vv, b0=(vv,) * 4, b1=(vv, vv, 103.0, vv)))
    ref = T.tr(dd, p, e)
    bad = T.tr(T.isportit(dd, 6, e + 2, seed), p, e)
    assert ref and bad and bad[0][:2] == ref[0][:2] and bad[0][4] == ref[0][4]


def test_kontrol_cel_storon_otkrytie_menyaet_cenu_vhoda():
    p = T.T.pravila(cel_storon={"dlinnye": 0.25, "korotkie": 0.5})
    dd = plain_dd(T.den(VN, b1=(VN, 98.0, VN, VN)))
    dd2 = copy.deepcopy(dd)
    dd2[6][0] = (VN * 0.999, VN * 0.999, VN * 0.999, VN * 0.999)
    assert T.tr(dd2, p)[0][1] != T.tr(dd, p)[0][1]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
def test_povtor_porcha_posle_bara_vhoda_ne_menyaet_fakt_i_cenu_povtora(e, seed):
    """Повтор: решение по закрытию бара 74, вход — по закрытию 74 (e = 0) либо по открытию 75 (e = 1); порча баров дня D после бара входа (с 75 при e = 0, с 76 при e = 1) и следующих дней."""
    p = T.T.pravila(povtor=1)
    dd = plain_dd(T.DEN12)
    ref = T.tr(dd, p, e)
    bad = T.tr(T.isportit(dd, 6, 3 + e, seed), p, e)
    assert len(ref) == 2 and len(bad) >= 2
    assert (bad[1][0], bad[1][1], bad[1][4]) == (ref[1][0], ref[1][1], ref[1][4]) == (74.0 + e, 96.0, 1.0)


def test_kontrol_povtor_zakrytie_bara_resheniya_menyaet_fakt():
    p = T.T.pravila(povtor=1)
    dd = plain_dd(T.DEN12)
    dd2 = copy.deepcopy(dd)
    dd2[6][2] = (97.0, 97.0, 97.0, 97.0)                                                         # закрытие бара 74 выше O: условия возврата нет, повтор — на бар позже (75)
    assert [t[0] for t in T.tr(dd, p)] == [72.0, 74.0]
    assert [t[0] for t in T.tr(dd2, p)] == [72.0, 75.0]


def test_kontrol_povtor_cel_bloka_menyaet_fakt():
    p = T.T.pravila(povtor=1)
    dd = plain_dd(T.DEN12)
    dd2 = copy.deepcopy(dd)
    dd2[6][1], dd2[6][4], dd2[6][6] = VN4, T.plosk(96.0), T.plosk(95.0)                           # цель за день нигде не достигнута — выхода по цели нет, повтора нет
    assert [t[0] for t in T.tr(dd2, p)] == [72.0] and T.tr(dd2, p)[0][2] == 83.0
    assert H.BAR_D == 72
