"""K48, `sila = diapazon` (S1): открытие дня D за границей [Lmin, Hmax] баров дней D−okno … D−1 (строго), размер |ln(O / C(D−1))| ≥ porog·σ (σ — 20 дневных доходностей), день D в окно не входит."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k48 as T
from moex_volatility.kontr.pravila import razryv_otkr, variant, vnutridnevnye as vn

N = 26                                                          # дней истории: σ по 20 доходностям определена; D = N


def den_hl(c, hi, lo):
    """День: бар 0 плоский (c), бар 1 — (c, hi, lo, c), остальные плоские; закрытие дня c."""
    return [(c, c, c, c), (c, hi, lo, c)] + [(c, c, c, c)] * 10


def istoriya():
    """N дней: закрытия 100 / 101 попеременно (день N−1 — 101); день N−6 — крайности 120 / 80 (вне окна 5 дней), дни N−5 … N−1: Hmax = 103 (день N−5), Lmin = 98 (день N−3)."""
    c = [100.0 + (i % 2 == (N - 1) % 2) for i in range(N)]
    hl = {i: (c[i] + 1.0, c[i] - 1.0) for i in range(N)}
    hl[N - 6], hl[N - 5], hl[N - 3] = (120.0, 80.0), (103.0, 99.0), (102.0, 98.0)
    return [den_hl(c[i], *hl[i]) for i in range(N)]


def sd(O, p=None, dni=None, e=0):
    d = (istoriya() if dni is None else list(dni)) + [T.den(O)]
    return T.sdelki(K.istochnik(d), p or T.diap(), e)


def sigma20(c):
    r = [math.log(b / a) for a, b in zip(c[-21:-1], c[-20:])]
    return float(np.std(r, ddof=1))


def test_zakrytie_za_diapazonom_signal_strogo():
    assert [x[4] for x in sd(104.0)] == [-1] and [x[4] for x in sd(97.0)] == [1]           # выше Hmax = 103 — продажа, ниже Lmin = 98 — покупка
    assert sd(103.0) == [] and sd(98.0) == [] and sd(100.0) == []                          # на границе и внутри — нет
    assert sd(103.0001)[0][4] == -1 and sd(97.9999)[0][4] == 1


def test_okno_D_minus_okno_do_D_minus_1_den_D_i_dalshie_ne_vhodyat():
    assert sd(104.0, T.diap(okno=5))[0][4] == -1                                           # день N−6 (high 120) вне окна из 5 дней
    assert sd(104.0, T.diap(okno=6)) == [] and sd(97.0, T.diap(okno=6)) == []              # окно из 6 дней захватывает день N−6 (120 / 80)
    assert sd(104.0, T.diap(okno=7)) == []


def test_razmer_porog_umnozhennyj_na_sigma_20_dnej():
    c = [x[0][3] for x in istoriya()]
    z = abs(math.log(104.0 / c[-1])) / sigma20(c)
    assert z > 1.0
    assert len(sd(104.0, T.diap(porog=z * 0.999))) == 1 and sd(104.0, T.diap(porog=z * 1.001)) == []
    assert len(sd(104.0, T.diap(porog=1.0))) == 1 and sd(104.0, T.diap(porog=0.0)) == sd(104.0, T.diap(porog=1.0))
    zd = abs(math.log(97.0 / c[-1])) / sigma20(c)
    assert len(sd(97.0, T.diap(porog=zd * 0.999))) == 1 and sd(97.0, T.diap(porog=zd * 1.001)) == []


def test_porog_nol_ne_trebuet_sigma():
    k = istoriya()[-5:]
    korotkaya = [den_hl(100.0, 101.0, 99.0)] * N                                           # σ = 0 (все закрытия равны): при porog > 0 сигнала нет
    assert sd(104.0, T.diap(porog=1.0), korotkaya) == [] and len(sd(104.0, T.diap(porog=0.0), korotkaya)) == 1
    mal = [den_hl(100.0, 101.0, 99.0)] * 6                                                 # истории меньше 20 дней: σ нет
    assert sd(104.0, T.diap(porog=1.0), mal) == [] and len(sd(104.0, T.diap(porog=0.0), mal)) == 1
    assert len(k) == 5


def test_okno_ne_zapolneno_signala_net():
    assert sd(104.0, T.diap(okno=20), [den_hl(100.0, 101.0, 99.0)] * 19) == []             # 19 дней при окне 20
    assert len(sd(104.0, T.diap(okno=20), [den_hl(100.0, 101.0, 99.0)] * 20)) == 1


def test_cel_ves_maks_signalov_sovmestimy_i_e1():
    p = T.diap(maks_signalov=1)
    ist = K.istochnik(istoriya() + [T.den(104.0)])
    sch = razryv_otkr.chislo_signalov(ist, p, False, "osnovnaya", None)
    assert sum(sch.values()) == 1 and len(T.sdelki(ist, p, chislo=sch)) == 1 and T.sdelki(ist, p, chislo={k: 2 for k in sch}) == []
    assert T.sdelki(ist, p, e=1, chislo=sch)[0][0] == 12 * N + 1                            # «следующий бар» — второй бар дня
    assert T.sdelki(ist, T.diap(), e=0)[0][2] == 12 * N + 11 and T.sdelki(ist, T.diap(cel=None), e=0)[0][2] == 12 * N + 11


def ref_signal(dni, k, okno, porog):
    """Независимая формула (циклы): +1 (покупка) / −1 (продажа) / 0 для дня k по барам дней `dni` (список дней из баров (o, h, l, c))."""
    if k < okno:
        return 0
    hmax = max(b[1] for d in dni[k - okno:k] for b in d)
    lmin = min(b[2] for d in dni[k - okno:k] for b in d)
    O, c1 = dni[k][0][0], dni[k - 1][-1][3]
    s = 1 if O < lmin else (-1 if O > hmax else 0)
    if s == 0 or porog == 0:
        return s
    cl = [d[-1][3] for d in dni]
    if k < 21 or max(cl[k - 21:k]) == min(cl[k - 21:k]):
        return 0
    r = [math.log(cl[d] / cl[d - 1]) for d in range(k - 20, k)]
    m = sum(r) / 20
    sg = (sum((x - m) ** 2 for x in r) / 19) ** 0.5
    if max(r) == min(r):
        return 0
    return s if abs(math.log(O / c1)) >= porog * sg else 0


@pytest.mark.parametrize("zerno", range(6))
@pytest.mark.parametrize("okno,porog", [(5, 0.0), (10, 1.0), (20, 0.5), (60, 0.0), (7, 1.5)])
def test_signal_ravnyj_nezavisimoj_formule_perebor(zerno, okno, porog):
    rng = np.random.default_rng(1000 * zerno + okno)
    dni = T.sluchajnye_dni(rng, 90, gap=0.05)
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr = razryv_otkr.signal(vh, vn.Dni(vh), T.diap(okno=okno, porog=porog).razryv_otkr)
    ref = [ref_signal(dni, k, okno, porog) for k in range(len(dni))]
    assert [int(a) - int(b) for a, b in zip(dl, kr)] == ref


@pytest.mark.parametrize("okno,porog", [(5, 0.0), (10, 1.0), (20, 0.5), (7, 1.5)])
def test_perebor_netrivialen_est_signaly_obeih_storon(okno, porog):
    n = [0, 0]
    for zerno in range(6):
        dni = T.sluchajnye_dni(np.random.default_rng(1000 * zerno + okno), 90, gap=0.05)
        ref = [ref_signal(dni, k, okno, porog) for k in range(len(dni))]
        n[0] += ref.count(1)
        n[1] += ref.count(-1)
    assert min(n) >= 3, n


def test_zagruzka_diapazon_tolko_s1_porog_nol_i_oshibki():
    assert T.diap(okno=10, porog=0.0).razryv_otkr.sila == "diapazon" and T.diap(porog=1.5).razryv_otkr.porog == 1.5
    s2 = K.pravila_d("razryv_otkr", {"sila": "diapazon", "okno": 20, "porog": 1.0, "cel": 0.5, "vyhod_vremya": None})
    with pytest.raises(variant.VariantOshibka, match="sila"):
        K.variant_(K.pravila_d("razryv_otkr", K.ro("z", 5, 1.5, 0.5)), s2)
    with pytest.raises(variant.VariantOshibka, match="porog"):
        T.diap(porog=-0.5)
    with pytest.raises(variant.VariantOshibka, match="porog"):
        K.variant_(K.pravila_d("razryv_otkr", K.ro("z", 5, 0.0, 0.5)), K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 1.0, 0.5)))      # порог 0 только у diapazon
    with pytest.raises(variant.VariantOshibka, match="okno"):
        T.diap(okno=4)
