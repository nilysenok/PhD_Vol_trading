"""K47: `razryv_otkr.limit` на синтетике с известным ответом (см. `kontr_pr_k47.py`): цена L, окно заявки по исполнению и `srok`, цена по L либо по открытию бара, цель в баре входа,
короткая сторона, «не исполнилась — нет сделки и нет комиссии»; независимая переборная сверка поиска касания на случайных барах."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k47 as T
from moex_volatility.kontr.pravila import limit_razryva as lr, razryv_otkr

LIM = {"dolya": 0.25, "srok": None}
L25, L50 = T.L_DL[0.25], T.L_DL[0.5]
TOUCH0 = (95.0, 95.5, 93.0, 94.0)           # бар 0: касается L (0,25), не касается 0,5; закрытие ниже цели
TOUCH2 = (94.2, 94.3, 93.0, 93.2)


def p(**kw):
    return T.pravila(limit={**LIM, **kw.pop("limit", {})}, **kw)


def test_cena_limita_po_formule():
    assert T.L_DL[0.25] == pytest.approx(93.58911, abs=1e-5) and T.L_KR[0.25] == pytest.approx(108.58911, abs=1e-5)
    assert lr.cena(lr.Limit(0.25, None), 95.0, 95.0 / 101.0 - 1.0, 1) == pytest.approx(T.L_DL[0.25], abs=1e-12)
    assert lr.cena(lr.Limit(0.5, None), 107.0, 107.0 / 101.0 - 1.0, -1) == pytest.approx(T.L_KR[0.5], abs=1e-12)


def test_ispolnenie_zakrytie_t_kasanie_v_pervom_bare_po_L():
    s = T.sd_den(T.dl(b0=TOUCH0), p(), 0)
    assert s == [(T.D0, pytest.approx(L25), T.D0 + 11, pytest.approx(95.3), 1)]


def test_sleduyushchij_bar_zayavka_so_vtorogo_bara_kasanie_v_pervom_ne_ispolnyaet():
    assert T.sd_den(T.dl(b0=TOUCH0), p(), 1) == []                                   # бар 0 в окне нет, дальше касаний нет
    s = T.sd_den(T.dl(b0=TOUCH0, b2=TOUCH2), p(), 1)
    assert s == [(T.D0 + 2, pytest.approx(L25), T.D0 + 11, pytest.approx(95.3), 1)]
    s = T.sd_den(T.dl(b1=(94.0, 94.5, 93.0, 93.5)), p(), 1)                          # касание во втором баре — исполняется и при e = 1
    assert s[0][0] == T.D0 + 1 and s[0][1] == pytest.approx(L25)


def test_bar_otkrylsya_za_L_ispolnenie_po_otkrytiyu():
    s = T.sd_den(T.dl(b1=(92.0, 94.0, 91.5, 93.0)), p(), 0)
    assert s[0][:2] == (T.D0 + 1, pytest.approx(92.0))
    s = T.sd_den(T.dl(b1=(93.60, 94.0, 93.0, 93.7)), p(), 0)                          # открытие чуть выше L — по L
    assert s[0][1] == pytest.approx(L25)


def test_srok_schitaetsya_ot_pervogo_bara_zayavki():
    kasanie2 = T.dl(b2=TOUCH2)
    assert T.sd_den(kasanie2, p(limit={"srok": 2}), 0) == []                         # окно — бары 0, 1
    assert T.sd_den(kasanie2, p(limit={"srok": 3}), 0)[0][0] == T.D0 + 2
    assert T.sd_den(kasanie2, p(limit={"srok": 1}), 1) == []                         # e = 1: окно — бар 1
    assert T.sd_den(kasanie2, p(limit={"srok": 2}), 1)[0][0] == T.D0 + 2             # окно — бары 1, 2
    assert T.sd_den(T.dl(b11=(95.0, 95.5, 93.0, 94.0)), p(limit={"srok": 11}), 0) == []
    assert T.sd_den(T.dl(b11=(95.0, 95.5, 93.0, 94.0)), p(), 0)[0][0] == T.D0 + 11    # null — до последнего бара дня


def test_dolya_bolshe_dalshe_ot_otkrytiya():
    assert T.sd_den(T.dl(b0=TOUCH0), p(limit={"dolya": 0.5}), 0) == []                # 93,0 не доходит до 92,18
    s = T.sd_den(T.dl(b0=(95.0, 95.5, 92.0, 94.0)), p(limit={"dolya": 0.5}), 0)
    assert s[0][1] == pytest.approx(L50)


def test_cel_v_bare_vhoda_tolko_pri_zakrytii_za_celyu():
    za = (95.0, 99.0, 93.0, 98.5)                                                    # касание L и U, закрытие за целью — выход по U в баре входа
    assert T.sd_den(T.dl(b0=za), p(), 0) == [(T.D0, pytest.approx(L25), T.D0, 98.0, 1)]
    ne = (95.0, 99.0, 93.0, 97.0)                                                    # порядок внутри бара неизвестен — цель не засчитана
    s = T.sd_den(T.dl(b0=ne, b1=(97.0, 98.5, 96.5, 97.5)), p(), 0)
    assert s == [(T.D0, pytest.approx(L25), T.D0 + 1, 98.0, 1)]                      # цель — со следующего бара
    s = T.sd_den(T.dl(b0=ne, b1=(98.4, 99.0, 98.0, 98.6)), p(), 0)
    assert s == [(T.D0, pytest.approx(L25), T.D0 + 1, pytest.approx(98.4), 1)]       # бар открылся за целью — по открытию
    assert T.sd_den(T.dl(b0=ne), p(), 0)[0][2:] == (T.D0 + 11, pytest.approx(95.3), 1)


def test_korotkaya_storona_zerkalno():
    s = T.sd_den(T.kr(b0=(107.0, 111.0, 106.5, 108.0)), p(limit={"dolya": 0.5}), 0)
    assert s == [(T.D0, pytest.approx(T.L_KR[0.5]), T.D0 + 11, pytest.approx(106.9), -1)]
    s = T.sd_den(T.kr(b0=(107.0, 111.0, 106.5, 103.5)), p(limit={"dolya": 0.5}), 0)  # закрытие ниже U = 104 — выход по U
    assert s == [(T.D0, pytest.approx(T.L_KR[0.5]), T.D0, 104.0, -1)]
    s = T.sd_den(T.kr(b2=(110.0, 111.0, 109.0, 110.5)), p(limit={"dolya": 0.5}), 0)  # открытие 110 ниже L — касание по high, цена L
    assert s[0][:2] == (T.D0 + 2, pytest.approx(T.L_KR[0.5]))
    s = T.sd_den(T.kr(b2=(111.0, 111.5, 110.5, 110.8)), p(limit={"dolya": 0.5}), 0)  # открытие 111 ≥ L — по открытию
    assert s[0][:2] == (T.D0 + 2, pytest.approx(111.0))


def test_ne_ispolnilas_net_sdelki_i_net_komissii():
    ist = K.istochnik(T.T42.dni(T.dl()))
    x = K.baru(ist, p(), razryv_otkr)
    assert all(len(x[3][e]["AFLT"][0]) == 0 and not x[2][e]["AFLT"].any() and not x[0][e]["AFLT"].any() for e in (0, 1))
    ist = K.istochnik(T.T42.dni(T.dl(b0=TOUCH0)))
    x = K.baru(ist, p(), razryv_otkr)
    assert len(x[3][0]["AFLT"][0]) == 1 and x[2][0]["AFLT"].sum() == pytest.approx(2 * K.COMM)


def test_bez_limita_vhod_po_otkrytiyu_kak_prezhde():
    assert T.sd_den(T.dl(), T.pravila(), 0)[0][:2] == (T.D0, pytest.approx(95.0))
    assert T.sd_den(T.dl(), T.pravila(), 1)[0][:2] == (T.D0 + 1, pytest.approx(95.2))


@pytest.mark.parametrize("zerno", range(12))
def test_poisk_kasaniya_sverka_s_perebora(zerno):
    """Независимая сверка `limit_razryva.vhod` на случайных барах: первое касание в окне [w0, w1], цена L либо открытие бара, закрытие за целью."""
    rng = np.random.default_rng(zerno)
    n = 12
    o = 100.0 + rng.normal(0, 1.5, n)
    h, l = o + rng.uniform(0, 2, n), o - rng.uniform(0, 2, n)
    c = rng.uniform(l, h)
    vh = type("V", (), {"o": o, "h": h, "l": l, "c": c})()
    for s in (1, -1):
        L = 100.0 - s * rng.uniform(0.2, 2.5)
        U = 100.0 + s * rng.uniform(0.5, 3.0)
        for e in (0, 1):
            for srok in (None, 1, 3, 20):
                x = int(rng.integers(0, n))
                zhdem = None
                lo, hi = e, (x if srok is None else min(x, e + srok - 1))
                for b in range(lo, hi + 1):
                    if (o[b] <= L if s > 0 else o[b] >= L) or (l[b] <= L if s > 0 else h[b] >= L):
                        zhdem = (b, o[b] if (o[b] <= L if s > 0 else o[b] >= L) else L, bool(c[b] >= U if s > 0 else c[b] <= U))
                        break
                got = lr.vhod(vh, 0, x, s, e, lr.Limit(0.5, srok), L, U)
                assert (got is None) == (zhdem is None) and (got is None or (got[0], got[2]) == (zhdem[0], zhdem[2]) and got[1] == pytest.approx(zhdem[1]))
