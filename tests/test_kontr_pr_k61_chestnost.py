"""K61, честность (без заглядывания вперёд): добор в баре b решается по барам до b включительно (бар добора, цена добора) — порча баров после бара добора и будущих дней его не меняет;
выбор людных дней (`tolpa`) зависит от открытия первого бара дня D и закрытий дней до D — порча остальных баров дня D и будущих дней его не меняет. Контроль: порча решающих баров решение меняет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k61 as H

VN = T49.VNIZ
L = H.uroven(0.5)
DOB = {"shag": 0.5, "dolya": 0.3}
B = H.BUMAGI
SEEDS = (1, 2, 3, 4, 5)


def bar(o=None, h=None, l=None, c=None):
    o = VN if o is None else o
    return (o, o if h is None else h, o if l is None else l, o if c is None else c)


def isporchennye(rng, n, ot=0.0, do=1e6):
    """n случайных баров вокруг цены ot… (o, h, l, c) с положительными ценами, но произвольными: порча, не правдоподобные данные."""
    out = []
    for _ in range(n):
        x = rng.uniform(1.0, 200.0, 4)
        out.append((x[0], x.max(), x.min(), x[3]))
    return out


def dobor_zapis(d, e, posle=()):
    """Запись добавленной части (бар, цена) — первая сделка с седьмым элементом, либо None; posle — дни после D."""
    x = H.sdelki(H.dni(d) + list(posle), H.pravila(DOB), e)
    return next(((int(s[0]), round(float(s[1]), 9)) for s in x if len(s) > 6), None)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("seed", SEEDS)
def test_dobor_ne_zavisit_ot_barov_posle_bara_dobora_i_budushchih_dnej(e, seed):
    rng = np.random.default_rng(seed)
    d = H.den(b2=bar(l=L - 0.1))
    ozh = (H.BAR_D + 2, round(float(L), 9))
    assert dobor_zapis(d, e) == ozh
    isp = d[:3] + isporchennye(rng, 9)                                              # бары 3…11 дня D испорчены
    assert dobor_zapis(isp, e)[0] == H.BAR_D + 2 and dobor_zapis(isp, e)[1] == ozh[1]
    budushchie = [isporchennye(rng, 12) for _ in range(3)]                          # три будущих дня
    assert dobor_zapis(d, e, budushchie) == ozh


@pytest.mark.parametrize("e", [0, 1])
def test_dobor_kontrol_porcha_reshayushchego_bara_menyaet_reshenie(e):
    d = H.den(b2=bar(l=L - 0.1))
    assert dobor_zapis(d, e) is not None
    assert dobor_zapis(H.den(b2=bar()), e) is None                                  # бар 2 без касания — добора нет
    assert dobor_zapis(H.den(b2=bar(l=L - 0.1), b1=bar(l=L - 0.1)), e)[0] == H.BAR_D + (2 if e else 1)       # более ранний бар касания — добор раньше (e = 0), при e = 1 бар 1 — бар входа


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("seed", SEEDS)
def test_vybor_lyudnogo_dnya_ne_zavisit_ot_barov_posle_otkrytiya_i_budushchih_dnej(e, seed):
    rng = np.random.default_rng(seed)
    z = H.tikery_po_z([3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2])
    dd = H.mir(z)
    p = T49.pravila(**{**T.blok20(), "maks_signalov": 5, "tolpa": {"brat": 2}})
    ozh = {B[1]: 1.0, B[5]: 1.0}
    assert H.torg(dd, p, e) == ozh
    isp = {t: x[:-1] + [x[-1][:2] + isporchennye(rng, 10)] for t, x in dd.items()}      # бары 2…11 дня D испорчены
    assert H.torg(isp, p, e) == ozh
    bud = {t: x + [isporchennye(rng, 12) for _ in range(3)] for t, x in dd.items()}
    assert H.torg(bud, p, e) == ozh


def test_vybor_kontrol_otkrytie_pervogo_bara_menyaet_vybor():
    z = H.tikery_po_z([3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2])
    p = T49.pravila(**{**T.blok20(), "maks_signalov": 5, "tolpa": {"brat": 1}})
    assert H.torg(H.mir(z), p) == {B[1]: 1.0}
    assert H.torg(H.mir({**z, B[2]: 3.9}), p) == {B[2]: 1.0}                        # у третьей бумаги открытие глубже — она сильнейшая
