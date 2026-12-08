"""K60, честность: порча баров дня D после момента решения (с бара 1 при входе «закрытие t» и с бара 2 при входе «следующий бар») и всех следующих дней не меняет ни допуск, ни решение, ни бар входа;
контроль: порча прошлого дня решение меняет. Поля: `sklonnost`, `bez_bumag`, `filtr_korotkih` (`trend`, `rynok`)."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import sklonnost as sk, vnutridnevnye as vn

OKNO = 5
HIST = [100.0 if i % 2 == 0 else 101.0 for i in range(24)]
NIZHE = HIST[:19] + [100.0, 102.0, 101.0, 100.0, 99.0]
MUSOR = [(1e6, 2e6, 1.0, 5e5), (3.0, 3.0, 3.0, 3.0), (5e4, 5e4, 5e4, 5e4)]
ZERNA = [0, 1, 2, 3, 4]


def isporchennye(dni, e, zerno):
    """Копия дней с порчей: день D — с бара `1 + e`, плюс три будущих дня; зерно — какой мусор подставлен."""
    d = [list(x) for x in dni]
    b0 = 1 + e
    d[-1][b0:] = [MUSOR[(zerno + i) % 3] for i in range(b0, len(d[-1]))]
    return d + [K.pl(MUSOR[zerno % 3][0]) for _ in range(3)]


def reshenie(dni, p, e, **kw):
    """(сторона, бар входа) сделки дня D либо None."""
    x = [s for s in H.sd(dni, p, e, **kw) if s[0] >= K.NB * 24]                              # день D — день 24 (ряд 24 дня истории)
    return (float(x[0][4]), x[0][0]) if x else None


def stsenarii():
    """[(имя, дни, набор правил, kw)] — решение «сделка есть» на чистых данных."""
    g, v = H.seriya_gv(24, seed=11)
    dni_sk, _, _ = H.dni_gv(g, v)
    vh = K.istochnik(dni_sk).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    r = float(sk.rho(vh, vn.Dni(vh), 20)[-1])
    return [("sklonnost", dni_sk, H.pravila(sklonnost={"okno": 20, "maks": r + 1e-9}), {}),
            ("filtr_trend", H.dni_zakr(NIZHE, storona=1), H.pravila(filtr_korotkih={"vid": "trend", "okno": OKNO, "znak": "nizhe"}), {}),
            ("filtr_rynok", H.dni_zakr(HIST, storona=1), H.pravila(filtr_korotkih={"vid": "rynok", "okno": OKNO, "znak": "nizhe"}), {"ind": [1000.0 - 10.0 * i for i in range(25)]}),
            ("bez_bumag", H.dni_zakr(HIST, storona=-1), H.pravila(bez_bumag=["LKOH"]), {})]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("zerno", ZERNA)
@pytest.mark.parametrize("imya,dni,p,kw", stsenarii(), ids=lambda x: x if isinstance(x, str) else "")
def test_porcha_posle_momenta_resheniya_ne_menyaet_reshenie(imya, dni, p, kw, e, zerno):
    chistoe = reshenie(dni, p, e, **kw)
    assert chistoe is not None                                                  # контроль: сделка есть
    kw2 = {**kw, "ind": kw["ind"] + [5000.0] * 3} if "ind" in kw else kw         # у индекса три будущих дня
    assert reshenie(isporchennye(dni, e, zerno), p, e, **kw2) == chistoe


@pytest.mark.parametrize("e", [0, 1])
def test_kontrol_porcha_proshlogo_dnya_menyaet_reshenie(e):
    """Порча закрытия вчерашнего дня и одного дня окна меняет допуск (иначе проверка выше ничего не доказывала бы)."""
    imya, dni, p, kw = stsenarii()[1]
    chistoe = reshenie(dni, p, e, **kw)
    assert chistoe is not None
    for i in (len(dni) - 2, len(dni) - 4):
        d = [list(x) for x in dni]
        d[i] = T48.den(5000.0, d[i][0][0])
        assert reshenie(d, p, e, **kw) != chistoe, (imya, i)
    dni = H.dni_gv(*H.seriya_gv(24, k=-0.7))[0]                                 # ρ = −1: при maks = 0 сделка есть
    p0 = H.pravila(sklonnost={"okno": 20, "maks": 0.0})
    assert reshenie(dni, p0, e) is not None
    d = [list(x) for x in dni]
    o = float(d[22][-1][3]) * 1.5                                # вчерашний день окна: разрыв +50 % и движение +50 % — ρ становится положительной
    d[23] = T48.den(o * 1.5, o)
    assert reshenie(d, p0, e) is None
