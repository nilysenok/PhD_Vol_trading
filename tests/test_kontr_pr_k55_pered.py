"""K55: `razryv_otkr.pered` — `dvizhenie` (R5 = C(D−1) / C(D−1−dnej) − 1; po: s·R5 ≥ x·σ·√dnej, protiv: s·R5 ≤ −x·σ·√dnej; σ — 20 дней до D, как у z) и `seriya` (каждая из dnej последних дневных
доходностей до D имеет знак разрыва s). Одна бумага AFLT, история `HIST20` с заменой хвоста; разрыв 3σ (σ по закрытиям — `H.sig20`, независимо); дневной день D и открытие в R5 и серию не входят."""
import math

import pytest

import kontr_pr_k55 as H
import kontr_pr_k50 as T50
from moex_volatility.kontr.pravila import pered, variant
from moex_volatility.kontr.pravila import razryv_otkr

C0 = 100.0                                                    # C(D−1−5) = HIST20[18]
HIST = H.T49.HIST20


def dvizh(znak, porog=0.5, dnej=5):
    return {"vid": "dvizhenie", "dnej": dnej, "znak": znak, "porog": porog}


def c5(r5):
    """Закрытия: C(D−1) = 100·(1 + r5), C(D−6) = 100."""
    return H.zakr_pered(*HIST[19:23], C0 * (1.0 + r5))


def sd(c, pered_, storona=-1, e=0, d_zakr=None):
    x = H.vhod_pered(H.dd_pered(c, storona, d_zakr), pered_, e)
    return None if x is None else x[2]


def prag(c, x, dnej=5):
    return x * H.sig20(c) * math.sqrt(dnej)


@pytest.mark.parametrize("storona", [-1, 1])
def test_dvizhenie_po_i_protiv_znak_perepisan_ne_putaetsya(storona):
    """Разрыв вниз (s = −1, длинная): R5 ≤ −порога — движение в сторону разрыва (po), R5 ≥ порога — против него (protiv); разрыв вверх (короткая) — зеркально."""
    s = float(storona)
    for r5, po, protiv in [(0.04 * s, True, False), (-0.04 * s, False, True), (0.002 * s, False, False), (-0.002 * s, False, False)]:
        c = c5(r5)
        assert prag(c, 0.5) < 0.03 and abs(r5) in (0.04, 0.002)                                      # контроль входных чисел: ±0,04 далеко за порогом, ±0,002 — далеко внутри
        ozhid = -s
        assert (sd(c, dvizh("po"), storona) == ozhid) is po, (r5, "po")
        assert (sd(c, dvizh("protiv"), storona) == ozhid) is protiv, (r5, "protiv")


def test_granica_porog_nol_vklyuchena():
    c = c5(0.0)                                                                                   # R5 = 0 точно
    assert sd(c, dvizh("po", 0.0)) == 1.0 and sd(c, dvizh("protiv", 0.0)) == 1.0
    assert sd(c5(1e-6), dvizh("po", 0.0)) is None and sd(c5(-1e-6), dvizh("protiv", 0.0)) is None   # знак перепутать нельзя


@pytest.mark.parametrize("znak,r5", [("po", -0.03), ("protiv", 0.03)])
def test_granica_po_sigme(znak, r5):
    """Порог x = |R5| / (σ·√5): чуть меньше — сделка, чуть больше — нет."""
    c = c5(r5)
    x = abs(r5) / (H.sig20(c) * math.sqrt(5))
    assert sd(c, dvizh(znak, x * (1 - 1e-9))) == 1.0 and sd(c, dvizh(znak, x * (1 + 1e-9))) is None


def test_sigma_dvadcat_dnej_a_ne_pyati():
    """Последние пять доходностей нулевые (σ по пяти днями не определена), σ по двадцати — нет: при x = 0 сделка есть."""
    c = H.zakr_pered(*(C0,) * 6)
    assert sd(c, dvizh("po", 0.0)) == 1.0


def test_den_d_ne_vhodit_v_R5():
    """Закрытие дня D (вверх +5 % либо вниз −5 % от открытия) и глубина разрыва R5 не меняют: R5 считается по дням до D."""
    c = c5(-0.04)
    assert sd(c, dvizh("po"), d_zakr=None) == 1.0
    dd = H.dd_pered(c)
    o = dd[-1][0][0]
    for dz in (o * 1.05, o * 0.95):
        assert sd(c, dvizh("po"), d_zakr=dz) == 1.0 and sd(c, dvizh("protiv"), d_zakr=dz) is None


def test_net_okna_signala_net():
    """Меньше dnej + 1 закрытий до D — R5 не определено (сигнала нет); для сильных 20 дней σ тоже нужна история."""
    dd = H.dd_pered(c5(-0.04))
    assert H.vhod_pered(dd[:-1][-10:] + dd[-1:], dvizh("po")) is None


# ---- seriya -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def seriya(n):
    return {"vid": "seriya", "dnej": n}


@pytest.mark.parametrize("hvost,storona,n,est", [
    ((102.0, 101.5, 101.0), -1, 2, True),              # два падающих дня, разрыв вниз
    ((100.5, 101.5, 101.0), -1, 2, False),             # вчера падение, позавчера рост
    ((100.0, 100.5, 101.0), 1, 2, True),               # два растущих дня, разрыв вверх
    ((100.0, 100.5, 101.0), -1, 2, False),             # два растущих дня, разрыв вниз
    ((100.5, 101.5, 101.0), -1, 1, True),              # одна последняя доходность падающая
    ((102.0, 101.5, 101.0), -1, 3, False),             # третья назад (C(D−4) = 101 → 102) — рост: серия из трёх не в ту сторону
    ((101.0, 102.0, 101.5, 101.0), 1, 1, False),       # последний день падение, разрыв вверх
])
def test_seriya_znaki(hvost, storona, n, est):
    c = H.zakr_pered(*hvost)
    assert (sd(c, seriya(n), storona) is not None) is est


def test_seriya_nulevaya_dohodnost_ne_znak():
    c = H.zakr_pered(102.0, 101.0, 101.0)                                                            # вчерашняя доходность 0
    assert sd(c, seriya(1), -1) is None and sd(c, seriya(2), -1) is None


def test_seriya_den_d_ne_vhodit():
    c = H.zakr_pered(102.0, 101.5, 101.0)
    o = H.dd_pered(c)[-1][0][0]
    assert sd(c, seriya(2), d_zakr=o * 1.05) == 1.0 and sd(c, seriya(2), d_zakr=o * 0.95) == 1.0


# ---- общее -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_otbor_posle_maks_signalov():
    """Отбор `pered` идёт после счёта maks_signalov: шесть бумаг с сигналом, maks_signalov 5 — сделок нет; поле не уменьшает число сигналов для счёта (контроль без поля — шесть)."""
    import kontr_pr_k55 as K55
    z = {t: -3.0 for t in K55.BUMAGI[:6]}
    p = lambda m, **kw: K55.T.pravila(maks_signalov=m, **kw)
    dni = K55.dni17r(z)
    assert set(K55.storony(dni, p(6))) == set(K55.BUMAGI[:6])
    assert set(K55.storony(dni, p(6, pered=seriya(1)))) == set()                                      # у HIST20 вчерашняя доходность — рост: сделок нет при разрыве вниз
    assert set(K55.storony(dni, p(5, pered=dvizh("protiv", 0.0)))) == set()                          # 6 сигналов > 5 — сделок нет ни по одной


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("pered_,r5", [(dvizh("po"), -0.04), (dvizh("protiv"), 0.04), (seriya(2), None)])
def test_chestnost_porcha_posle_resheniya(pered_, r5, e, seed):
    c = c5(r5) if r5 is not None else H.zakr_pered(102.0, 101.5, 101.0)
    dd = H.dd_pered(c, d_zakr=None)
    ref = H.vhod_pered(dd, pered_, e)
    assert ref is not None and H.vhod_pered(H.isportit_posle(dd, 24, 1 + e, seed), pered_, e) == ref


def test_kontrol_vcherashnee_zakrytie_menyaet_otbor():
    assert sd(c5(-0.04), dvizh("po")) == 1.0 and sd(c5(0.04), dvizh("po")) is None


@pytest.mark.parametrize("pole", [
    {"vid": "x", "dnej": 5, "znak": "po", "porog": 0.5}, {"vid": "dvizhenie", "dnej": 5, "znak": "po"}, {"vid": "dvizhenie", "dnej": 5, "porog": 0.5},
    {"vid": "dvizhenie", "dnej": 5, "znak": "vverh", "porog": 0.5}, {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": -0.1}, {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": float("nan")},
    {"vid": "dvizhenie", "dnej": 0, "znak": "po", "porog": 0.5}, {"vid": "dvizhenie", "dnej": 251, "znak": "po", "porog": 0.5}, {"vid": "dvizhenie", "dnej": 5.5, "znak": "po", "porog": 0.5},
    {"vid": "dvizhenie", "dnej": True, "znak": "po", "porog": 0.5}, {"vid": "seriya", "dnej": 2, "znak": "po"}, {"vid": "seriya", "dnej": 2, "porog": 0.5}, {"vid": "seriya"}, {"dnej": 2},
    {"vid": "seriya", "dnej": 2, "lishnee": 1}, "seriya", 5, True])
def test_oshibki_zagruzki_pered(pole):
    with pytest.raises(variant.VariantOshibka):
        H.p_pered(pered=pole)


@pytest.mark.parametrize("pole", [dvizh("po"), dvizh("protiv", 0.0, 10), seriya(1), seriya(3)])
def test_dopustimoe_gruzitsya(pole):
    assert H.p_pered(pered=pole).razryv_otkr.pered == pered.Pered(pole["vid"], pole["dnej"], pole.get("znak"), pole.get("porog"))


__all__ = ["T50", "razryv_otkr"]
