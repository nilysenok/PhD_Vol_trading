"""K35, поле `dop.obem_z`: известные ответы (вход открыт при z объёма ≥ порога, закрыт при малом z, нулевом объёме, неполном окне, σ = 0; обе стороны; выход не меняется), z независимой формулой
циклами, честность (будущие бары не влияют, прошлый бар влияет). Ряд: 25 баров по 100, бар 25 — закрытие 90 (длинный сигнал S1) либо 110 (короткий), дальше 100; объёмы чередуются 1000 / 2000."""
import numpy as np
import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import obem_z, signaly, variant

VYH = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
DOWN = np.r_[np.full(25, 100.0), 90.0, np.full(14, 100.0)]
UP = np.r_[np.full(25, 100.0), 110.0, np.full(14, 100.0)]
V0 = np.where(np.arange(40) % 2 == 0, 1000.0, 2000.0)


def vol(**izm):
    v = V0.copy()
    for i, x in izm.items():
        v[int(i[1:])] = x
    return v


def gotov(v, close=DOWN, obem=None, modul=signaly):
    p = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": VYH, **({"dop": {"obem_z": obem}} if obem else {})}
    pr = variant.iz_slovarya({"id": "t", "S1": p, "S2": p}).S1
    return modul.gotovit(modul.Istochnik(lambda tf: {"AFLT": K.df_dnevnoj(close, v)}, lambda tf: None), "AFLT", "S1", pr)


def z_ruchnoj(v, t, okno):
    w = [np.log(x) for x in v[t - okno:t]]
    m = sum(w) / okno
    s = (sum((x - m) ** 2 for x in w) / (okno - 1)) ** 0.5
    return (np.log(v[t]) - m) / s


OB = {"okno": 10, "porog": 5.0}


def test_baza_bez_polya_dayet_signal_i_vyhod():
    n = gotov(V0)
    assert np.flatnonzero(n.sig).tolist() == [25] and n.sig[25] == 1


@pytest.mark.parametrize("close,storona", [(DOWN, 1), (UP, -1)])
def test_vhod_otkryt_pri_bolshom_z_i_zakryt_pri_malom(close, storona):
    """Всплеск объёма 1000·e^4 (z ≫ 5) — вход обеих сторон сохранён; объём 1500 (z ≈ 0) — вход закрыт; выход (`vyh`, число баров) от условия не зависит."""
    spike = vol(b25=1000.0 * np.exp(4))
    assert z_ruchnoj(spike, 25, 10) > 5.0
    n, n0 = gotov(spike, close, OB), gotov(spike, close)
    assert n.sig[25] == storona and n0.sig[25] == storona
    malo = vol(b25=1500.0)
    assert abs(z_ruchnoj(malo, 25, 10)) < 1.0
    assert not gotov(malo, close, OB).sig.any() and gotov(malo, close).sig[25] == storona
    assert np.array_equal(gotov(malo, close, OB).vyh, gotov(malo, close).vyh) and np.array_equal(n.vyh, n0.vyh)


def test_zakryt_pri_nulevom_obeme_nepolnom_okne_i_sigma_nol():
    spike = 1000.0 * np.exp(4)
    assert gotov(vol(b25=spike), DOWN, OB).sig[25] == 1
    assert not gotov(vol(b25=0.0), DOWN, {"okno": 10, "porog": 0.01}).sig.any()                        # объём бара 0
    assert not gotov(vol(b25=spike, b20=0.0), DOWN, OB).sig.any()                                       # нулевой объём в окне
    assert not gotov(vol(b25=spike), DOWN, {"okno": 30, "porog": 0.5}).sig.any()                         # до бара 25 только 25 баров, окно 30
    assert gotov(vol(b25=spike), DOWN, {"okno": 25, "porog": 5.0}).sig[25] == 1                          # ровно 25 прошлых баров — окно полное
    ploskij = np.full(40, 1000.0)
    ploskij[25] = spike
    assert not gotov(ploskij, DOWN, OB).sig.any()                                                       # σ окна = 0 — вход закрыт, хотя z «бесконечен»


def test_bar_t_ne_vhodit_v_okno_i_porog_vklyuchen():
    spike = vol(b25=1000.0 * np.exp(4))
    z = obem_z.z_ryad(spike, 10)[25]
    assert z == pytest.approx(z_ruchnoj(spike, 25, 10)) and z > 9.0                                     # с текущим баром в окне z ≤ (n−1)/√n ≈ 2,85
    assert gotov(spike, DOWN, {"okno": 10, "porog": z * 0.999}).sig[25] == 1
    assert not gotov(spike, DOWN, {"okno": 10, "porog": z * 1.001}).sig.any()


@pytest.mark.parametrize("okno", [5, 12, 30])
def test_z_ryad_nezavisimaya_formula(okno):
    v = np.exp(np.random.default_rng(2).normal(7.0, 0.8, 80))
    v[40] = 0.0
    z = obem_z.z_ryad(v, okno)
    for t in range(80):
        okno_ok = t >= okno and 0.0 not in v[t - okno:t + 1]
        if okno_ok:
            assert z[t] == pytest.approx(z_ruchnoj(v, t, okno), rel=1e-6), t
        else:
            assert np.isnan(z[t]), t


def test_chestnost_budushchie_bary_ne_vlyayut_proshlyj_bar_vliyaet():
    v = np.exp(np.random.default_rng(4).normal(7.0, 0.8, 80))
    z = obem_z.z_ryad(v, 10)
    isporch = v.copy()
    isporch[41:] *= np.random.default_rng(5).uniform(0.2, 5.0, 39)
    assert np.array_equal(obem_z.z_ryad(isporch, 10)[:41], z[:41], equal_nan=True)
    proshlyj = v.copy()
    proshlyj[39] *= 3.0                                                       # контроль значимости: бар t − 1 меняет z_t
    assert obem_z.z_ryad(proshlyj, 10)[40] != z[40]
    assert np.array_equal(obem_z.z_ryad(proshlyj, 10)[:39], z[:39], equal_nan=True)


def test_mutanty_obem_z():
    """Мутанты: бар t в окне; нет защиты от σ = 0; нулевой объём как ln 1; условие не применяется к коротким. Каждый обязан изменить результат известных ответов выше."""
    spike = vol(b25=1000.0 * np.exp(4))
    ploskij = np.full(40, 1000.0)
    ploskij[25] = 1000.0 * np.exp(4)
    mm = K.mut(obem_z, "x.shift(1).values", "x.values")
    assert not (mm.z_ryad(spike, 10)[25] > 5.0) and obem_z.z_ryad(spike, 10)[25] > 9.0               # мутант ≤ 2,85, правка ≈ 10
    mm = K.mut(obem_z, "np.where(mx == mn, np.nan, sd)", "sd")
    assert mm.uslovie(ploskij, obem_z.ObemZ(10, 5.0))[25] and not obem_z.uslovie(ploskij, obem_z.ObemZ(10, 5.0))[25]
    mm = K.mut(obem_z, "lv[v > 0] = np.log(v[v > 0])", "lv[:] = np.log(np.maximum(v, 1.0))")
    v = spike.copy()
    v[20] = 0.0
    assert mm.uslovie(v, obem_z.ObemZ(10, 1.0))[25] and not obem_z.uslovie(v, obem_z.ObemZ(10, 1.0))[25]
    ms = K.mut(signaly, "ok = obem_z.uslovie(sg.v, d.obem_z)\n        cl, cs = cl & ok, cs & ok", "ok = obem_z.uslovie(sg.v, d.obem_z)\n        cl, cs = cl & ok, cs")
    malo = vol(b25=1500.0)
    assert gotov(malo, UP, OB, modul=ms).sig[25] == -1 and not gotov(malo, UP, OB).sig.any()
