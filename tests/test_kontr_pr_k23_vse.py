"""K23, G1: группировка `gruppy/vse.csv` (17 бумаг в одной группе `vse`) и `otnositelno_gruppy` с ней — x = Σ (r_t − среднее r_t остальных 16 бумаг). Известный ответ —
циклами по датам (независимо от кода); мутант «корзина включает саму бумагу» ловится; ошибки загрузки новых баз. Синтетика, сети нет."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import novye_bazy, signaly, variant
from test_kontr_pr_k21_baza import VYH, kadry, pr, ryad_cen, z_ruchnoj

BUM = list(novye_bazy.gruppirovka("otrasli"))


def bary17(n=130):
    return {t: kadry(ryad_cen(10 + i, n, 0.012)) for i, t in enumerate(BUM)}


def ist17(bary, n=130):
    return signaly.Istochnik(lambda tf: bary, lambda tf: kadry(ryad_cen(99, n, 0.008, 1000.0)))


def x_korzina_ruchnoj(bary, tiker):
    """d_t = r_t − среднее r_t остальных бумаг, у которых бар t есть (циклами по датам); x — накопленная сумма d."""
    r = {t: pd.Series(np.r_[np.nan, np.diff(np.log(df["close"].values))], index=pd.DatetimeIndex(df["datetime"])) for t, df in bary.items()}
    x, s = np.full(len(r[tiker]), np.nan), 0.0
    for i, dt in enumerate(r[tiker].index):
        drugie = [r[t].get(dt, np.nan) for t in bary if t != tiker]
        drugie = [q for q in drugie if not np.isnan(q)]
        if drugie and not np.isnan(r[tiker].iloc[i]):
            s += r[tiker].iloc[i] - sum(drugie) / len(drugie)
            x[i] = s
    return x


def test_vse_csv_17_bumag_odna_gruppa():
    g = novye_bazy.gruppirovka("vse")
    assert set(g) == set(variant.BUMAGI) == set(novye_bazy.gruppirovka("otrasli")) and len(g) == 17 and set(g.values()) == {"vse"}
    assert novye_bazy.sosedi("vse", "SBER") == [t for t in BUM if t != "SBER"] and len(novye_bazy.sosedi("vse", "SBER")) == 16
    assert not novye_bazy.parnaya("vse") and novye_bazy.parnaya("pary") and not novye_bazy.parnaya("otrasli")


def _x_vse(bary, tiker="SBER"):
    ist = ist17(bary)
    return novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", tiker), tiker, pr("otnositelno_gruppy", vhod={"gruppy": "vse"}))


def test_vse_otnositelno_gruppy_znanyj_otvet_i_signaly():
    bary = bary17()
    ozh = x_korzina_ruchnoj(bary, "SBER")
    assert np.allclose(_x_vse(bary), ozh, rtol=1e-9, atol=1e-12, equal_nan=True)
    n = signaly.gotovit(ist17(bary), "SBER", "S1", pr("otnositelno_gruppy", vhod={"gruppy": "vse"}))
    zr = z_ruchnoj(ozh, 10)
    assert np.array_equal(n.sig, np.where(zr < -1.0, 1, np.where(zr > 1.0, -1, 0)).astype(np.int8)) and (n.sig != 0).sum() > 10


def test_vse_u_odnogo_soseda_net_bara_sredneye_po_ostavshimsya():
    bary = bary17()
    bary["MOEX"] = bary["MOEX"].drop(index=[50, 51]).reset_index(drop=True)
    assert np.allclose(_x_vse(bary), x_korzina_ruchnoj(bary, "SBER"), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_vse_mutant_korzina_vklyuchaet_samu_bumagu_pojman(monkeypatch):
    bary = bary17()
    assert np.allclose(_x_vse(bary), x_korzina_ruchnoj(bary, "SBER"), equal_nan=True)
    ish = novye_bazy.sosedi
    monkeypatch.setattr(novye_bazy, "sosedi", lambda imya, t: [t] + ish(imya, t))
    assert not np.allclose(_x_vse(bary), x_korzina_ruchnoj(bary, "SBER"), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_vse_bumaga_ne_iz_gruppy_net_signala():
    bary = {**bary17(), "ZZZZ": kadry(ryad_cen(5, 130, 0.01))}
    n = signaly.gotovit(ist17(bary), "ZZZZ", "S1", pr("otnositelno_gruppy", vhod={"gruppy": "vse"}))
    assert not n.sig.any() and np.isnan(n.zz).all()


# --- ошибки загрузки новых баз -------------------------------------------------------------------------------------------------------

def slovar(baza, **vhod):
    s = {"vhod": {"okno": 10, "porog": 1.0, "baza": baza, **vhod}, "vyhod": VYH}
    return {"id": "t", "S1": s, "S2": s}


@pytest.mark.parametrize("baza", ["ostatok_beta_gruppy", "ostatok_dva"])
def test_oshibki_zagruzki_novyh_baz(baza):
    variant.iz_slovarya(slovar(baza, gruppy="otrasli"))
    variant.iz_slovarya(slovar(baza, gruppy="vse", beta_okno=100))
    for plokho in (dict(gruppy="pary"),                                   # группировка из пар
                   dict(),                                                 # группировка не названа
                   dict(gruppy="net_takoj"), dict(gruppy="../otrasli"),   # неизвестная; имя не из букв/цифр/_
                   dict(gruppy="otrasli", beta_okno=59), dict(gruppy="otrasli", beta_okno=501)):
        with pytest.raises(variant.VariantOshibka):
            variant.iz_slovarya(slovar(baza, **plokho))


def test_beta_okno_i_gruppy_tolko_u_svoih_baz():
    variant.iz_slovarya(slovar("otnositelno_gruppy", gruppy="vse"))
    for baza, kw in (("ostatok_beta", dict(gruppy="vse")), ("cena", dict(beta_okno=100)), ("otnositelno_gruppy", dict(gruppy="vse", beta_okno=100)),
                     ("dohodnost", dict(gruppy="vse"))):
        with pytest.raises(variant.VariantOshibka):
            variant.iz_slovarya(slovar(baza, **kw))


def test_novye_bazy_vhodyat_v_hesh_i_opisanie():
    a = variant.hesh(variant.iz_slovarya(slovar("ostatok_beta_gruppy", gruppy="vse")))
    assert len({a, variant.hesh(variant.iz_slovarya(slovar("ostatok_beta_gruppy", gruppy="otrasli"))),
                variant.hesh(variant.iz_slovarya(slovar("ostatok_dva", gruppy="otrasli"))),
                variant.hesh(variant.iz_slovarya(slovar("ostatok_dva", gruppy="otrasli", beta_okno=100))),
                variant.hesh(variant.iz_slovarya(slovar("otnositelno_gruppy", gruppy="vse")))}) == 5
    assert "ostatok_dva" in variant.DOPUSTIMO["vhod.baza"] and "vse" in variant.DOPUSTIMO["vhod.gruppy"]
