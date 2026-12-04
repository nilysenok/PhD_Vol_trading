"""K5: вариант «до года Y» не смотрит ни в одну цену с датой ≥ первой сессии года Y (замечание 1 VERIFY_A2).
Синтетика, без сети. Три бумаги (три зерна), годы 2022 и 2023, обе стратегии."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import a_varianty

POLYA = ("open", "high", "low", "close", "volume")
ZERNA = (7, 11, 23)
GODA = (2022, 2023)


def sint(zerno):
    d = pd.bdate_range("2019-01-01", "2023-06-30")
    rng = np.random.default_rng(zerno)
    x = np.zeros(len(d))
    for i in range(1, len(d)):
        x[i] = 0.7 * x[i - 1] + rng.normal(0, 0.02)
    c = 100 * np.exp(x)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"ticker": "X", "date": d, "open": o, "high": np.maximum(o, c) * 1.005,
                         "low": np.minimum(o, c) * 0.995, "close": c, "volume": rng.lognormal(13, 0.5, len(d))})


def isportit(ceny, god, tolko_pervaya):
    """Все поля первой сессии года (или всех сессий года и позже) × exp(N(0; 0,5)) по строке."""
    z = ceny.copy()
    god_m = z["date"].dt.year >= god
    m = (z["date"] == z.loc[god_m, "date"].min()) if tolko_pervaya else god_m
    k = np.exp(np.random.default_rng(3).normal(0, 0.5, int(m.sum())))
    for c in POLYA:
        z.loc[m, c] = z.loc[m, c].values * k
    return z


def vybor(ceny, sid, god, okno="do_goda"):
    sbor = {}
    a = a_varianty._massivy("X", ceny)
    a_varianty._vyzvat(a_varianty.sdelat_funkciyu(okno, sbor), sid, a)
    return [(k["sp"], k["rm"], k["ep"], k["sharpe_okno"]) for k in sbor[god]["kombinacii"]]


def izmenilos(zerno, god, tolko_pervaya, okno="do_goda"):
    ceny = sint(zerno)
    return any(vybor(ceny, sid, god, okno) != vybor(isportit(ceny, god, tolko_pervaya), sid, god, okno)
               for sid in ("S1", "S2"))


@pytest.mark.parametrize("zerno", ZERNA)
@pytest.mark.parametrize("god", GODA)
@pytest.mark.parametrize("tolko_pervaya", (True, False))
def test_do_goda_vybor_goda_Y_ne_zavisit_ot_cen_goda_Y(zerno, god, tolko_pervaya):
    assert not izmenilos(zerno, god, tolko_pervaya)


def test_mutant_posledniy_bar_snova_smotrit_v_god_Y_lovitsya(monkeypatch):
    """Мутант: маска окна опять включает бар train_end-1, чья доходность берёт close первой сессии года Y.
    Порча одной первой сессии обязана менять выбор хотя бы в одной из шести клеток (зерно × год)."""
    monkeypatch.setattr(a_varianty, "STROKA_MASKA_NOVAYA", a_varianty.STROKA_MASKA)
    assert any(izmenilos(z, g, True) for z in ZERNA for g in GODA)


def test_vkl_god_porcha_pervoj_sessii_menyaet_vybor():
    """Контроль чувствительности: у варианта «как напечатано» порча первой сессии года Y меняет выбор года Y."""
    assert any(izmenilos(z, g, True, "vkl_god") for z in ZERNA for g in GODA)


def test_okno_konec_v_tablice_posledniya_cena_kotoruyu_smotrit_otbor():
    sbor = {}
    a = a_varianty._massivy("X", sint(7))
    a_varianty._vyzvat(a_varianty.sdelat_funkciyu("do_goda", sbor), "S1", a)
    assert sbor[2022]["okno_konec"] == pd.Timestamp("2021-12-31")   # close этого дня входит в lr предпоследнего бара
