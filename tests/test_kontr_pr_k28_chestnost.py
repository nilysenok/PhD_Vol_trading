"""K28, G6: честность блоков. Порча баров бумаги после момента решения (`nochnoj`: после бара цены решения P — L(D) при «закрытии t», L₋₁(D) при «открытии t+1»; `razryv_otkr`: после первого бара
дня — O) и баров индекса дней ≥ D не меняет сигналов и входов дней ≤ D; контроль значимости — порча самого бара решения (и индекса D−1) их меняет. Случайные 10-минутные ряды, 60 дней по 12 баров."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import nochnoj, razryv_otkr, signaly, vnutridnevnye as vn

RYNOK = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 3}}
BLOKI = {"nochnoj": (nochnoj, K.nj(porog=1.0)), "razryv_otkr": (razryv_otkr, K.ro(porog=1.0))}


def sluchajnye_dni(seed, n=60, nb=12):
    rng, c, dni = np.random.default_rng(seed), 100.0, []
    for _ in range(n):
        d = []
        for i in range(nb):
            o = c * np.exp(rng.normal(0, 0.012 if i == 0 else 0.003))
            c = o * np.exp(rng.normal(0, 0.004))
            d.append((o, max(o, c) * 1.001, min(o, c) * 0.999, c))
        dni.append(d)
    return dni


def sluchajnyj_indeks(seed, n=60):
    return 1000.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


def portit(df, posle, umn=None, tol=None):
    """Копия баров: бары с позиционным номером > `posle` (или ровно `tol`) умножены на случайные множители 0,6…1,6."""
    d = df.copy()
    m = (np.arange(len(d)) > posle) if tol is None else (np.arange(len(d)) == tol)
    k = np.random.default_rng(1).uniform(0.6, 1.6, int(m.sum())) if umn is None else umn
    for c in ("open", "high", "low", "close"):
        d.loc[m, c] = d.loc[m, c].values * k
    return d


def schet(imya, df, idf, e, **kw):
    """(сигналы по дням (длинная [, короткая]), номера баров входа) блока на барах `df` и индексе `idf`."""
    modul, blok = BLOKI[imya]
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: idf, None)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    r = modul.Nochnoj(**blok) if imya == "nochnoj" else modul.RazryvOtkr(**blok)
    sig = modul.signal(vh, vn.Dni(vh), r, e) if imya == "nochnoj" else modul.signal(vh, vn.Dni(vh), r)
    sig = [sig] if imya == "nochnoj" else list(sig)
    x = K.baru(ist, K.pravila(imya, blok, **kw), modul, es=(e,))
    return [s.copy() for s in sig], x[3][e]["AFLT"][0][:, 0].astype(int).tolist()


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(BLOKI))
def test_porcha_barov_posle_resheniya_ne_menyaet_reshenij(imya, e):
    dni = sluchajnye_dni(11)
    df, idf = K.df_iz(dni), K.indeks_df(60)
    sig, vhody = schet(imya, df, idf, e)
    vh = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: idf, None).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    dk = next(k for k in range(15, 60) if any(s[k] for s in sig) and any(v // 12 == k for v in vhody))
    t = int(d.kon[dk]) - e if imya == "nochnoj" else int(d.nach[dk])        # бар цены решения
    assert sum(int(s.sum()) for s in sig) >= 3
    sig2, vhody2 = schet(imya, portit(df, t), idf, e)
    assert all(a[:dk + 1].tolist() == b[:dk + 1].tolist() for a, b in zip(sig, sig2))
    assert [v for v in vhody if v <= d.kon[dk]] == [v for v in vhody2 if v <= d.kon[dk]]
    sig3, _ = schet(imya, portit(df, 0, umn=1.5, tol=t), idf, e)                    # контроль значимости: порча самого бара решения
    assert any(a[dk] != b[dk] for a, b in zip(sig, sig3))


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(BLOKI))
def test_porcha_indeksa_dnya_d_i_pozzhe_ne_menyaet_reshenij(imya, e):
    """Фильтр рынка («выше средней 3 дней») на дне D смотрит индекс по D−1: порча индекса дней ≥ D входы не меняет; порча дня D−1 (индекс убран ниже средней) убирает вход дня D."""
    dni, ind = sluchajnye_dni(12), sluchajnyj_indeks(2)
    df = K.df_iz(dni)
    _, vhody = schet(imya, df, K.indeks_df(60, ind), e, **RYNOK)
    dk = next(v // 12 for v in vhody if v // 12 >= 15)
    assert len(vhody) >= 3
    gryaz = ind.copy()
    gryaz[dk:] *= np.random.default_rng(4).uniform(0.3, 3.0, 60 - dk)
    assert [v for v in schet(imya, df, K.indeks_df(60, gryaz), e, **RYNOK)[1] if v < 12 * (dk + 1)] == [v for v in vhody if v < 12 * (dk + 1)]
    zakryt = ind.copy()
    zakryt[dk - 1] = 0.01 * ind[dk - 1]
    assert not any(v // 12 == dk for v in schet(imya, df, K.indeks_df(60, zakryt), e, **RYNOK)[1])
