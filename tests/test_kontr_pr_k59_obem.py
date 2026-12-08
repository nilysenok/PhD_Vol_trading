"""K59, `razryv_otkr.vchera_obem`: ρ = V(D−1) / M, M — медиана дневных объёмов за `okno` дней D−1−okno … D−2 (день D−1 в медиану не входит, объём дня D не используется); `maks` — ρ ≤ q, `min` — ρ ≥ q (границы включены);
M = 0, нехватка дней, нет объёма — сделки нет. 17 бумаг, история `HIST20`, D = 24; дневной объём дня d < 23 — 12 · (10 + d), дня D−1 = 23 — 12 · X, дня D — 12 · Y (`obem`)."""
import statistics

import numpy as np
import pytest

import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import vchera_obem as vo, vnutridnevnye as vn

Z = {"AFLT": -3.0}                       # сигнал AFLT в день D = 24; M (окно 20, дни 3…22) = 12 · 22,5 = 270


def obem(x, y=1000.0, nol=False):
    return lambda t, i, b: 0.0 if (nol and 3 <= i <= 22) else float(10 + i) if i < 23 else (x if i == 23 else y)


def storona(x, e, y=1000.0, nol=False, **vob):
    p = T.pravila(vchera_obem={"okno": 20, **vob})
    return T.sd17(T.dni17(Z), p, obem(x, y, nol), e=e).get("AFLT")


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("x,maks,min_", [(33.75, True, True),          # ρ = 1,5 точно: обе границы включены
                                          (34.0, False, True),          # ρ = 1,5111…
                                          (33.0, True, False)])         # ρ = 1,4667
def test_porog_maks_i_min_granicy_vklyucheny(e, x, maks, min_):
    assert (storona(x, e, maks=1.5) == 1.0) is maks
    assert (storona(x, e, min=1.5) == 1.0) is min_


@pytest.mark.parametrize("e", [0, 1])
def test_obem_dnya_D_ne_ispolzuetsya(e):
    for y in (0.0, 1.0, 1e9):
        assert storona(34.0, e, y=y, maks=1.5) is None and storona(34.0, e, y=y, min=1.5) == 1.0


@pytest.mark.parametrize("e", [0, 1])
def test_vchera_ne_vhodit_v_medianu(e):
    """X = 34: с медианой дней 3…22 ρ = 1,511 > 1,5 (maks — нет); если включить день D−1 в медиану (23,5), ρ = 1,447 — было бы да."""
    assert storona(34.0, e, maks=1.5) is None
    assert storona(34.0, e, maks=1.46) is None and storona(34.0, e, min=1.5) == 1.0


@pytest.mark.parametrize("e", [0, 1])
def test_M_nol_i_nehvatka_dnej_dayut_otsutstvie_sdelki(e):
    assert storona(5.0, e, nol=True, maks=1000.0) is None and storona(5.0, e, nol=True, min=0.001) is None
    assert storona(5.0, e, maks=1000.0) == 1.0                                         # контроль: при нормальной истории маленький вчерашний объём проходит
    assert T.sd17(T.dni17(Z), T.pravila(vchera_obem={"okno": 23, "maks": 1000.0}), obem(5.0), e=e) == {"AFLT": 1.0}      # дни 0…22 — ровно 23: хватает
    assert T.sd17(T.dni17(Z), T.pravila(vchera_obem={"okno": 24, "maks": 1000.0}), obem(5.0), e=e) == {}                 # дня −1 нет


def test_ryad_ro_raven_nezavisimoj_formule_cikla():
    rng = np.random.default_rng(42)
    dni = T.dni17()
    v = {i: rng.integers(1, 100) for i in range(len(dni["AFLT"]))}
    ist = T.istochnik(dni, lambda t, i, b: float(v[i]))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    for okno in (5, 8):
        rho = vo.otnoshenie(vh, d, okno)
        for k in range(len(v)):
            if k < okno + 1:
                assert np.isnan(rho[k]), (okno, k)
            else:
                m = statistics.median([12.0 * v[j] for j in range(k - 1 - okno, k - 1)])
                assert rho[k] == pytest.approx(12.0 * v[k - 1] / m, rel=1e-12), (okno, k)


def test_maska_pustoj_ryad_i_nan_obem():
    class Ryad:      # ряд без баров
        v = np.zeros(0)
    d = vn.Dni(type("R", (), {"n": 0, "t": np.zeros(0, dtype=np.int64), "c": np.zeros(0), "v": np.zeros(0)})())
    assert len(vo.maska(Ryad, d, vo.VcheraObem(5, maks=1.0))) == 0
