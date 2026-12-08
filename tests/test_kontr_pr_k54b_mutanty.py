"""K54b, мутанты подключения: подложенные ошибки в копию `pokazateli_schet` / блока / `vnutridnevnye` (`kontr_pr_k25.mutirovat`); каждый мутант обязан давать результат общего счёта, отличный от настоящего,
на сценарии с известным ответом (настоящий — верный: `test_kontr_pr_k54b_schet`). Мутантов шесть: блок не вызван (оба блока), исполнения перепутаны (оба), дневной блок посчитан как внутридневной, экспозиция одного дня. Сети и данных нет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k54 as T
import kontr_pr_k54b as B
from moex_volatility.kontr.pravila import pokazateli_schet as ps, polosa_den, vnutridnevnye as vn
from test_kontr_pr_k54_chas import D0, dolgaya
from test_kontr_pr_k54_den import DL

VYZOV = "return blok.baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb)"
SCEN = {"polosa_chas": lambda: (B.var_chas(), T.istochnik([D0, dolgaya()])),
        "polosa_den": lambda: (B.var_den(dividendy=True), K.istochnik([K.pl(c) for c in DL], K.vyplaty((7, 3.0))))}


def snimok(imya, schitat=None):
    """Сделки и экспозиция по дням S2 для обоих исполнений (при ошибке счёта — «oshibka»)."""
    v, ist = SCEN[imya]()
    try:
        rez = B.schet(v, ist, schitat=schitat)
    except Exception as err:          # мутант, роняющий счёт, пойман так же, как и отличающийся результат
        return "oshibka", type(err).__name__
    return [(rez[e].S2.sdelki.round(12).tolist(), rez[e].S2.ryady["AFLT"]["poz"].round(12).tolist()) for e in (0, 1)]


@pytest.mark.parametrize("imya", sorted(SCEN))
def test_nastoyashchij_schet_daet_sdelku(imya):
    s = snimok(imya)
    assert s[0][0] and s[1][0] and s[0][1] != s[1][1]


@pytest.mark.parametrize("imya", sorted(SCEN))
def test_mutant_blok_ne_vyzvan(imya):
    m = K.mut(ps, f", shok, polosa_chas, polosa_den):", ", shok):")
    assert snimok(imya, m) != snimok(imya)


@pytest.mark.parametrize("imya", sorted(SCEN))
def test_mutant_ispolneniya_pereputany(imya):
    m = K.mut(ps, VYZOV, "return (lambda x: tuple({e: y[1 - e] for e in y} for y in x))(blok.baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb))")
    assert snimok(imya, m) != snimok(imya)


def test_mutant_dnevnoj_blok_kak_vnutridnevnoj(monkeypatch):
    m = K.mut(polosa_den, "j = vyhod(vh, d, k, s, r, pe, R3, srednyaya)", "j = k")          # выход на закрытии дня сигнала
    monkeypatch.setattr(ps, "polosa_den", m)
    assert snimok("polosa_den") != SNIMOK_DEN


def test_mutant_ekspoziciya_odnogo_dnya(monkeypatch):
    m = K.mut(vn, "pos[ie:(n if ix is None else ix)] = w * s", "pos[ie:ie + 1] = w * s")
    monkeypatch.setattr(vn, "raschet", m.raschet)
    s = snimok("polosa_den")
    assert s != SNIMOK_DEN and not np.allclose(s[0][1], SNIMOK_DEN[0][1])


SNIMOK_DEN = snimok("polosa_den")
