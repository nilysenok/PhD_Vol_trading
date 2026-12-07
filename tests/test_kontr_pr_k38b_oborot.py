"""K38b: рублёвый оборот VTBR — делитель 5000 только на барах до консолидации (2024-07-15); после — объём в новых акциях, делителя нет.
Столбца `value` в собранных файлах нет (`sborka_dannyh.T.OHLCV`), поэтому граница — константа по дате."""
import inspect
import types

import numpy as np
import pytest

from moex_volatility.kontr.pravila import oborot

SUTKI = oborot.SUTKI
GR = int(oborot.KONSOLIDACIYA_NS)


def ryad(dni_ot_granicy, close=100.0, vol=10.0):
    """Ряд дневных баров: дни от границы (−3 … +2 → 3 дня до, 3 дня с границы); цена и объём постоянны."""
    t = np.array([GR + d * SUTKI for d in dni_ot_granicy], dtype=np.int64)
    return types.SimpleNamespace(t=t, craw=np.full(len(t), close), v=np.full(len(t), vol))


def test_granica_konsolidacii_data():
    assert oborot.KONSOLIDACIYA_VTBR == "2024-07-15"
    assert GR == np.datetime64("2024-07-15", "ns").astype(np.int64)


def test_delitel_do_granicy_i_net_posle():
    r = ryad([-3, -2, -1, 0, 1, 2])
    m = oborot._mediany(r, 1, 5000.0)                     # окно 1: мера дня j = оборот бара j−1
    ob = 100.0 * 10.0
    assert m[1:4] == pytest.approx([ob / 5000] * 3)       # бары −3, −2, −1 (до консолидации)
    assert m[4:7] == pytest.approx([ob] * 3)              # бары 0, +1, +2 (граница включена в «после»)


def test_bez_mnozhitelya_ne_menyaetsya():
    r = ryad([-3, -2, -1, 0, 1, 2])
    assert oborot._mediany(r, 1, 1.0)[1:] == pytest.approx([1000.0] * 6)


def test_mutant_postoyannyj_delitel_padaet():
    """Мутант (делитель на всех датах) даёт после границы оборот в 5000 раз меньше правильного — тест это ловит."""
    src = inspect.getsource(oborot._mediany)
    assert "np.where(ryad.t < KONSOLIDACIYA_NS, k, 1.0)" in src
    mut = src.replace("np.where(ryad.t < KONSOLIDACIYA_NS, k, 1.0)", "k").replace("def _mediany", "def _mediany_mut")
    ns = dict(vars(oborot))
    exec(mut, ns)
    r = ryad([-3, -2, -1, 0, 1, 2])
    verno = oborot._mediany(r, 1, 5000.0)
    mutant = ns["_mediany_mut"](r, 1, 5000.0)
    assert not np.allclose(verno[4:7], mutant[4:7])
    assert mutant[4] == pytest.approx(1000.0 / 5000)


def test_vtbr_ne_uhodit_v_konec_ranga_posle_konsolidacii():
    """После границы VTBR с тем же рублёвым оборотом, что у соседа, не наименьший (при постоянном делителе был бы наименьшим)."""
    r = ryad([0, 1, 2, 3])
    mera = np.array([[oborot._mediany(r, 1, 5000.0)[3], 1000.0 * 0.5]])      # VTBR против бумаги с оборотом в 2 раза меньше
    o = oborot.Oborot(60, 1, "niz")
    assert oborot.dopusk_dnej(mera, o)[0].tolist() == [False, True]
