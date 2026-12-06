"""K24, G3: сигнал недели — один раз, в день известности; `max_bar` — в днях; выход `z` — по последнему известному недельному бару (состояние до следующего
известного бара); исполнение дневное (оба варианта). Мутанты: «`max_bar` в неделях», «сигнал недели переносится на следующие дни» — ловятся."""
import numpy as np
import pytest

import kontr_pr_k24 as K
from moex_volatility.kontr.pravila import avtomat, nedelya, signaly


def schet(p, e=0, df_ind=None, comm=0.0005):
    df, ind = df_ind or K.sintetika(400, seed=1)
    ist = K.istochnik(df, ind)
    nab = signaly.gotovit(ist, K.T, "S1", p)
    pos, _, _, tr = avtomat.zapusk(nab, np.ones(len(nab.c), bool), 0, len(nab.c), avtomat.parametry(p, e, comm, zakr=False, yakor=False))
    kp = nedelya.postroit(ist.ryad("1d", "osnovnaya", K.T), ist.indeks("1d", "osnovnaya", "fajl"))[2]
    return ist, nab, pos, tr, kp


def serii(pos):
    """Длины непрерывных серий ненулевой позиции."""
    m = np.r_[0, (pos != 0).astype(int), 0]
    d = np.diff(m)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("max_bar", [2, 3])
def test_max_bar_v_dnyah(e, max_bar):
    p = K.pravila(vyhod={"srednyaya": {"tip": "net"}, "max_bar": max_bar})
    _, nab, pos, tr, _ = schet(p, e)
    dl = serii(pos)
    assert len(dl) >= 8 and (dl == max_bar).all(), (e, max_bar, dl)              # каждая позиция держится ровно max_bar дневных баров
    assert len(tr) == len(dl)


def test_mutant_max_bar_v_nedelyah_lovitsya(monkeypatch):
    """Мутант: max_bar умножен на 5 (недели вместо дней) — серии 15 баров вместо 3."""
    ish = avtomat.parametry

    def mut(p, e, comm, zakr, yakor):
        v = ish(p, e, comm, zakr, yakor)
        v[4] *= 5
        return v
    monkeypatch.setattr(avtomat, "parametry", mut)
    with pytest.raises(AssertionError):
        test_max_bar_v_dnyah(0, 3)


def test_signal_tolko_v_den_izvestnosti_i_odin_raz():
    p = K.pravila(vyhod={"srednyaya": {"tip": "net"}, "max_bar": 3})
    _, nab, pos, tr, kp = schet(p)
    nz = np.flatnonzero(nab.sig)
    assert len(nz) >= 10 and set(nz.tolist()) <= set(kp.tolist())
    sila = np.flatnonzero(nab.sila)
    assert set(sila.tolist()) <= set(kp.tolist())               # сила (для отбора N) тоже только в день известности


def test_mutant_signal_perenositsya_na_dni_nedeli_lovitsya(monkeypatch):
    """Мутант: zav всегда True — решение недели повторяется на следующих днях до новой недели."""
    ish = nedelya.otobrazhenie
    monkeypatch.setattr(nedelya, "otobrazhenie", lambda n, kpos: (ish(n, kpos)[0], np.ones(n, dtype=bool)))
    with pytest.raises(AssertionError):
        test_signal_tolko_v_den_izvestnosti_i_odin_raz()


def test_vyhod_z_po_poslednemu_izvestnomu_nedelnomu_baru():
    p = K.pravila(okno=8, porog=1.0, vyhod={"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 100})
    df, ind = K.sintetika(400, seed=1)
    ist, nab, pos, tr, kp = schet(p, 0, (df, ind))
    ozh = K.nedelnye_pandas(df, ind["datetime"])
    z = K.z_pandas(ozh["close"].values, 8)
    n = len(df)
    ozh_vyh = np.zeros(n, dtype=bool)
    nedelya_izv = np.searchsorted(df["datetime"].values, ozh["izv"].values)         # позиции дней известности (независимо от nedelya.py)
    for i in range(n):
        j = np.searchsorted(nedelya_izv, i, side="right") - 1
        ozh_vyh[i] = j >= 0 and not np.isnan(z[j]) and abs(z[j]) < 0.5
    assert np.array_equal(nab.vyh, ozh_vyh) and ozh_vyh.sum() > 5 and (~ozh_vyh).sum() > 5
    vyhody = np.flatnonzero((pos[:-1] != 0) & (pos[1:] == 0)) + 1                # бар, на закрытии которого позиция закрыта
    assert len(vyhody) >= 5 and set(vyhody.tolist()) <= set(kp.tolist())          # выход «к средней» — только в дни известности (состояние меняется только там)
