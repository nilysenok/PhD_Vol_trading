"""K24, G1: недельный бар (open/high/low/close/volume) и z по независимой формуле pandas; мутант «в неделю входят дни следующей недели» ловится.
Праздники в календаре есть (выпавшие дни пятницы), чтобы недели были неполными."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k24 as K
from moex_volatility.kontr.pravila import indikatory as ik, nedelya, signaly


def dannye():
    df, ind = K.sintetika(400, seed=3)
    drop = [i for i in range(4, 400, 37)]                       # выпавшие дни (в том числе пятницы) — общие для бумаги и индекса
    df, ind = df.drop(index=drop).reset_index(drop=True), ind.drop(index=drop).reset_index(drop=True)
    return df, ind


def proverka(df, ind):
    ist = K.istochnik(df, ind)
    vh = ist.ryad("1d", "osnovnaya", K.T)
    w, _, kp = nedelya.postroit(vh, ist.indeks("1d", "osnovnaya", "fajl"))
    ozh = K.nedelnye_pandas(df, ind["datetime"])
    assert len(w) == len(ozh) > 50
    for k in ("open", "high", "low", "close", "volume"):
        assert np.allclose(w[k].values, ozh[k].values), k
    assert (vh.t[kp] == ozh["izv"].values.astype("datetime64[ns]").astype(np.int64)).all()
    return ist, ozh


def test_nedelnyj_bar_raven_pandas():
    df, ind = dannye()
    proverka(df, ind)


def test_z_i_sigma_nedelnogo_ryada_po_nezavisimoj_formule():
    df, ind = dannye()
    ist, ozh = proverka(df, ind)
    p = K.pravila(okno=8, porog=1.0)
    nab = signaly.gotovit(ist, K.T, "S1", p)
    z = K.z_pandas(ozh["close"].values, 8)
    vh = ist.ryad("1d", "osnovnaya", K.T)
    izv = np.searchsorted(vh.t, ozh["izv"].values.astype("datetime64[ns]").astype(np.int64))
    assert np.allclose(nab.zz[izv[8:]], z[8:], equal_nan=False)            # в день известности z дня = z недели
    j = izv[20] + 1
    assert np.isclose(nab.zz[j], z[20]) and (nab.zz[izv[20]:izv[21]] == nab.zz[izv[20]]).all()      # между днями известности z не меняется (состояние)
    assert (nab.sig[izv[8:]] != 0).any() and (nab.sig != 0).sum() == (nab.sig[izv] != 0).sum()      # сигналы есть и только в дни известности
    assert (np.abs(z[8:]) > 1.0).sum() >= 10                                  # контроль: порог пересекается заметно часто


def test_mutant_dni_sleduyushchej_nedeli_lovitsya(monkeypatch):
    df, ind = dannye()
    proverka(df, ind)
    monkeypatch.setattr(nedelya, "dni_izvestnosti", K.mutant_sled_nedelya)
    with pytest.raises(AssertionError):
        proverka(df, ind)


def test_bar_ne_zavisit_ot_dnej_posle_dnya_izvestnosti():
    """Порча баров бумаги строго после дня известности недели не меняет ни её бар, ни z."""
    df, ind = dannye()
    ist, ozh = proverka(df, ind)
    w0 = nedelya.postroit(ist.ryad("1d", "osnovnaya", K.T), ist.indeks("1d", "osnovnaya", "fajl"))[0]
    d = df.copy()
    izv = pd.Timestamp(ozh["izv"].iloc[30])
    posle = d["datetime"] > izv
    d.loc[posle, ["open", "high", "low", "close"]] *= 1.7
    ist2 = K.istochnik(d, ind)
    w1 = nedelya.postroit(ist2.ryad("1d", "osnovnaya", K.T), ist2.indeks("1d", "osnovnaya", "fajl"))[0]
    assert np.allclose(w0["close"].values[:31], w1["close"].values[:31]) and not np.allclose(w0["close"].values[31:], w1["close"].values[31:])
    assert ik.sma(w0["close"].values, 5)[4] == ik.sma(w1["close"].values, 5)[4]
