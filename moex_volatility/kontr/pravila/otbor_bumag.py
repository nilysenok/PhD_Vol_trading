"""K13: отбор бумаг и параметров. Всё, что выбирается для года Y, — только по данным до конца Y−1 (`okno`).

- `okno(Y, let, nachalo)` — границы окна отбора [max(1 янв Y−let, nachalo), 31 дек Y−1].
- `vybor_goda` — комбинация параметров (постоянные / одни на все бумаги / свои) и список торгуемых бумаг (прибыльность на окне).
- `maska_n_sil` — «каждый момент торгуют только N бумаг с самым сильным сигналом»: ранг по закрытым барам одного момента времени.
"""
import numpy as np
import pandas as pd

from .. import metriki


def okno(god, let, nachalo=None):
    """(начало, конец) окна отбора для года god: конец — последний день года god−1 (год god в окно не входит)."""
    a = pd.Timestamp(year=god - let, month=1, day=1)
    if nachalo is not None:
        a = max(a, pd.Timestamp(nachalo))
    return a, pd.Timestamp(year=god - 1, month=12, day=31)


def _srez(dni, net, a, b):
    m = (dni >= np.datetime64(a, "D")) & (dni <= np.datetime64(b, "D"))
    return dni[m], net[m]


def kriterij(net, nazvanie):
    net = np.asarray(net, dtype=float)
    if nazvanie == "summa":
        return float(net.sum()) if len(net) else float("-inf")
    return metriki.sharpe(net) if len(net) >= 2 else float("-inf")


def _luchshij(znacheniya):
    """Индекс максимума; при равенстве — первый (порядок сетки)."""
    return int(np.argmax(np.asarray(znacheniya, dtype=float)))


def vybor_goda(fr, bumagi, nk, q, otbor, god, nachalo_okna=None):
    """Выбор на год god по свободным прогонам fr[(тикер, ci)] = (дни, net дня).

    q — Parametry (режим, критерий, окно), otbor — Otbor. Возвращает {тикер: ci | None} (None — не торгуется).
    """
    a, b = okno(god, q.okno_let, nachalo_okna)
    sr = {k: _srez(d, n, a, b) for k, (d, n) in fr.items()}
    if q.rezhim == "postoyannye" or nk == 1:
        kombo = {t: 0 for t in bumagi}
    elif q.rezhim == "odni_na_vse":
        znach = []
        for ci in range(nk):
            vse = pd.concat([pd.Series(sr[(t, ci)][1], index=sr[(t, ci)][0]) for t in bumagi], axis=1).fillna(0.0)
            znach.append(kriterij(vse.mean(axis=1).values, q.kriterij))
        kombo = {t: _luchshij(znach) for t in bumagi}
    else:
        kombo = {t: _luchshij([kriterij(sr[(t, ci)][1], q.kriterij) for ci in range(nk)]) for t in bumagi}
    if otbor.pribylnost is not None:
        a2, b2 = okno(god, otbor.pribylnost.okno_let, nachalo_okna)
        for t in bumagi:
            d, n = _srez(*fr[(t, kombo[t])], a2, b2)
            if not (float(n.sum()) > otbor.pribylnost.min_summa):
                kombo[t] = None
    return kombo


def maska_n_sil(vremena, signaly, sily, diapazony, n):
    """Допуск входов по силе сигнала. Для каждой бумаги k: массивы времён, сигналов (int8) и силы по всем барам, диапазон [a, b).

    В каждый момент времени среди бумаг с ненулевым сигналом допущены n самых сильных; при равенстве — раньше в порядке списка.
    Возвращает список bool-массивов длины баров бумаги (True вне диапазона — не используется). n=None — всё допущено.
    """
    if n is None:
        return [np.ones(len(t), dtype=bool) for t in vremena]
    chasti = [np.asarray(t)[a:b] for t, (a, b) in zip(vremena, diapazony)]
    T = np.unique(np.concatenate(chasti)) if chasti else np.array([], dtype=np.int64)
    S = np.full((len(T), len(vremena)), -np.inf)
    idx = []
    for k, ((a, b), sg, sl) in enumerate(zip(diapazony, signaly, sily)):
        i = np.searchsorted(T, np.asarray(vremena[k])[a:b])
        idx.append(i)
        aktiv = np.asarray(sg)[a:b] != 0
        S[i[aktiv], k] = np.asarray(sl)[a:b][aktiv]
    poryadok = np.argsort(-S, axis=1, kind="stable")[:, :n]
    dopusk = np.zeros(S.shape, dtype=bool)
    np.put_along_axis(dopusk, poryadok, True, axis=1)
    dopusk &= np.isfinite(S)
    out = []
    for k, ((a, b), t) in enumerate(zip(diapazony, vremena)):
        m = np.ones(len(t), dtype=bool)
        m[a:b] = dopusk[idx[k], k]
        out.append(m)
    return out
