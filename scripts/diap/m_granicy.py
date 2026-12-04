"""M1: показатели каждой конфигурации сетки за 2022–2025 (одна конфигурация на всех бумагах) и потолки.
Формулы — те же, что у l7_ocenka.ocenit (l2_yadro.per_ticker_stats, finish, metrics); комиссия 0,05 %. Сверка с ocenit — тест.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import l2_yadro as Y  # noqa: E402
import l7_ocenka as O  # noqa: E402
import m_yadro as YD  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

NACHALO_OCENKI = pd.Timestamp("2022-01-03")
KOLONKI6 = ["sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct",
            "dolya_pribylnyh_dnej_pct"]


def okno_pechati(kesh, t, konec=O.P1_END):
    """[a, b): бары с датами 03.01.2022…30.12.2025 включительно (период печати)."""
    d = kesh.daty(t)
    return data_v_indeks(d, NACHALO_OCENKI), int(np.searchsorted(d, np.datetime64(konec.date(), "D"), side="right"))


def _kalendar(kesh, rf, tikery):
    oknas = {t: okno_pechati(kesh, t) for t in tikery}
    union = np.unique(np.concatenate([kesh.daty(t)[a:b] for t, (a, b) in oknas.items()]))
    idx = pd.DatetimeIndex(union)
    kal = np.ones(len(idx))
    kal[1:] = (idx[1:] - idx[:-1]).days
    kol = {t: np.searchsorted(union, kesh.daty(t)[a:b]).astype(np.int64) for t, (a, b) in oknas.items()}
    return oknas, rf.reindex(idx).ffill().bfill().values, kal, kol


def pokazateli_konfigov(kesh, s, rf, cfgs, comm=Y.COMM, razmer_porcii=20000, po_bumagam=False):
    """(len(cfgs), 6) показатели портфеля 17 бумаг при ОДНОЙ конфигурации на всех; po_bumagam=True — ещё
    (бумага → (len(cfgs), 6)) для каждой бумаги отдельно (портфель из одной бумаги). Столбцы — KOLONKI6."""
    tikery = kesh.tikery
    oknas, rf_god, kal, kol = _kalendar(kesh, rf, tikery)
    w = len(rf_god)
    cfgs = np.asarray(cfgs)
    itog, tk6 = np.zeros((len(cfgs), 6)), {t: np.zeros((len(cfgs), 6)) for t in tikery} if po_bumagam else None
    for i0 in range(0, len(cfgs), razmer_porcii):
        ch = cfgs[i0:i0 + razmer_porcii]
        an, aa, ap = np.zeros((len(ch), w)), np.zeros((len(ch), w)), np.zeros((len(ch), 5))
        for t in tikery:
            a, b = oknas[t]
            pos, index = kesh.poz(s, t)
            P = np.ascontiguousarray(np.asarray(pos)[index[ch], a:b])
            tn, ta, tp = np.zeros((len(ch), w)), np.zeros((len(ch), w)), np.zeros((len(ch), 5))
            YD.nakopit_bumagu(P, kesh.lr(t)[a:b], comm, kol[t], tn, ta, tp)
            an += tn
            aa += ta
            ap += tp
            if po_bumagam:
                tk6[t][i0:i0 + len(ch)] = _sobrat6(YD.sharpe_portfelya(tn, ta, rf_god, kal, 1), tp, 1)
        itog[i0:i0 + len(ch)] = _sobrat6(YD.sharpe_portfelya(an, aa, rf_god, kal, len(tikery)), ap, len(tikery))
    return (itog, tk6) if po_bumagam else itog


def _sobrat6(sh, ap, nb):
    return np.column_stack([sh, ap[:, 0] / nb, ap[:, 1] / nb, ap[:, 2] / nb, -ap[:, 3] / nb, ap[:, 4] / nb])


def kvantili(x):
    """Среднее, медиана, квантили 5/25/75/95 %, доля положительных."""
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"srednee": float(x.mean()), "mediana": float(q[2]), "q05": float(q[0]), "q25": float(q[1]),
            "q75": float(q[3]), "q95": float(q[4]), "dolya_polozh": float((x > 0).mean())}


def luchshie_po_bumage(kesh, s, t, k, comm=Y.COMM):
    """k лучших конфигураций бумаги по торговому Шарпу в периоде печати (задним числом — потолок); ничья — меньший номер."""
    a, b = okno_pechati(kesh, t)
    pos, index = kesh.poz(s, t)
    st = YD.statistiki_okna(np.asarray(pos), kesh.lr(t), kesh.god_id(t), a, b, comm)
    sc = YD.ocenki(st, b - a, "sharp")[0][index]
    return [int(c) for c in np.lexsort((np.arange(len(sc)), -sc))[:k]]


def itog_pozicij(kesh, s, cfg_po_bumage, i_start_data=NACHALO_OCENKI):
    """{бумага: (i0, int8)}: постоянные конфигурации (список на бумагу, голосование) с 03.01.2022 до 03.02.2026."""
    from m_otbor import golos
    res = {}
    for t, cfgs in cfg_po_bumage.items():
        i0 = data_v_indeks(kesh.daty(t), i_start_data)
        pos, index = kesh.poz(s, t)
        res[t] = (i0, golos(np.asarray(pos)[[index[c] for c in cfgs], i0:]))
    return res
