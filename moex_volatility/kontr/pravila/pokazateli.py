"""K13: бары → дневные ряды → шесть показателей (функции `metriki.py`), корреляция, таблица бумаг, Шарп по годам.

Определения — PRAVILA_2.md, «Определения показателей»: net дня = сумма net баров дня (доходность позиции минус комиссия); день — дата
бара, в котором доход реализован; «день в позиции» = в этот день был бар с ненулевой позицией на конец или с ненулевым net; позиция дня
для экспозиции = средняя |позиция| по барам дня. Портфель 1/17 на объединении дат, отсутствующая дата бумаги = 0 (как `portfel_e`).
`razmetka="stroka"` — только для якоря к `portfel_e`: строка бара t = переход t→t+1 (доход следующего бара, комиссия бара t), дата строки — бар t.
"""
import numpy as np
import pandas as pd

from .. import metriki

KLYUCHI = ("sharpe_izbytochnyj", "dohodnost_pct", "ekspoziciya_pct", "sdelok_v_god", "prosadka_pct", "pribylnyh_pct")
EPS_POZ = 1e-12


def dnevnoj(t_ns, pos, gross, kom, a, b, razmetka="realizaciya"):
    """Дневные ряды бумаги по барам [a, b): {'dni': datetime64[D], 'net', 'q' (|позиция| для metriki), 'poz'}."""
    net = np.asarray(gross, float) - np.asarray(kom, float)
    if razmetka == "stroka":
        net = np.r_[np.asarray(gross, float)[1:], 0.0] - np.asarray(kom, float)
    dni_b = np.asarray(t_ns)[a:b].astype("datetime64[ns]").astype("datetime64[D]")
    dni, obr = np.unique(dni_b, return_inverse=True)
    k = len(dni)
    s_net = np.bincount(obr, weights=net[a:b], minlength=k)
    ap = np.abs(np.asarray(pos, float)[a:b])
    s_pos = np.bincount(obr, weights=ap, minlength=k) / np.maximum(np.bincount(obr, minlength=k), 1)
    est = np.bincount(obr, weights=(ap > 0).astype(float), minlength=k) > 0
    if razmetka != "stroka":
        est |= np.bincount(obr, weights=(net[a:b] != 0).astype(float), minlength=k) > 0
    q = np.where(est & (s_pos == 0), EPS_POZ, s_pos)
    return {"dni": dni, "net": s_net, "q": q, "poz": s_pos}


def portfel_ryadov(ryady, bumagi, stavka_fn):
    """ryady: {тикер: dnevnoj(...)}. Возвращает (портфель DataFrame metriki.portfel, список metriki_bumagi по бумагам)."""
    seriya = {t: pd.Series(ryady[t]["net"], index=pd.DatetimeIndex(ryady[t]["dni"])) for t in bumagi}
    abspos = {t: pd.Series(np.abs(ryady[t]["poz"]), index=pd.DatetimeIndex(ryady[t]["dni"])) for t in bumagi}
    daty = pd.DatetimeIndex(sorted(set().union(*[s.index for s in seriya.values()])))
    nw = pd.DataFrame({t: seriya[t].reindex(daty) for t in bumagi})
    pw = pd.DataFrame({t: abspos[t].reindex(daty) for t in bumagi})
    rf, kr = stavka_fn(daty)
    port = metriki.portfel(nw, pw, np.asarray(rf, float), np.asarray(kr, float))
    met = [metriki.metriki_bumagi(ryady[t]["q"], ryady[t]["net"]) for t in bumagi]
    return port, met


def shest(port, met):
    """Шесть показателей: Шарп портфеля избыточный; остальные пять — средние по бумагам."""
    v = {"sharpe_izbytochnyj": metriki.pokazateli_portfelya(port)["sharpe_izbytochnyj"]}
    for k in KLYUCHI[1:]:
        v[k] = float(np.mean([m[k] for m in met]))
    return v


def po_godam(port):
    """Избыточный Шарп портфеля по календарным годам: {год: значение} (годы с менее чем 2 днями пропускаются)."""
    out = {}
    for g in sorted(set(port.index.year)):
        s = port[port.index.year == g]
        if len(s) >= 2 and np.std(s["total_ret"], ddof=1) > 0:
            out[int(g)] = metriki.pokazateli_portfelya(s)["sharpe_izbytochnyj"]
    return out


def chislo_sdelok(sdelki, n_chlenov=1):
    """Число сделок: у обычного варианта целое; у ансамбля (K18) — сделки всех членов / число членов, без округления."""
    return int(len(sdelki)) if n_chlenov == 1 else len(sdelki) / n_chlenov


def sdelki_itogi(sdelki, n_chlenov=1):
    """(число сделок, средняя сделка до комиссии %, после комиссии %) по массиву сделок (k, 4); у ансамбля — массив сделок всех членов."""
    if len(sdelki) == 0:
        return 0, 0.0, 0.0
    do = float(np.mean(sdelki[:, 2])) * 100
    return chislo_sdelok(sdelki, n_chlenov), do, float(np.mean(sdelki[:, 2] - sdelki[:, 3])) * 100
