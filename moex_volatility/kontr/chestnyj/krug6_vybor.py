"""K10, круг 6: выбор комбинаций Q01–Q07 для клетки (стратегия, бумага, год Y, исполнение). Определения — KRUG_6_opredeleniya.md.

Результат, как у `krug3_vybor.rezultat`: {'ks': индексы по рангу, 'ocenki': оценки, 'rezerv': None, 'top10': список для наборов до 50}; Q07 — ещё 'procent'.
Окна — только через `krug_okno.pravilo_okna` (год Y−1 без последней сессии = окно «n = 1»); Шарп окна — `krug_okno.sharpe_vektor` (округлён до 9 знаков).
Ничьи — меньший индекс комбинации (`argsort(-x, kind="stable")`). Индекс k = (i_sig·n_rm + i_rm)·n_ep + i_ep.
"""
import numpy as np

from . import dvizhok, krug3_vybor as kv3, krug_okno as ko, tri_ispolneniya as isp
from .krug6_varianty import POISKI_OBSHCHIE

TOP, N1, N2, MIN_Q07, SHAG_PROC = 50, 500, 50, 10, 10     # размер набора; Q06: 500 → 50; Q07: не меньше 10 комбинаций, порог растёт по 10 пунктов
_SETKI = {}


def luchshie(score, n):
    return np.argsort(-np.asarray(score), kind="stable")[:n]


def znacheniya(blok):
    """(V, nval): V[i, p] — номер значения параметра p у элемента i (в порядке первого появления в сетке); блок обязан быть произведением значений."""
    kl = sorted(blok[0])
    spis = [[] for _ in kl]
    for it in blok:
        for p, k in enumerate(kl):
            if it[k] not in spis[p]:
                spis[p].append(it[k])
    V = np.array([[spis[p].index(it[k]) for p, k in enumerate(kl)] for it in blok], int)
    nval = [len(s) for s in spis]
    if int(np.prod(nval)) != len(blok) or len({tuple(r) for r in V}) != len(blok):
        raise ValueError("блок сетки не является произведением значений параметров")
    return V, nval


def setka(sid):
    """(размеры (nsig, nrm, nep), [(V, nval)] по блокам сигнала, риска, слоя, соседи сигналов) по текущей `dvizhok.seti`."""
    kl = (dvizhok.seti, sid)
    if kl not in _SETKI:
        bl = dvizhok.seti(sid)
        _SETKI[kl] = (tuple(len(b) for b in bl), [znacheniya(b) for b in bl], sosedi_signalov(bl[0]))
    return _SETKI[kl]


def srednie_blokov(sh, razm):
    """Средний Шарп элементов трёх блоков: sh (..., K) → [(…, nsig), (…, nrm), (…, nep)]; элемент блока — среднее по комбинациям, где он стоит."""
    a = np.asarray(sh, float).reshape(sh.shape[:-1] + tuple(razm))
    ax = a.ndim - 3
    return [a.mean(axis=tuple(x for x in range(ax, ax + 3) if x != ax + b)) for b in range(3)]


def luchshaya_po_otdelnosti(sh, sid):
    """Q03 / Q04: sh (K,) или (бумаг, K). Для каждого параметра — значение с наибольшим средним Шарпом (по комбинациям, где оно стоит); возвращает индекс комбинации из этих значений."""
    razm, bl, _ = setka(sid)
    sred = srednie_blokov(np.asarray(sh, float), razm)
    sred = [s.mean(axis=0) if s.ndim == 2 else s for s in sred]
    idx = []
    for m, (V, nval) in zip(sred, bl):
        vyb = []
        for p, nv in enumerate(nval):
            c = np.round(np.bincount(V[:, p], weights=m, minlength=nv) / np.bincount(V[:, p], minlength=nv), 9)
            vyb.append(int(np.argmax(c)))
        idx.append(next(i for i, r in enumerate(V) if list(r) == vyb))
    return (idx[0] * razm[1] + idx[1]) * razm[2] + idx[2]


def sosedi_signalov(sg):
    """Для каждого сигнала — индексы сигналов, отличающихся ровно одним параметром на один шаг по упорядоченным значениям (±1, вдоль осей)."""
    kl = sorted(sg[0])
    rang = [{v: r for r, v in enumerate(sorted({s[k] for s in sg}))} for k in kl]
    R = [tuple(rang[p][s[k]] for p, k in enumerate(kl)) for s in sg]
    tab = {r: i for i, r in enumerate(R)}
    return [[tab[r[:p] + (r[p] + d,) + r[p + 1:]] for p in range(len(kl)) for d in (-1, 1) if r[:p] + (r[p] + d,) + r[p + 1:] in tab] for r in R]


def ocenka_sosedej(sh, sid):
    """Q05: среднее Шарпа комбинации и её соседей по сигналу (риск и слой те же), округлено до 9 знаков; (K,)."""
    razm, _, nb = setka(sid)
    a = np.asarray(sh, float).reshape(razm[0], -1)
    return np.round(np.stack([(a[i] + sum(a[j] for j in nb[i])) / (1 + len(nb[i])) for i in range(len(nb))]).reshape(-1), 9)


def plato_bumagi(sh, sid, n=TOP):
    """Q02: сигнал с наибольшим средним Шарпом (по его блоку); внутри — n лучших."""
    razm = setka(sid)[0]
    m = len(sh) // razm[0]
    i = int(np.argmax(np.round(np.asarray(sh).reshape(razm[0], m).mean(axis=1), 9)))
    blok = np.arange(i * m, (i + 1) * m)
    top = blok[luchshie(sh[blok], n)]
    return kv3.rezultat(top, sh[top])


def plato_obshchij(shs, sid, n=TOP):
    """Q01: один сигнал на все бумаги (среднее по бумагам и комбинациям блока, как W06); внутри — n лучших по Шарпу каждой бумаги. Список результатов по бумагам."""
    razm = setka(sid)[0]
    m = shs.shape[1] // razm[0]
    i = int(np.argmax(np.round(shs.reshape(len(shs), razm[0], m).mean(axis=(0, 2)), 9)))
    blok = np.arange(i * m, (i + 1) * m)
    tops = [blok[luchshie(sh[blok], n)] for sh in shs]
    return [kv3.rezultat(top, sh[top]) for top, sh in zip(tops, shs)]


def vo_vremeni(sh1, sh2, n1=None, n2=None):
    """Q06: n1 (по умолчанию N1 = 500) лучших по sh1 (до конца Y−2), из них n2 (N2 = 50) лучших по sh2 (год Y−1 без последней сессии)."""
    cand = np.sort(luchshie(sh1, N1 if n1 is None else n1))
    top = cand[luchshie(sh2[cand], N2 if n2 is None else n2)]
    return kv3.rezultat(top, sh2[top])


def postoyanstvo(shs, min_n=MIN_Q07, shag=SHAG_PROC):
    """Q07: комбинации в верхних p % каждого года (p = 10, 20, …), пока не наберётся min_n; (индексы по возрастанию, p)."""
    K = len(shs[0])
    mx = np.zeros(K, np.int64)
    for s in shs:
        poz = np.empty(K, np.int64)
        poz[np.argsort(-s, kind="stable")] = np.arange(K)
        mx = np.maximum(mx, poz)
    for p in range(shag, 101, shag):
        n = -(-K * p // 100)
        if int((mx < n).sum()) >= min_n:
            return np.flatnonzero(mx < n), p
    raise ValueError("набор Q07 не набрался даже при p = 100 %")


def _sharpe_do_y2(kub, sid, t, god, e, ic):
    """Шарп на строках лет 2015…Y−2 целиком (последняя сессия Y−2 входит); годы — по `pravilo_okna` окна года Y−1."""
    y0, yl, _ = ko.pravilo_okna(kub, god - 1, ("rash",))
    y = np.asarray(kub.yach(sid, t)[:, [kub.goda.index(g) for g in range(y0, yl + 1)], e, ic, :3]).sum(axis=1)
    return np.round(isp.sharpe_iz_summ(y[:, 0], y[:, 1], y[:, 2]), 9)


def _sharpe_goda_y1(kub, sid, t, god, e, ic):
    return ko.sharpe_vektor(kub, sid, t, god, ("n", 1), e, ic)           # год Y−1 без последней сессии


def _sharpe_okna(kub, sid, t, god, e, ic):
    return ko.sharpe_vektor(kub, sid, t, god, ("rash",), e, ic)


def obshchij(kub, klyuch, sid, bumagi, god, e):
    """{бумага: результат} для Q01 и Q04 (общий выбор по всем бумагам; окно каждой бумаги — своё)."""
    poisk, ic = klyuch[1], klyuch[3]
    shs = np.stack([_sharpe_okna(kub, sid, t, god, e, ic) for t in bumagi])
    if poisk == "q01":
        return dict(zip(bumagi, plato_obshchij(shs, sid)))
    k = luchshaya_po_otdelnosti(shs, sid)
    return {t: kv3.rezultat([k], [float(shs[i, k])]) for i, t in enumerate(bumagi)}


def vybor(kub, klyuch, sid, t, god, e, bumagi=None):
    """Выбор клетки для вида Q01–Q07 по ключу варианта (`Variant.klyuch_vybora`)."""
    _, poisk, _, ic, _ = klyuch
    if poisk in POISKI_OBSHCHIE:
        return obshchij(kub, klyuch, sid, list(bumagi), god, e)[t]
    sh = _sharpe_okna(kub, sid, t, god, e, ic) if poisk in ("q02", "q03", "q05") else None
    if poisk == "q02":
        return plato_bumagi(sh, sid)
    if poisk == "q03":
        k = luchshaya_po_otdelnosti(sh, sid)
        return kv3.rezultat([k], [float(sh[k])])
    if poisk == "q05":
        sc = ocenka_sosedej(sh, sid)
        top = luchshie(sc, TOP)
        return kv3.rezultat(top, sc[top])
    if poisk == "q06":
        return vo_vremeni(_sharpe_do_y2(kub, sid, t, god, e, ic), _sharpe_goda_y1(kub, sid, t, god, e, ic))
    if poisk == "q07":
        shs = [np.round(kub.sharpe_goda(sid, t, god - 3, e, ic), 9), np.round(kub.sharpe_goda(sid, t, god - 2, e, ic), 9), _sharpe_goda_y1(kub, sid, t, god, e, ic)]
        ks, p = postoyanstvo(shs)
        r = kv3.rezultat(ks, np.mean([s[ks] for s in shs], axis=0))
        r["procent"] = p
        return r
    raise ValueError(f"поиск {poisk}")
