"""K7: выбор комбинаций по ключу варианта (`Variant.klyuch_vybora`) для клетки (стратегия, бумага, год, исполнение).

Результат — {'top10': [(k, оценка)], 'rezerv': bool | None}; `top10 = None` — отбора нет (вся сетка). Оценка — значение критерия
(Шарп / доля прибыльных лет или клеток / средний ранг). Ничьи везде — по меньшему индексу (`argsort(-x, kind="stable")`).
Этапный поиск — тот же код фаз 1–3, что `otbor_kuba.otbor`, обобщённый по окну, комиссии и фильтру (при ключе базы результат тот же — тест).
"""
import numpy as np

from . import dvizhok, krug2_vybor, krug3_vybor, krug_okno as ko, otbor_kuba
from .krug_varianty import LITERATURA, NEJTRAL_RISK, NEJTRAL_SLOJ


def etap(m, sid, filtr=True):
    """Фазы 1–3 отбора кода по оценщику окна `m(k) -> (шарп, просадка, экспозиция %)`."""
    sg, rg, eg = dvizhok.seti(sid)
    nr, ne = len(rg), len(eg)
    ep0 = eg.index(otbor_kuba.EP0)
    coarse = list(range(0, nr, 3)) if nr > 200 else list(range(0, nr, 2)) if nr > 20 else list(range(nr))
    res = [(i, j, *m(otbor_kuba._kombo(i, j, nr, ne, ep0))) for i in range(len(sg)) for j in coarse]
    passing, rezerv = res, False
    if filtr:
        passing = [r for r in res if r[2] > 0 and r[3] > -0.30 and r[4] > 5]
        rezerv = not passing
        if rezerv:
            passing = sorted(res, key=lambda x: x[2], reverse=True)[:10]
    top50 = sorted(passing, key=lambda x: x[2], reverse=True)[:50]
    fine, seen = [], set()
    for i, j, *_ in top50:
        seen.add((i, j))
        for jn in sorted({j + d for d in (-2, -1, 1, 2) if 0 <= j + d < nr}):
            if (i, jn) not in seen:
                seen.add((i, jn))
                fine.append((i, jn, *m(otbor_kuba._kombo(i, jn, nr, ne, ep0))))
    dedup = {}
    for i, j, sh, dd, ex in top50 + fine:
        if (i, j) not in dedup or sh > dedup[(i, j)][2]:
            dedup[(i, j)] = (i, j, sh, dd, ex)
    top20 = sorted(dedup.values(), key=lambda x: x[2], reverse=True)[:20]
    best = [(k, m(k)[0]) for i, j, *_ in top20 for k in (otbor_kuba._kombo(i, j, nr, ne, x) for x in range(ne))]
    return {"top10": sorted(best, key=lambda x: x[1], reverse=True)[:10], "rezerv": rezerv}


def _luchshie(score, n=10, vtorichnyj=None):
    """Индексы n лучших по убыванию score (ничьи — по вторичному ключу «меньше лучше», затем по меньшему индексу)."""
    k = np.arange(len(score))
    if vtorichnyj is None:
        return np.argsort(-score, kind="stable")[:n]
    return np.lexsort((k, vtorichnyj, -score))[:n]


def polnaya(kub, sid, t, god, okno, e, ic, kriterij, filtr):
    """Вся сетка бумаги: V11 (Шарп + фильтр + резерв), V12 (доля прибыльных лет, ничья — Шарп окна)."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    if kriterij == "ustojchivost":
        dolya = (ko.summy_po_godam(kub, sid, t, god, okno, e, ic) > ko.EPS_GOD).mean(axis=1)
        top = np.lexsort((np.arange(len(sh)), -sh, -dolya))[:10]
        return {"top10": [(int(k), float(dolya[k])) for k in top], "rezerv": None}
    rezerv = False
    if filtr:
        kand = np.flatnonzero(sh > 0)
        dd, ex = ko.prosadka_i_ekspoziciya(kub, sid, t, god, okno, e, ic, kand)
        ok = kand[(dd > -0.30) & (ex > 5)]
        rezerv = len(ok) == 0
        top = _luchshie(sh) if rezerv else ok[_luchshie(sh[ok])]
    else:
        top = _luchshie(sh)
    return {"top10": [(int(k), float(sh[k])) for k in top], "rezerv": bool(rezerv) if filtr else None}


def obshchie(kub, sid, bumagi, god, okno, e, ic, kriterij):
    """Один набор из 10 комбинаций на все бумаги: V13 (средний ранг по Шарпу окна), V14 (доля прибыльных клеток «бумага × год», ничья — средний ранг)."""
    sh = np.stack([ko.sharpe_vektor(kub, sid, t, god, okno, e, ic) for t in bumagi])
    K = sh.shape[1]
    rang = np.empty_like(sh)
    np.put_along_axis(rang, np.argsort(-sh, axis=1, kind="stable"), np.broadcast_to(np.arange(1, K + 1, dtype=float), sh.shape), axis=1)
    sr = rang.mean(axis=0)
    if kriterij == "sr_rang":
        top = np.lexsort((np.arange(K), sr))[:10]
        return {"top10": [(int(k), float(sr[k])) for k in top], "rezerv": None}
    pribyl = [ko.summy_po_godam(kub, sid, t, god, okno, e, ic) > ko.EPS_GOD for t in bumagi]
    dolya = sum(x.sum(axis=1) for x in pribyl) / (len(bumagi) * pribyl[0].shape[1])
    top = np.lexsort((np.arange(K), sr, -dolya))[:10]
    return {"top10": [(int(k), float(dolya[k])) for k in top], "rezerv": None}


def nejtralnye_k(sid):
    """Индексы комбинаций «каждый сигнал × нейтральный риск × нейтральный слой» (по порядку сетки сигналов)."""
    sg, rg, eg = dvizhok.seti(sid)
    jr, ie = rg.index(NEJTRAL_RISK), eg.index(NEJTRAL_SLOJ)
    return [(i * len(rg) + jr) * len(eg) + ie for i in range(len(sg))]


def tochka_literatury(sid):
    return nejtralnye_k(sid)[dvizhok.seti(sid)[0].index(LITERATURA[sid])]


def vybor(kub, klyuch, sid, t, god, e, bumagi=None):
    """Выбор для клетки по ключу варианта. Для poisk='obshchie' нужен список бумаг (результат не зависит от t)."""
    okno, poisk, kriterij, ic, filtr = klyuch
    if poisk == "etap":
        return etap(ko.OknoOkno(kub, sid, t, god, okno, e, ic), sid, filtr)
    if poisk == "polnaya":
        return polnaya(kub, sid, t, god, okno, e, ic, kriterij, filtr)
    if poisk == "obshchie":
        return obshchie(kub, sid, bumagi, god, okno, e, ic, kriterij)
    if poisk == "signaly":
        ks = np.array(nejtralnye_k(sid))
        sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)[ks]
        i = _luchshie(sh, 1)[0]
        return {"top10": [(int(ks[i]), float(sh[i]))], "rezerv": None}
    if poisk == "tochka":
        return {"top10": [(tochka_literatury(sid), float("nan"))], "rezerv": None}
    if poisk == "nichego":
        return {"top10": None, "rezerv": None}
    if poisk in krug2_vybor.POISKI_KRUGA_2:                    # K8: виды круга 2 (W04–W10, W13)
        return krug2_vybor.vybor(kub, klyuch, sid, t, god, e, bumagi)
    if poisk in krug3_vybor.POISKI_KRUGA_3:                    # K9: виды круга 3 (X01, X02, X06–X10, X12)
        return krug3_vybor.vybor(kub, klyuch, sid, t, god, e, bumagi)
    raise ValueError(f"поиск {poisk}")


def ves(sborka, n):
    """Веса комбинаций набора из n штук: голосование — по голосу; один — 1; усреднение — 1/n."""
    return [1.0 / n] * n if sborka == "usr" else [1.0] * n

