"""K9: новые виды выбора круга 3 (X01/X02, X06/X07, X08–X10, X12) для клетки (стратегия, бумага, год, исполнение). Определения — KRUG_3_opredeleniya.md.

Результат: {'ks': int64 (индексы по рангу), 'ocenki': float64 (Шарп окна), 'rezerv': bool | None, 'top10': [(k, оценка)] | None}; `top10` — только для наборов
до 50 комбинаций (совместимость с таблицами кругов 1–2). Окно — `krug_okno.pravilo_okna` (одно место); Шарп окна — `krug_okno.sharpe_vektor` (округлён до 9 знаков).
Ничьи — меньший индекс комбинации.
"""
import numpy as np

from . import dvizhok, krug2_vybor as kv2, krug_okno as ko
from .krug_varianty import LITERATURA

TOP_POLNAYA = 50
POISKI_KRUGA_3 = ("signal_zakr", "polnaya_top", "pribyl", "redkie")


def _luchshie(score, n):
    return np.argsort(-score, kind="stable")[:n]


def rezultat(ks, ocenki, rezerv=None, spisok=True):
    ks, oc = np.asarray(ks, np.int64), np.asarray(ocenki, float)
    return {"ks": ks, "ocenki": oc, "rezerv": rezerv, "top10": list(zip(ks.tolist(), oc.tolist())) if spisok and len(ks) <= TOP_POLNAYA else None}


def signal_zakreplennyj(kub, sid, t, god, okno, e, ic):
    """X01 / X02: литературный сигнал закреплён; из комбинаций его блока (риск × слой) — 10 лучших по Шарпу окна, без фильтра."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    sg = dvizhok.seti(sid)[0]
    m = len(sh) // len(sg)
    i = sg.index(LITERATURA[sid])
    blok = np.arange(i * m, (i + 1) * m)
    top = blok[_luchshie(sh[blok], 10)]
    return rezultat(top, sh[top])


def polnaya_top(kub, sid, t, god, okno, e, ic):
    """X06 / X07: 50 лучших по Шарпу окна на всей сетке бумаги, без фильтра."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    top = _luchshie(sh, TOP_POLNAYA)
    return rezultat(top, sh[top])


def pribyl(kub, sid, t, god, okno, e, ic):
    """X08 / X09 / X10: все комбинации сетки с Шарпом окна > 0 (по возрастанию индекса); оценка — Шарп (он же вес мягкой сборки)."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    ks = np.flatnonzero(sh > 0)
    return rezultat(ks, sh[ks], spisok=False)


def vhody_okna(kub, sid, t, god, okno, e, ks, blok=4096):
    """Число входов окна [a0, E) для комбинаций ks: строки d, где q[d] ≠ 0 и q[d−1] = 0 (q — «позиция в день» исполнения e; q[a0−1] — настоящая)."""
    a0, E = ko.okno_strok(kub, t, god, okno)
    P = kub.poz(sid, t)
    ks = np.asarray(ks, int)
    out = np.zeros(len(ks), np.int64)
    for i in range(0, len(ks), blok):
        p = np.asarray(P[ks[i:i + blok], :E])
        pp = np.zeros_like(p)
        pp[:, 1:] = p[:, :-1]
        q = p if e == 0 else (np.where(p != 0, p, pp) if e == 1 else pp)
        act = q != 0
        prev = np.zeros_like(act)
        prev[:, 1:] = act[:, :-1]
        out[i:i + blok] = np.count_nonzero(act[:, a0:] & ~prev[:, a0:], axis=1)
    return out


def redkie(kub, sid, t, god, okno, e, ic):
    """X12: допущены Шарп окна > 0 и экспозиция окна > 5 %; 10 с наименьшим числом входов (ничья — больший Шарп, затем меньший индекс); не хватает — добор лучшими по Шарпу."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    kand = np.flatnonzero(sh > 0)
    ex = kv2.ekspoziciya_okna(kub, sid, t, god, okno, e, kand)
    adm = np.zeros(len(sh), bool)
    adm[kand[ex > kv2.POROG_EKSP]] = True
    vh = np.zeros(len(sh), np.int64)
    ka = np.flatnonzero(adm)
    vh[ka] = vhody_okna(kub, sid, t, god, okno, e, ka)
    top, rezerv = kv2.pervye(adm, vh, -sh)
    return rezultat(top, sh[top], bool(rezerv))


def vybor(kub, klyuch, sid, t, god, e, bumagi=None):
    """Выбор клетки для видов круга 3 (`krug_vybor.vybor` передаёт сюда poisk из `POISKI_KRUGA_3`)."""
    okno, poisk, kriterij, ic, filtr = klyuch
    f = {"signal_zakr": signal_zakreplennyj, "polnaya_top": polnaya_top, "pribyl": pribyl, "redkie": redkie}.get(poisk)
    if f is None:
        raise ValueError(f"поиск {poisk}")
    return f(kub, sid, t, god, okno, e, ic)
