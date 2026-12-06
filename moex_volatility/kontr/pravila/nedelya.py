"""K24: ТФ сигнала `1w` — недельные бары бумаги из её дневных баров варианта (`den`, при `dividendy` — скорректированных).

Контракт — `KARTOCHKA_13.md`, «Определение нового поля»; принятые прочтения — `DVIZHOK.md`, «Дополнение K24».
Неделя — календарная (понедельник–воскресенье). L(W) — последний день недели W в календаре индекса (дни, где есть дневной бар индекса того же `den`).
Недельный бар известен на закрытии первого дневного бара бумаги с датой >= L(W); в бар входят только дни недели W с датой <= дня известности.
"""
import numpy as np
import pandas as pd

TF_NED = ("1w",)
TF_MIN_NED = {"1w": 7 * 1440}
SUTKI = 86_400_000_000_000
MONDAY = 3          # 1970-01-01 — четверг: номер недели = (дни от эпохи + 3) // 7, понедельник — начало недели


def nedelya_dnya(dni):
    """Номер календарной недели (пн–вс) для дней от эпохи (массив int64)."""
    return (np.asarray(dni, dtype=np.int64) + MONDAY) // 7


def proverit(p, imya, v):
    """Допуски `tf_signala = 1w` (K24). v(условие, сообщение) бросает VariantOshibka. Вне контракта карточки круга 13 — ошибка загрузки."""
    if p.tf_signala != "1w":
        return
    v(p.tf_vhoda == "1d", f"{imya}: tf_signala = 1w допустим только при tf_vhoda = 1d")
    v(p.vhod.baza == "cena", f"{imya}.vhod.baza = {p.vhod.baza!r}: при tf_signala = 1w определена только база cena (K24)")
    v(not p.vhod.razvorot, f"{imya}.vhod.razvorot: при tf_signala = 1w не определён (K24)")
    v(p.ansambl is None, f"{imya}.ansambl: при tf_signala = 1w не определён (K24)")
    v(p.parametry.rezhim == "postoyannye", f"{imya}.parametry.rezhim: при tf_signala = 1w только postoyannye (K24)")
    v(p.otbor.pribylnost is None, f"{imya}.otbor.pribylnost: при tf_signala = 1w не определён (K24)")


def dni_L(dni_indeksa):
    """({номер недели: L(W) — последний день недели в календаре индекса}, номер последней недели ряда индекса или None). Последняя неделя не закрыта (K24);
    общий код `dni_izvestnosti` и блока `rang` (K25)."""
    L = {}
    for d, w in zip(dni_indeksa.tolist(), nedelya_dnya(dni_indeksa).tolist()):
        L[w] = d                                    # по возрастанию дней: последний день недели перезаписывает
    return L, (max(L) if L else None)


def dni_izvestnosti(dni_bumagi, dni_indeksa):
    """[(начало, конец_исключая, позиция_известности, номер_недели)] по неделям, у которых есть дневные бары бумаги, день L(W) в календаре
    индекса и бар бумаги с датой >= L(W). dni_* — дни от эпохи, по возрастанию. Неделя без дней индекса (нет календаря) бара не имеет; последняя неделя
    ряда индекса не закрыта (ряд может обрываться посреди недели — как 30.12.2021 и 03.02.2026 — и частичная неделя в сигнал не входит);
    неделя, у которой бумага ещё не дошла до L(W) (нет бара с датой >= L(W)), в сигнал не входит."""
    pw = nedelya_dnya(dni_bumagi)
    L, poslednyaya = dni_L(dni_indeksa)             # последняя неделя ряда индекса: календарь за ней в данных не виден (ряд может обрываться посреди недели) — не закрыта
    out = []
    n = len(dni_bumagi)
    nach = np.flatnonzero(np.r_[True, pw[1:] != pw[:-1]]) if n else np.array([], dtype=np.int64)
    kon = np.r_[nach[1:], n] if n else nach
    for a, b in zip(nach.tolist(), kon.tolist()):
        w = int(pw[a])
        if w not in L or w == poslednyaya:
            continue
        k = int(np.searchsorted(dni_bumagi, L[w], side="left"))
        if k >= n:
            continue
        out.append((a, min(b, k + 1), k, w))
    return out


def postroit(vh, ind):
    """Недельные бары по дневному ряду бумаги `vh` и дневному ряду индекса `ind` (оба — `signaly.Ryad`).

    Возвращает (df недельных баров, закрытие без поправки по неделям, kpos) — позиции дня известности в ряду `vh`, по возрастанию."""
    dni = vh.t // SUTKI
    spisok = dni_izvestnosti(dni, ind.t // SUTKI)
    o, h, l, c, v, cr, kp, met = [], [], [], [], [], [], [], []
    for a, b, k, w in spisok:
        o.append(vh.o[a])
        h.append(vh.h[a:b].max())
        l.append(vh.l[a:b].min())
        c.append(vh.c[b - 1])
        v.append(vh.v[a:b].sum())
        cr.append(vh.craw[b - 1])
        kp.append(k)
        met.append(pd.Timestamp(int(w * 7 - MONDAY) * SUTKI))       # метка бара — понедельник недели (уникальна, возрастает)
    df = pd.DataFrame({"datetime": met, "open": o, "high": h, "low": l, "close": c, "volume": v})
    return df, np.asarray(cr, dtype=np.float64), np.asarray(kp, dtype=np.int64)


def otobrazhenie(n, kpos):
    """(idx, zav) для n дневных баров: idx[i] — последний недельный бар, известный на закрытии дня i (-1 — нет); zav[i] — день i — день известности."""
    idx = np.searchsorted(kpos, np.arange(n), side="right") - 1
    zav = np.zeros(n, dtype=bool)
    zav[kpos] = True
    return idx.astype(np.int64), zav
