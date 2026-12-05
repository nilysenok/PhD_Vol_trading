"""K11: правила отбора круга 8 (U01–U08) — чистые функции по векторам критериев (K,), без куба. Определения — KRUG_8_opredeleniya.md.

Вектор критерия — «больше — лучше» (Шарп окна, t, Сортино; t «в конец» = −∞, Сортино без минусов = +∞); значения уже округлены до 9 знаков. Ключ ранжирования = −оценка
(«меньше — лучше», `krug5_kriterii.top`: ничья — меньший индекс). Результат — как у `krug3_vybor.rezultat` + `gruppy` (оценки для диагностики ничьих) + `procent` (U03).
"""
import zlib

import numpy as np

from . import dvizhok, krug2_vybor as kv2, krug3_vybor as kv3, krug5_kriterii as kr

TOP, KANDIDATY = 50, 200
PROC0, PROC_SHAG, MIN_U03 = 5, 5, 10                 # U03: верхние 5 %, расширение по 5 пунктов, не меньше 10 комбинаций
MIN_VHODOV = 5                                        # U08: не меньше 5 входов в окне
ZERNO_U07, POVTOROV_U07 = 20261207, 50


def luchshie(x, n=None):
    """n (по умолчанию TOP, читается при вызове) индексов с наибольшей оценкой x; ничья — меньший индекс."""
    return kr.top([-np.asarray(x, float)], TOP if n is None else n)


def ranki(x):
    """Порядковый ранг (с нуля) по оценке «больше — лучше»: ничья — меньший индекс; −∞ — после всех остальных, внутри хвоста — по индексу."""
    o = luchshie(x, len(x))
    r = np.empty(len(o), np.int64)
    r[o] = np.arange(len(o))
    return r


def _rez(ks, ocenki, gruppy, rezerv=None, procent=None, spisok=True):
    r = kv3.rezultat(ks, ocenki, rezerv, spisok=spisok)
    r["gruppy"] = [np.asarray(g, float) for g in gruppy]
    if procent is not None:
        r["procent"] = int(procent)
    return r


def u01(sh, t, sor):
    """Объединение трёх множеств по 50: по Шарпу, по t, по Сортино; `ks` — три набора подряд (повторы остаются: вес = число множеств)."""
    tops = [luchshie(x) for x in (sh, t, sor)]
    oc = [np.asarray(x)[p] for x, p in zip((sh, t, sor), tops)]
    return _rez(np.concatenate(tops), np.concatenate(oc), oc, spisok=False)


def u02(sh, t, sor):
    """Сумма порядковых рангов по Шарпу, t и Сортино; 50 с наименьшей суммой (ничья — меньший индекс)."""
    s = (ranki(sh) + ranki(t) + ranki(sor)).astype(float)
    top = kr.top([s], TOP)
    return _rez(top, s[top], [s[top]])


def u03(sh, t, min_n=None, p0=None, shag=None):
    """Пересечение верхних p % по Шарпу и по t (p = 5, затем +5, пока набралось меньше min_n = 10); набор — всё пересечение, по возрастанию индекса. Константы читаются при вызове."""
    min_n, p0, shag = MIN_U03 if min_n is None else min_n, PROC0 if p0 is None else p0, PROC_SHAG if shag is None else shag
    K = len(sh)
    rs, rt = ranki(sh), ranki(t)
    for p in range(p0, 101, shag):
        n = -(-K * p // 100)
        ks = np.flatnonzero((rs < n) & (rt < n))
        if len(ks) >= min_n:
            return _rez(ks, sh[ks], [sh[ks], t[ks]], procent=p, spisok=False)
    raise ValueError("набор U03 не набрался даже при p = 100 %")


def dve_stupeni(x1, x2, n1=None, n2=None):
    """n1 (по умолчанию KANDIDATY) лучших по x1, из них n2 (по умолчанию TOP) лучших по x2 (кандидаты — по возрастанию индекса, ничья второй ступени — меньший индекс); индексы по рангу x2."""
    cand = np.sort(luchshie(x1, KANDIDATY if n1 is None else n1))
    return cand[luchshie(np.asarray(x2)[cand], n2)]


def u04(sh, t):
    top = dve_stupeni(sh, t)
    return _rez(top, t[top], [t[top]])


def u05(sh, t):
    top = dve_stupeni(t, sh)
    return _rez(top, sh[top], [sh[top]])


def u06(shs):
    """Четыре окна: shs — четыре вектора Шарпа (расширяющееся, 2, 3, 5 лет); 50 лучших по каждому, `ks` — четыре набора подряд (с повторами)."""
    tops = [luchshie(x) for x in shs]
    oc = [np.asarray(x)[p] for x, p in zip(shs, tops)]
    return _rez(np.concatenate(tops), np.concatenate(oc), oc, spisok=False)


def sluchajnyj_poryadok(K, sid, bumaga, god, e, povtor):
    """Случайные числа розыгрыша ничьих: функция только номера клетки и повтора (не читает цен)."""
    ss = np.random.SeedSequence([ZERNO_U07, povtor, dvizhok.STRATEGII.index(sid), zlib.crc32(bumaga.encode()), god, e])
    return np.random.default_rng(ss).random(K)


def z03_sluchajno(t, u):
    """U07: 50 лучших по t, ничьи по оценке — по случайному числу u (np.lexsort: последний ключ главный)."""
    return np.lexsort((np.asarray(u, float), -np.asarray(t, float)))[:TOP]


def u07(t, sid, bumaga, god, e, povtorov=POVTOROV_U07):
    """50 повторов Z03 с розыгрышем ничьих; `ks` — повтор 0, все повторы — `ks_povtorov` (povtorov, 50)."""
    kp = np.array([z03_sluchajno(t, sluchajnyj_poryadok(len(t), sid, bumaga, god, e, r)) for r in range(povtorov)], np.int64)
    r = _rez(kp[0], t[kp[0]], [t[kp[0]]])
    r["ks_povtorov"] = kp
    return r


def u08(sh, vh, min_vh=MIN_VHODOV):
    """Допущены комбинации с числом входов ≥ min_vh; 50 лучших по Шарпу среди допущенных, не хватает — добор лучшими по Шарпу из недопущенных (резерв)."""
    top, rezerv = kv2.pervye(np.asarray(vh) >= min_vh, -np.asarray(sh, float), n=TOP)
    return _rez(top, sh[top], [sh[top]], rezerv=bool(rezerv))


def yakor(t):
    """Якорь Z03: 50 лучших по t-статистике, ничья — меньший индекс."""
    top = luchshie(t)
    return _rez(top, t[top], [t[top]])
