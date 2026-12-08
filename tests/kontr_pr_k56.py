"""K56: общее для тестов `test_kontr_pr_k56_*` — синтетика `ves.na_den`, `ves.posle`, `razryv_otkr.cel2` (10-минутные бары руками, помощники K28, K49, K50, K51, K55). Сети и настоящих данных нет.

17 бумаг, история `T49.HIST20` (24 дня, C(D−1) = 101), окно сигнала 20, порог 1,5, цель 0,5, `maks_signalov`: `seriya(plan)` — дни подряд: у каждой бумаги список дней
(`None` — сигнала нет, плоский день на вчерашнем закрытии; `"L"` — длинная сделка, цель не достигнута: плоский день на открытии, результат = −2 · комиссия; `"W"` — длинная сделка, цель достигнута на баре 1;
`(вид, z)` — то же при открытии с |z| = z, по умолчанию 3 — z считается независимой `sig20` по закрытиям бумаги). Закрытие дня с сигналом = открытие.
`vesa(x, e, t)` — веса сделок бумаги t по исполнению e (по комиссии строки сделки: `kom / (2 · COMM)`), `dni_sdelok(x, e, t)` — номера дней этих сделок (бар входа // 12 − 24).
"""
import math
import statistics

import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import razryv_otkr

BUMAGI = T.BUMAGI
NB = K.NB
D0 = 24                                   # номер первого дня после истории


def sig20(cl):
    """σ (ddof = 1) логарифмических доходностей последних 20 закрытий, циклом."""
    return statistics.stdev([math.log(cl[i] / cl[i - 1]) for i in range(len(cl) - 20, len(cl))])


def den_sdelki(vid, o, cp):
    """День с длинной сделкой по открытию o (вчерашнее закрытие cp, цель U = o + 0,5·(cp − o)): `L` — плоский; `W` — бар 1 с high выше цели (выход по цели на баре 1)."""
    u = o + 0.5 * (cp - o)
    bary = [(o, o, o, o)] * NB
    if vid == "W":
        bary[1] = (o, u + 0.1, o, o)
    return bary


def seriya(plan, n=None):
    """{тикер: дни} 17 бумаг: история + дни по плану {тикер: [None | 'L' | 'W' | (вид, z), …]}; n — число дней (по умолчанию длина самого длинного плана)."""
    n = n or max(len(v) for v in plan.values())
    out = {}
    for t in BUMAGI:
        cl, dd = list(T49.HIST20), [K.pl(c) for c in T49.HIST20]
        for i in range(n):
            sp = (plan.get(t) or [None] * n)[i]
            if sp is None:
                o, day = cl[-1], K.pl(cl[-1])
            else:
                vid, z = (sp, 3.0) if isinstance(sp, str) else sp
                o = cl[-1] * math.exp(-z * sig20(cl))
                day = den_sdelki(vid, o, cl[-1])
            dd.append(day)
            cl.append(o)
        out[t] = dd
    return out


def baru(dni, p, comm=K.COMM, es=(0, 1), modul=razryv_otkr):
    """(pos, gro, kom, sdel) блока по 17 бумагам dni: источник строится заново; modul — настоящий `razryv_otkr` либо мутантная копия."""
    ist = T.istochnik(dni)
    n = max(ist.ryad("10m", "osnovnaya", t, False, "osnovnaya").n for t in BUMAGI)
    return modul.baru(ist, "S1", p, es, BUMAGI, comm, 0, False, "osnovnaya", {t: (0, n) for t in BUMAGI})


def stroki(x, e, t):
    """Строки сделок бумаги t (бар входа, сторона, доход, комиссия)."""
    return x[3][e][t][0]


def vesa(x, e, t):
    return [round(float(r[3]) / (2 * K.COMM), 9) for r in stroki(x, e, t)]


def dni_sdelok(x, e, t):
    return [int(r[0]) // NB - D0 for r in stroki(x, e, t)]


def p_ves(ves, **kw):
    """Набор правил S1 с `ves` (словарь) и блоком: `z`, окно 20, порог 1,5, цель 0,5, `maks_signalov` 17 (kw — замены полей блока)."""
    return T.pravila(pr_kw={"ves": ves}, **kw)


def vesa_ruchnye_posle(ishody, ishod, k, q):
    """Независимый ответ: вес каждого торгового дня по списку исходов (знак суммы после комиссии) подряд идущих торговых дней — перебор «предыдущие k дней»."""
    out = []
    for i in range(len(ishody)):
        prev = [ishody[j] for j in range(i - k, i)] if i >= k else None
        ok = prev is not None and all((a < 0) if ishod == "ubytok" else (a > 0) for a in prev)
        out.append(q if ok else 1.0)
    return out


__all__ = ["np"]
