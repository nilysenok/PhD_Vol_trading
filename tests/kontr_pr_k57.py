"""K57: общее для тестов `test_kontr_pr_k57_*` — синтетика `ves.po_sigme`, `razryv_otkr.otbor_po_itogu`, `razryv_otkr.pauza_bumagi` (10-минутные бары руками, помощники K28, K49, K51, K56). Сети и настоящих данных нет.

17 бумаг, у каждой своя история: 24 дня, закрытия 100 / 100·(1 + a) попеременно (`amp[тикер]` = a, по умолчанию 0,01), C(D−1) = 100·(1 + a); у бумаги с историей a σ дневных доходностей окна 20 равна ln(1 + a)·√(20/19).
`seriya(plan, amp)` — как `kontr_pr_k56.seriya` (`None` — нет сигнала; `"L"` — длинная сделка без цели, результат −2 · комиссия; `"W"` — цель на баре 1; `(вид, z)` — то же при |z| = z), только история своя у каждой бумаги.
Остальные помощники (`baru`, `stroki`, `vesa`, `dni_sdelok`, `p_ves`) — из `kontr_pr_k56`; вес сделки по комиссии строки сделки.
"""
import math
import statistics

import kontr_pr_k28 as K
import kontr_pr_k56 as H

BUMAGI, NB, D0, COMM = H.BUMAGI, H.NB, H.D0, K.COMM
OKNO = 20


def istoriya(a):
    return [100.0 if i % 2 == 0 else 100.0 * (1.0 + a) for i in range(24)]


def seriya(plan, amp=None, n=None):
    """{тикер: дни} по плану {тикер: [None | 'L' | 'W' | (вид, z), …]}; amp — {тикер: a} (по умолчанию 0,01)."""
    n = n or max(len(v) for v in plan.values())
    out = {}
    for t in BUMAGI:
        cl = istoriya((amp or {}).get(t, 0.01))
        dd = [K.pl(c) for c in cl]
        for i in range(n):
            sp = (plan.get(t) or [None] * n)[i]
            if sp is None:
                o, day = cl[-1], K.pl(cl[-1])
            else:
                vid, z = (sp, 3.0) if isinstance(sp, str) else sp
                o = cl[-1] * math.exp(-z * H.sig20(cl))
                day = H.den_sdelki(vid, o, cl[-1])
            dd.append(day)
            cl.append(o)
        out[t] = dd
    return out


def sigma_ruchnaya(cl, okno):
    """Независимая σ (ddof = 1) логарифмических доходностей последних `okno` закрытий списка cl (день D в cl не входит), циклом."""
    return statistics.stdev([math.log(cl[i] / cl[i - 1]) for i in range(len(cl) - okno, len(cl))])


def mnozhitel_ruchnoj(sigmy, i, znak, predel):
    """Независимый ответ: множитель бумаги с номером i по списку σ всех бумаг состава (включая саму): медиана — сортировкой."""
    s = sorted(sigmy)
    m = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
    return min(predel, m / sigmy[i] if znak == "obratno" else sigmy[i] / m)


def itog_ruchnoj(res, m):
    """Независимый ответ `otbor_po_itogu`: res — список теневых результатов по дням (None — нет сигнала); возвращает номера дней, в которые сделка открывается (перебор «до D»)."""
    dni = []
    for k, r in enumerate(res):
        if r is None:
            continue
        pred = [x for x in res[:k] if x is not None]
        if len(pred) < m or sum(pred) > 0:
            dni.append(k)
    return dni


def pauza_ruchnaya(sig, k):
    """Независимый ответ `pauza_bumagi`: sig — признак сигнала по дням; возвращает номера дней со сделкой (после паузы в k торговых дней после состоявшейся сделки)."""
    dni = []
    for d, s in enumerate(sig):
        if s and not any(d - j in dni for j in range(1, k + 1)):
            dni.append(d)
    return dni


def p_ves(ves, **kw):
    """Набор правил S1 с `ves` и блоком `z` (kw — поля блока): `maks_signalov` 5, если не задан (предел 17 — `mnozhitel · c · maks_signalov`)."""
    return H.p_ves(ves, **{"maks_signalov": 5, **kw})
