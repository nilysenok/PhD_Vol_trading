"""K58: общее для тестов `test_kontr_pr_k58_*` — синтетика `razryv_otkr.porog_sigma`, `ili` с `sila = kvantil`, `razryv_otkr.cel_sigma` (10-минутные бары руками, помощники K28, K49, K51, K53, K56, K57). Сети и настоящих данных нет.

17 бумаг (классы σ): у каждой своя история (`kontr_pr_k57.seriya`: 24 дня, закрытия 100 / 100·(1 + a) попеременно), σ окна 20 = ln(1 + a)·√(20/19); `AMP` — σ растёт с номером бумаги: i < 8 — малая, i = 8 — медианная
(её σ равна медиане всех 17: класс `nizkaya`, строгое «больше медианы»), i > 8 — большая (`vysokaya`). `plan` — как у `kontr_pr_k57.seriya`: `("L", z)` — сделка при z (знак z < 0 — разрыв вверх, короткая).
Одна бумага AFLT (`kvantil`): `dni_cen(ceny)` — дни, плоские на ценах `ceny` (открытие и закрытие дня = цена): разрыв дня i = ceny[i] / ceny[i−1] − 1; `storona(...)` — сторона первой сделки.
"""
import math

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k53 as H53
import kontr_pr_k56 as H56
import kontr_pr_k57 as H57

BUMAGI, D0, NB = H57.BUMAGI, H57.D0, H57.NB
AMP = {t: (0.004 + 0.001 * i if i < 8 else 0.02 if i == 8 else 0.05 + 0.005 * i) for i, t in enumerate(BUMAGI)}
VYS, NIZ = BUMAGI[9:], BUMAGI[:9]                    # `vysokaya` (σ строго больше медианы) и `nizkaya` (σ ≤ медианы; медианная бумага — в ней)
PS = {"dlinnye": 2.5, "korotkie": 2.5}
BAZA_K = {"sila": "z", "okno": 20, "porog": 1.5, "cel": 0.5, "maks_signalov": 17}


def pravila(**kw):
    """Набор правил S1 (блок `z`, окно 20, цель 0,5, `maks_signalov` 17; kw — замены полей блока; `ves` — kw `pr_kw`)."""
    pr = {"ves": kw.pop("ves")} if "ves" in kw else None
    return T.pravila(pr_kw=pr, **kw)


def seriya(plan, amp=None):
    return H57.seriya(plan, AMP if amp is None else amp)


def pervye(x, e, tikery=BUMAGI):
    """{тикер: (бар входа, сторона, доход, комиссия)} первой сделки бумаги (если есть) по исполнению e."""
    return {t: tuple(float(v) for v in H56.stroki(x, e, t)[0]) for t in tikery if len(H56.stroki(x, e, t))}


def storony(x, e):
    """{тикер: сторона первой сделки} по исполнению e."""
    return {t: int(v[1]) for t, v in pervye(x, e).items()}


def baru(plan, p, amp=None, **kw):
    return H56.baru(seriya(plan, amp), p, **kw)


def o_i_cp(a, z=3.0):
    """(открытие дня 0, вчерашнее закрытие) бумаги с историей a при |z| = z вниз: по независимой σ."""
    cl = H57.istoriya(a)
    return cl[-1] * math.exp(-z * H56.sig20(cl)), cl[-1]


def sigma_dnya0(a):
    return H57.sigma_ruchnaya(H57.istoriya(a), H57.OKNO)


def dni_cen(ceny):
    """Дни одной бумаги: плоские на ценах ceny (12 баров; открытие и закрытие дня — цена)."""
    return [K.pl(c) for c in ceny]


def blok_kv(q_l, q_s, okno=5, **kw):
    """Блок с `ili = kvantil` и порогами основного условия, которые не выполняются (50): сигнал даёт только `kvantil`."""
    return dict(porog_storon={"dlinnye": 50.0, "korotkie": 50.0}, ili={"sila": "kvantil", "okno": okno, "porog_storon": {"dlinnye": q_l, "korotkie": q_s}}, **kw)


def storona(ceny, q_l, q_s, okno=5, e=0, modul=None, **kw):
    """Сторона сделки AFLT в последний день цен ceny (None — сделки нет); модуль — настоящий `razryv_otkr` либо мутантная копия."""
    from moex_volatility.kontr.pravila import razryv_otkr
    p = H53.pravila_s(**blok_kv(q_l, q_s, okno, **kw))
    sd = [x for x in T49.sd(T49.ist(dni_cen(ceny)), p, e, modul=modul or razryv_otkr) if x[0] // NB == len(ceny) - 1]
    return sd[0][4] if sd else None


# история, на которой строятся примеры `kvantil` (окно 5): |g| дней 3…7 = 0,01; 0,0099; 0,02; 0,0196; 0 (день 3 и день 8 при цене 101 дают одно и то же число — ничья)
CENY = [100.0, 100.0, 100.0, 101.0, 100.0, 102.0, 100.0, 100.0]


def doli(ceny, okno, k):
    """Независимый ответ: доля значений |g| дней k−okno … k−1 строго меньших |g(k)| (циклом); None — в окне есть день без g."""
    g = [None] + [ceny[i] / ceny[i - 1] - 1.0 for i in range(1, len(ceny))]
    if k - okno < 1:
        return None
    return sum(abs(g[j]) < abs(g[k]) for j in range(k - okno, k)) / float(okno)
