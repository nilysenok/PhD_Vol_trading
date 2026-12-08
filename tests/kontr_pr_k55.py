"""K55: общее для тестов `test_kontr_pr_k55_*` — синтетика `razryv_otkr.rynok_bar1`, `pered`, `zapas_do_celi` (10-минутные бары руками, помощники K28, K48, K49, K50, K51, K53). Сети и настоящих данных нет.

17 бумаг (`rynok_bar1`): история `T49.HIST20`, день D = 24; `dni17r(z, r1, r2)` — день D бумаги: открытие с |z| = s (`T49.otkr`), закрытие первого бара o·(1 + r1), закрытие второго o·(1 + r2) (r2 по умолчанию = r1), дальше плоско.
Одна бумага AFLT (`pered`): `zakr_pered(*хвост)` — 24 закрытия `HIST20` с заменой последних; `dd_pered` — день D с открытием на |z| = 3 от σ по этим закрытиям (независимо посчитанной `sig20`).
Одна бумага AFLT (`zapas_do_celi`): история `K.ISTORIYA` (C(D−1) = 101), D = 6, окно 5, цель 0,5; `dd_zapas(o, c1, o2)` — бар 0: открытие o, закрытие c1; бар 1 и дальше плоско на o2.
"""
import math
import statistics

import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k50 as T50
import kontr_pr_k51 as T
import kontr_pr_k53 as H
from moex_volatility.kontr.pravila import razryv_otkr, vnutridnevnye as vn

BUMAGI = T.BUMAGI
BAR_D = 24


def bary_dnya(o, c1, c2=None, o2=None):
    """День из 12 баров: бар 0 — (o, c1), бар 1 — открытие o2 (по умолчанию c1), закрытие c2 (по умолчанию c1), дальше плоско на c2."""
    c2 = c1 if c2 is None else c2
    o2 = c1 if o2 is None else o2
    b = lambda a, c: (a, max(a, c), min(a, c), c)
    return [b(o, c1), b(o2, c2)] + [(c2, c2, c2, c2)] * 10


def dni17r(z=None, r1=None, r2=None, bez_d=()):
    """{тикер: дни}: z — {тикер: z разрыва}; r1 — {тикер: доходность первого бара} (по умолчанию 0), r2 — {тикер: доходность закрытия второго бара к открытию дня} (по умолчанию = r1); bez_d — тикеры без дня D."""
    out = {}
    for t in BUMAGI:
        s = (z or {}).get(t, 0.0)
        o = T49.otkr(abs(s), -1 if s < 0 else 1)
        a = (r1 or {}).get(t, 0.0)
        b = (r2 or {}).get(t, a)
        out[t] = [K.pl(c) for c in T49.HIST20] + ([] if t in bez_d else [bary_dnya(o, o * (1.0 + a), o * (1.0 + b))])
    return out


def storony(dni, p, e=0, modul=None):
    """{тикер: сторона первой сделки} по бумагам dni (источник строится заново)."""
    return T.sd17(dni, p, None, modul, e)


def porcha17(dni, bar, seed, den=BAR_D):
    """Копия dni: у каждой бумаги в дне D — бары с номера bar, во всех следующих днях — все бары случайные."""
    return {t: T50.isportit(dd, den, bar, seed + i) for i, (t, dd) in enumerate(dni.items())}


def oracul_rynok(vid, z, r1, bez_d=()):
    """Независимый ответ {тикер: сторона} для отбора `rynok_bar1` = vid: цикл по бумагам, медиана `statistics.median` по остальным с днём D; z — {тикер: z разрыва} (сигнал только у них, `|z| = 3 > 1,5`)."""
    out = {}
    for t, zz in z.items():
        drugie = [r1.get(u, 0.0) for u in BUMAGI if u != t and u not in bez_d]
        if len(drugie) < 5:
            continue
        m, s = statistics.median(drugie), (1.0 if zz > 0 else -1.0)
        ok = {"protiv": s * m < 0, "po": s * m > 0, "otn_protiv": s * (r1.get(t, 0.0) - m) < 0}[vid]
        if ok:
            out[t] = -s                                                   # длинная при разрыве вниз
    return out


# ---- pered: одна бумага --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def zakr_pered(*hvost):
    """24 закрытия `HIST20`, последние len(hvost) заменены."""
    c = list(T49.HIST20)
    c[24 - len(hvost):] = hvost
    return c


def sig20(c):
    """σ (ddof = 1) логарифмических доходностей последних 20 дней, циклом."""
    return statistics.stdev([math.log(c[i] / c[i - 1]) for i in range(len(c) - 20, len(c))])


def dd_pered(c, storona=-1, d_zakr=None):
    """Дни по закрытиям c и день D: открытие на |z| = 3 (z по `sig20`), сторона −1 — вниз; закрытие дня D — d_zakr (по умолчанию открытие)."""
    o = c[-1] * math.exp(storona * 3.0 * sig20(c))
    return [K.pl(x) for x in c] + [bary_dnya(o, o if d_zakr is None else d_zakr)]


def p_pered(**kw):
    return T49.pravila(okno=20, porog=1.5, maks_signalov=17, **kw)


def vhod_pered(dd, pered, e=0, modul=razryv_otkr):
    """Сделка AFLT дня D при `pered` (допуск — настоящий `vnutridnevnye.dopusk`); сделки прежних дней истории (у `HIST20` бывают разрывы) не в счёт."""
    x = H.vhod(dd, p_pered(pered=pered), e, vn_mod=vn, modul=modul)
    return x if x is not None and x[0] >= BAR_D * 12 else None


# ---- zapas_do_celi: одна бумага ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def dd_zapas(o, c1, o2, posle=()):
    return [K.pl(c) for c in K.ISTORIYA] + [bary_dnya(o, c1, o2=o2, c2=o2)] + list(posle)


def p_zapas(x, **kw):
    return H.pravila_s(okno=5, porog=1.5, zapas_do_celi=x, **kw)


def zapas_ruchnoj(E, U, storona):
    """Запас, %: независимая формула по сторонам."""
    return (U - E) / E * 100.0 if storona > 0 else (E - U) / E * 100.0


def isportit_posle(dd, k, bar, seed, ostavit_otkrytie=False):
    """Копия дней dd: в дне k — бары с номера bar, во всех следующих днях — все бары случайные; ostavit_otkrytie — у бара bar остаётся открытие (порча только high, low, close)."""
    out = T50.isportit(dd, k, bar, seed)
    if ostavit_otkrytie:
        out[k][bar] = (dd[k][bar][0],) + out[k][bar][1:]
    return out


__all__ = ["np"]
