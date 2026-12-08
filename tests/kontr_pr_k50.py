"""K50: общее для тестов `test_kontr_pr_k50_*` — синтетика `razryv_otkr.maks_signalov_storony`, `cel_storon`, `povtor` (10-минутные бары руками, помощники K28, K37, K49). Сети и настоящих данных нет.

Короткая история `K.ISTORIYA` (C(D−1) = 101), день D = 6 (бары 72…83 при 12 барах), окно 5, порог 1,5: разрыв вниз до `VN` = 101·exp(−0,05) — длинная; цель U = `UD` = O + 0,5·(101 − O).
`den(c, n, b3=(o, h, l, c))` — день из n баров, плоский c, с заменой баров по номеру. `DEN12` — день D для `povtor` (e = 0: блок 72 → 73 по цели; повтор 1: 74 → 76; повтор 2: 77 → 78;
вход в бар 77 — последний, при котором после бара входа остаётся 6 баров). Для 17 бумаг — помощники K37 (`H.istochnik17`, `H.variant37`, `H.sdelki17`, `H.torgovali`).
"""
import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T
import kontr_pr_k37 as H

VN, UD = T.VNIZ, T.U_DL
PLOSKIJ = (VN, VN, VN, VN)


def den(c, n=12, **bary):
    """День из n баров: плоский c; bary — {'b3': (o, h, l, c)} — замены по номеру бара."""
    b = {int(k[1:]): v for k, v in bary.items()}
    return [b.get(i, (c, c, c, c)) for i in range(n)]


def plosk(c):
    return (c, c, c, c)


DEN12 = den(95.0, b0=PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=plosk(96.0), b3=plosk(96.0), b4=(96.0, 98.6, 96.0, 96.0), b5=plosk(95.0), b6=(95.0, 98.6, 95.0, 95.0))


def dd_(day, *posle):
    """Короткая история + день D = day + дни posle."""
    return [K.pl(c) for c in K.ISTORIYA] + [day] + list(posle)


def rt(*x):
    return tuple(round(float(v), 9) for v in x)


def tr(dd, p, e=0, modul=None, **kw):
    """Сделки AFLT как кортежи (бар входа, цена входа, бар выхода, цена выхода, сторона), округление 9 знаков."""
    from moex_volatility.kontr.pravila import razryv_otkr
    return [rt(*t[:5]) for t in T.sd(T.ist(dd), p, e, modul=modul or razryv_otkr, **kw)]


def isportit(dd, k, bar, seed):
    """Копия дней dd: в дне k — бары с номера bar, во всех следующих днях — все бары случайные (100 ± до 30 %)."""
    rng = np.random.default_rng(seed)
    out = [list(d) for d in dd]                                      # независимые списки дней (у `H.dni_z` день D и D+1 — один и тот же объект)
    for j in range(k, len(dd)):
        for i in range(bar if j == k else 0, len(dd[j])):
            out[j][i] = T48.sluchajnyj_bar(rng, 100.0 * rng.uniform(0.7, 1.3))
    return out


# ---- 17 бумаг ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
LONG, SHORT = -5.0, 5.0                  # разрыв 5σ вниз (длинная) и вверх (короткая): |z| = 5 > порога 1,5


def sd17(sig, blok, modul=None, bumagi=H.BUMAGI, tikery=H.BUMAGI, porcha=None, **kw):
    """Сделки S1 по 17 бумагам {e: {тикер: массив (k, 4)}}; sig — {тикер: z разрыва дня D}, blok — поля блока `razryv_otkr`."""
    from moex_volatility.kontr.pravila import razryv_otkr
    ist, n = H.istochnik17(sig, tikery=tikery, porcha=porcha)
    p = variant17(blok, **kw).S1
    return H.sdelki17(ist, p, tuple(bumagi), n=n, modul=modul or razryv_otkr)


def variant17(blok, **kw):
    """Вариант: S1 (`z`, окно 5, порог 1,5) и S2 (`polosa_doh`) с блоком `razryv_otkr` (поля `blok` — в оба блока; допустимо при `porog_storon`, `ili`, `zapret_korotkih`)."""
    return K.variant_(K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5), **blok}, **kw), K.pravila_d("razryv_otkr", {**K.ro("polosa_doh", 5, 1.5), **blok}, **kw))


def torg(sd, e=0):
    """{тикер: сторона первой сделки} по исполнению e."""
    return {t: float(a[0, 1]) for t, a in sd[e].items() if len(a)}
