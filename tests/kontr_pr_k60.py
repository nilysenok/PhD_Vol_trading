"""K60: общее для тестов `test_kontr_pr_k60_*` — синтетика `razryv_otkr.sklonnost`, `bez_bumag`, `filtr_korotkih` (10-минутные бары руками, помощники K28, K48, K49, K51). Сети и настоящих данных нет.

Одна бумага AFLT (`sd`): история — дни с заданными открытием и закрытием, день D = конец истории; σ20 — по последним 20 доходностям закрытий (ddof = 1), открытие дня D с |z| = s (`dni_zakr`, `dni_gv`).
`dni_gv(g, v)`: день i открывается на C(i−1)·(1 + g[i]) и закрывается на O(i)·(1 + v[i]) (день 0 открывается на 100) — известные разрыв и движение дня, а значит известная корреляция ρ.
Допуск полей K60 — `dopusk_k60.primenit` (модуль-аргумент `dk` — настоящий либо мутантная копия); 17 бумаг — `kontr_pr_k51` (`dni17`, `sd17`).
"""
import math
import types
from pathlib import Path

import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import dopusk_k60, razryv_otkr, vnutridnevnye as vn

BUMAGI = T.BUMAGI
Z17 = {"AFLT": -3.0, "LKOH": -3.0, "SBER": -3.0}


def sigma20(zakr):
    return float(np.std(np.diff(np.log(zakr))[-20:], ddof=1))


def dni_zakr(zakr, s=3.0, storona=-1, c_d=None):
    """Плоские дни по закрытиям zakr и день D: открытие с |z| = s (storona −1 — вниз, длинная; +1 — вверх, короткая), закрытие c_d (по умолчанию — открытие)."""
    o = zakr[-1] * math.exp(storona * s * sigma20(zakr))
    return [K.pl(c) for c in zakr] + [T48.den(o if c_d is None else c_d, o)]


def dni_gv(g, v, s=3.0, storona=-1, c_d=None):
    """Дни 0…n−1 с разрывом g[i] (i ≥ 1) и движением v[i] и день D = n (|z| = s). Возвращает (дни, закрытия, открытия)."""
    cl, op, prev = [], [], 100.0
    for i in range(len(v)):
        o = 100.0 if i == 0 else prev * (1.0 + g[i])
        prev = o * (1.0 + v[i])
        op.append(o)
        cl.append(prev)
    o_d = prev * math.exp(storona * s * sigma20(cl))
    dni = [T48.den(c, o) for c, o in zip(cl, op)] + [T48.den(o_d if c_d is None else c_d, o_d)]
    return dni, cl, op


def seriya_gv(n=24, k=-0.7, seed=None, amp=1.0):
    """(g, v) длины n: разрыв — известная непостоянная последовательность (масштаб amp), v = k · g (|ρ| = 1) либо, при seed, случайные g и v."""
    if seed is not None:
        rng = np.random.default_rng(seed)
        return list(rng.normal(0, 0.01, n)), list(rng.normal(0, 0.01, n))
    g = [amp * (0.004 * ((i * 7) % 5 - 2) + 0.001 * (i % 3)) for i in range(n)]
    return g, [k * x for x in g]


def pravila(**kw):
    return T.pravila(**kw)


def sd(dni, p, e=0, dk=None, ind=None, modul=razryv_otkr):
    """Сделки AFLT блока `modul.sdelki` — список [(бар входа, цена входа, бар выхода, цена выхода, сторона)]; ind — закрытия индекса по дням (`rynok`).
    Допуск баров: `dk = None` — настоящий `vnutridnevnye.dopusk` (все поля), иначе только `dk.primenit` (поля K60; настоящий модуль либо мутантная копия)."""
    ist = K.istochnik(dni) if ind is None else K.istochnik(dni, ind=K.indeks_df(len(dni), close=ind))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    chislo = razryv_otkr.chislo_signalov(ist, p, False, "osnovnaya", None) if p.razryv_otkr.maks_signalov is not None else None
    dop = vn.dopusk(ist, vh, "AFLT", p, False, "osnovnaya") if dk is None else dk.primenit(ist, vh, "AFLT", p, "osnovnaya", *(np.ones(vh.n, dtype=bool),) * 2)
    return modul.sdelki(vh, vn.Dni(vh), dop, p, e, 0, None, chislo)


def storona(dni, p, e=0, **kw):
    """Сторона сделки AFLT в последний день (день D; сделки истории не считаются): +1 длинная, −1 короткая, либо None."""
    x = [s for s in sd(dni, p, e, **kw) if s[0] >= K.NB * (len(dni) - 1)]
    return float(x[0][4]) if x else None


def torg_D(dni, p, e=0, den=24):
    """{тикер: сторона} сделок дня `den` (по умолчанию D = 24) блока `razryv_otkr.baru` по бумагам dni = {тикер: дни} (полный путь: допуск, `maks_signalov`, вес)."""
    x = T.baru17(T.istochnik(dni), p, None, tuple(dni), es=(e,))
    return {t: float(a[0][a[0][:, 0] >= K.NB * den][0, 1]) for t, a in x[3][e].items() if len(a[0]) and (a[0][:, 0] >= K.NB * den).any()}


def kopiya(modul, staroe=None, novoe=None, **zamena):
    """Копия модуля `modul` с заменой `staroe` → `novoe` (ровно одно вхождение; без `staroe` — без замены) и подменой атрибутов `zamena` после загрузки."""
    tekst = Path(modul.__file__).read_text(encoding="utf-8")
    if staroe is None:
        staroe = novoe = "\n"
    assert staroe == "\n" or tekst.count(staroe) == 1, f"мутант: {staroe!r} встречается {tekst.count(staroe)} раз"
    m = types.ModuleType(modul.__name__ + "_mut")
    m.__package__, m.__file__ = modul.__package__, modul.__file__
    exec(compile(tekst.replace(staroe, novoe), modul.__file__, "exec"), m.__dict__)
    for k, x in zamena.items():
        setattr(m, k, x)
    return m
