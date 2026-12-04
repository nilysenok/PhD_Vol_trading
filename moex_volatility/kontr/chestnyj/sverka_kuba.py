"""K6: сверка куба. 20 случайных (стратегия, бумага, комбинация, год, исполнение, комиссия), зерно объявлено (по умолчанию 20261204):
значения девяти полей ячейки равны независимому прямому расчёту «из позиций и цен» (цикл по дням, формулы PRAVILA, логарифмы из open/close);
и для исполнения «закрытие d», комиссии 0,05 % ячейка равна тому, что даёт `metriki.py` на срезе года (20 других случайных ячеек).
"""
import math
import sys

import numpy as np

from .. import metriki
from . import dvizhok, tri_ispolneniya as isp
from .kub_chtenie import Kub


def pryamo(p, op, cl, a, b, e, c):
    """Девять полей ячейки: строки [a, b), p — позиции, op/cl — open/close ряда. Независимо от векторных функций."""
    lg = lambda x, y: math.log(x / max(y, 1e-12))
    pp = lambda d: float(p[d - 1]) if d > 0 else 0.0
    q = lambda d: float(p[d]) if e == 0 else ((float(p[d]) if p[d] != 0 else pp(d)) if e == 1 else pp(d))
    s = s2 = cum = 0.0
    dni = vh = vp = win = 0
    peak, dd, last = -math.inf, 0.0, 0.0
    for d in range(a, b):
        if d + 1 < len(cl):
            if e == 0:
                g = p[d] * lg(cl[d + 1], cl[d])
            elif e == 1:
                g = pp(d) * lg(op[d + 1], cl[d]) + p[d] * lg(cl[d + 1], op[d + 1])
            else:
                g = pp(d) * lg(cl[d + 1], cl[d])
        else:
            g = 0.0
        net = g - abs(float(p[d]) - pp(d)) * c
        s += net
        s2 += net * net
        cum += net
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
        act = q(d) != 0
        dni += act
        win += act and net > 0
        if act and (q(d - 1) == 0 if d > 0 else True):
            if d == a:
                vp = 1
            else:
                vh += 1
        last = net
    return np.array([b - a, s, s2, dni, vh, vp, win, dd, last])


def _vyborka(kub, rng, m):
    out = []
    for _ in range(m):
        sid = ("S1", "S2")[rng.integers(2)]
        t = kub.bumagi()[rng.integers(len(kub.bumagi()))]
        k = int(rng.integers(kub.poz(sid, t).shape[0]))
        out.append((sid, t, k, int(kub.goda[rng.integers(len(kub.goda))]), int(rng.integers(3)), int(rng.integers(2))))
    return out


def sverit(papka, zerno=20261204, m=20):
    kub = Kub(papka)
    rng = np.random.default_rng(zerno)
    ok1, strok = 0, []
    for sid, t, k, god, e, ic in _vyborka(kub, rng, m):
        c = kub.ceny(t)
        a, b = kub.granicy_goda(t, god)
        mine = pryamo(np.asarray(kub.poz(sid, t)[k]), c["open"], c["close"], a, b, e, isp.KOMISSII[ic])
        cell = np.asarray(kub.yach(sid, t)[k, kub.goda.index(god), e, ic, :])
        sov = bool(np.allclose(mine, cell, rtol=1e-9, atol=1e-12))
        ok1 += sov
        strok.append(f"  {sid} {t} k={k} {god} {isp.ISPOLNENIYA[e]} {isp.KOMISSII[ic]:.4f}: {'ok' if sov else 'РАСХОЖДЕНИЕ'}")
    ok2 = 0
    for _ in range(m):
        sid = ("S1", "S2")[rng.integers(2)]
        t = kub.bumagi()[rng.integers(len(kub.bumagi()))]
        k = int(rng.integers(kub.poz(sid, t).shape[0]))
        god = int(kub.goda[rng.integers(len(kub.goda))])
        ok2 += sverit_metriki(kub, sid, t, k, god)
    tekst = (f"сверка куба с прямым расчётом: {ok1} из {m} (зерно {zerno})\n" + "\n".join(strok) +
             f"\nсверка «закрытие d», 0,05 % с metriki.py: {ok2} из {m}")
    return ok1 + ok2, 2 * m, tekst


def sverit_metriki(kub, sid, t, k, god):
    """Ячейка (e=0, c=0,05 %) против metriki.chistaya/metriki_bumagi на срезе года (позиция до среза — настоящая предыдущая)."""
    c = kub.ceny(t)
    a, b = kub.granicy_goda(t, god)
    p = np.asarray(kub.poz(sid, t)[k], float)
    net = metriki.chistaya(p[a - 1:b], p[a - 1:b] * c["lr"][a - 1:b], isp.KOMISSII[1])[1:]
    m = metriki.metriki_bumagi(p[a:b], net)
    y = np.asarray(kub.yach(sid, t)[k, kub.goda.index(god), 0, 1, :])
    god_len = max(m["n"] / metriki.BPY, 0.01)
    return int(np.isclose(y[1], net.sum(), rtol=1e-9, atol=1e-12)
               and np.isclose(y[7] * 100, m["prosadka_pct"], rtol=1e-9, atol=1e-10)
               and np.isclose(y[4] / god_len, m["sdelok_v_god"], rtol=1e-9, atol=1e-10)
               and np.isclose(y[3] / y[0] * 100, m["ekspoziciya_pct"], rtol=1e-9, atol=1e-10)
               and np.isclose(isp.sharpe_iz_summ(y[0], y[1], y[2]), m["sharpe_torg"], rtol=1e-8, atol=1e-10)
               and np.isclose((y[6] / y[3] * 100) if y[3] else 0.0, m["pribylnyh_pct"], rtol=1e-9, atol=1e-10))


if __name__ == "__main__":
    ok, vsego, tekst = sverit(sys.argv[1])
    print(tekst)
    sys.exit(0 if ok == vsego else 1)
