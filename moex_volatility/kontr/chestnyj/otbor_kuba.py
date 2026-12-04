"""K6: отбор подхода A, повторённый по позициям куба (strategies_walkforward_v4.py:471-638), для любого исполнения e.

Фазы кода и строки: окно отбора (494, 503) · фаза 1: каждая 2-я риск-комбинация при 20 < len ≤ 200, 3-я при > 200 (523-528);
фильтр Шарп > 0, просадка > −0,30, экспозиция > 5 %, резерв «10 лучших» (542-545), топ-50 (546) · фаза 2: соседи ±1, ±2 по сетке
(551-566), без повторов, топ-20 (572-577) · фаза 3: 24 исполнительных слоя, топ-10 (594-607) · голосование (628-631).
Критерий — чистый Шарп окна при комиссии отбора ic (0 = 0,40 %), исполнении e; формулы побитово как `calc_sharpe_v4` (сырая позиция фазы 1 =
исполнительный слой без фильтров; проверено сверкой с A2_PARAMETRY). Окна: 'pech' — как напечатано, 'chest' — до года Y (K5).
"""
import math

import numpy as np

from . import dvizhok, tri_ispolneniya as isp

EP0 = dict(consec_entry=1, min_hold=0, cooldown_bars=0, min_strength=0.0)


class Okno:
    """Метрики комбинации на окне [WARMUP, E): (Шарп, макс. просадка, экспозиция %) — на лету по позициям куба."""

    def __init__(self, kub, sid, t, god, variant, e, ic):
        self.P, self.c = kub.poz(sid, t), kub.ceny(t)
        self.a0, self.E = kub.okno_strok(t, god, variant)
        self.e, self.comm = e, isp.KOMISSII[ic]
        self.kesh = {}

    def __call__(self, k):
        if k not in self.kesh:
            c, e = self.c, self.e
            p = np.asarray(self.P[k, :self.E], float)
            net = isp.chistaya(p, e, c["lr"][:self.E], c["lo"][:self.E], c["lc"][:self.E], self.comm)[self.a0:]
            q = isp.v_pozicii(p, e)[self.a0:]
            s = np.std(net, ddof=1)
            sh = 0.0 if s < 1e-12 else np.mean(net) / s * math.sqrt(252)
            cum = np.cumsum(net)
            self.kesh[k] = (sh, float((cum - np.maximum.accumulate(cum)).min()), np.count_nonzero(q) / len(q) * 100)
        return self.kesh[k]


def _kombo(i, j, nr, ne, ie):
    return (i * nr + j) * ne + ie


def otbor(kub, sid, t, god, variant, e, ic=0):
    """Возвращает {'top10': [(k, шарп)], 'rezerv': bool} для клетки (стратегия, бумага, год)."""
    sg, rg, eg = dvizhok.seti(sid)
    nr, ne = len(rg), len(eg)
    ep0 = eg.index(EP0)
    m = Okno(kub, sid, t, god, variant, e, ic)
    coarse = list(range(0, nr, 3)) if nr > 200 else list(range(0, nr, 2)) if nr > 20 else list(range(nr))
    res = []
    for i in range(len(sg)):
        for j in coarse:
            sh, dd, ex = m(_kombo(i, j, nr, ne, ep0))
            res.append((i, j, sh, dd, ex))
    passing = [r for r in res if r[2] > 0 and r[3] > -0.30 and r[4] > 5]
    rezerv = not passing
    if rezerv:
        passing = sorted(res, key=lambda x: x[2], reverse=True)[:10]
    top50 = sorted(passing, key=lambda x: x[2], reverse=True)[:50]
    fine, seen = [], set()
    for i, j, sh, dd, ex in top50:
        seen.add((i, j))
        for jn in sorted({j + d for d in (-2, -1, 1, 2) if 0 <= j + d < nr}):
            if (i, jn) in seen:
                continue
            seen.add((i, jn))
            s2, d2, x2 = m(_kombo(i, jn, nr, ne, ep0))
            fine.append((i, jn, s2, d2, x2))
    dedup = {}
    for i, j, sh, dd, ex in top50 + fine:
        if (i, j) not in dedup or sh > dedup[(i, j)][2]:
            dedup[(i, j)] = (i, j, sh, dd, ex)
    top20 = sorted(dedup.values(), key=lambda x: x[2], reverse=True)[:20]
    best = [(k, m(k)[0]) for i, j, *_ in top20 for k in (_kombo(i, j, nr, ne, x) for x in range(ne))]
    top10 = sorted(best, key=lambda x: x[1], reverse=True)[:10]
    return {"top10": top10, "rezerv": rezerv}


def pozicii_goda(kub, sid, t, god, top10):
    """Позиции года (голосование топ-10) как int8 на строках [ys, ye) года."""
    a, b = kub.granicy_goda(t, god)
    st = np.asarray(kub.poz(sid, t)[[k for k, _ in top10]][:, a:b], float)
    return dvizhok.golos(st).astype(np.int8)


def klejka(kub, variant, e, ic=0, goda=(2022, 2023, 2024, 2025), bumagi=None, sids=dvizhok.STRATEGII):
    """Все клетки (стратегия, бумага, год) одного варианта и исполнения: {(sid, t, god): {...top10, rezerv, poz}}."""
    out = {}
    for t in (bumagi or kub.bumagi()):
        for sid in sids:
            for g in goda:
                r = otbor(kub, sid, t, g, variant, e, ic)
                r["poz"] = pozicii_goda(kub, sid, t, g, r["top10"])
                out[(sid, t, g)] = r
    return out
