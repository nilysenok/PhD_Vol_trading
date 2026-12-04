"""K6, R2: параметры, лучшие по прошлому («всё до года Y», окно 'chest' — без последней сессии года Y−1), против лучших в году Y.
Полная сетка, исполнение «закрытие d», обе комиссии (0,40 % и 0,05 %). Шарп комбинации — из ячеек куба.
Ничьи (например, нулевой Шарп у комбинаций без сделок) в топах разрешаются по меньшему индексу комбинации; перцентили и Спирмен — по средним рангам.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .. import pozicii_a
from . import dvizhok
from .kub_chtenie import Kub

GODA = (2022, 2023, 2024, 2025)


def _forma_signala(sid):
    swf, _ = pozicii_a.zagruzit_kod()
    return tuple(len(v) for _, v in sorted(swf.SIGNAL_GRIDS[sid].items()))


def _top(v, m=10):
    return np.argsort(-v, kind="stable")[:m]


def _pct(v, idx):
    """Перцентиль (0–100, средние ранги) значений v[idx] среди всех v."""
    return rankdata(v, method="average")[idx] / len(v) * 100


def kletka(kub, sid, t, god, ic):
    past = kub.sharpe_okna(sid, t, god, "chest", 0, ic)
    year = kub.sharpe_goda(sid, t, god, 0, ic)
    tp, ty = _top(past), _top(year)
    sg, rg, eg = dvizhok.seti(sid)
    forma = _forma_signala(sid)
    sig = lambda k: np.array(np.unravel_index(dvizhok.razlozhit(sid, k)[0], forma))
    ra, rb = rankdata(past), rankdata(year)
    rho = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else np.nan
    return {"strategiya": sid, "bumaga": t, "god": god, "komissiya_pct": [0.40, 0.05][ic], "spearman": rho,
            "peresechenie_top10": len(set(tp) & set(ty)),
            "perc_v_godu_luchshej_po_proshlomu": float(_pct(year, tp[0])),
            "perc_v_godu_top10_po_proshlomu_srednij": float(_pct(year, tp).mean()),
            "perc_po_proshlomu_luchshej_v_godu": float(_pct(past, ty[0])),
            "perc_po_proshlomu_top10_goda_srednij": float(_pct(past, ty).mean()),
            "rasstoyanie_signal_shagov": int(np.abs(sig(tp[0]) - sig(ty[0])).sum()),
            "rasstoyanie_sluchajnoj_pary_shagov": sum((n * n - 1) / (3 * n) for n in forma),   # E|i−j| для равномерных i, j из n значений
            "sharpe_goda_luchshej_po_proshlomu": float(year[tp[0]]), "sharpe_goda_luchshej_v_godu": float(year[ty[0]]),
            "sharpe_goda_srednij_po_setke": float(year.mean()), "n_komb": len(year)}


def tablica(papka, bumagi=None, log=print):
    kub = Kub(papka)
    rows = []
    for t in (bumagi or kub.bumagi()):
        for sid in dvizhok.STRATEGII:
            for god in GODA:
                for ic in (0, 1):
                    rows.append(kletka(kub, sid, t, god, ic))
        log(f"  R2: {t}")
    df = pd.DataFrame(rows)
    chisl = [c for c in df.columns if c not in ("strategiya", "bumaga", "god", "komissiya_pct", "n_komb")]
    po_b = df.groupby(["strategiya", "bumaga", "komissiya_pct"], as_index=False)[chisl].mean().assign(god="svod_po_bumage")
    po_s = df.groupby(["strategiya", "komissiya_pct"], as_index=False)[chisl].mean().assign(god="svod_po_strategii", bumaga="vse")
    return pd.concat([df.assign(god=df.god.astype(str)), po_b, po_s], ignore_index=True)
