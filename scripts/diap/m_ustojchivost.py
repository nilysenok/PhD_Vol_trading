"""M1, п. 5 и 6 разбора: устойчивость ранга конфигураций и число сделок на окне отбора. Одна (стратегия, бумага) за вызов.
Окно «до Y» — честное [WARMUP, индекс(1 января Y) − 1); окно «год Y» — бары года Y [индекс(1 января Y), индекс(1 января Y+1)).
Шарп конфигурации — торговый (mean/std(ddof=1)·√252 чистой доходности, комиссия 0,40 % как в исходном отборе и 0,05 %).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import m_yadro as YD  # noqa: E402
from m_chtenie import Kesh, data_v_indeks  # noqa: E402

GODA = (2022, 2023, 2024, 2025)
KOMISSII = (0.0040, 0.0005)


def okna_goda(kesh, t, god):
    d = kesh.daty(t)
    i0, i1 = data_v_indeks(d, f"{god}-01-01"), data_v_indeks(d, f"{god + 1}-01-01")
    return (kesh.warmup, i0 - 1), (i0, i1)


def _top(sc, k):
    return set(int(c) for c in np.lexsort((np.arange(len(sc)), -sc))[:k])


def _sravnit(sp, sy):
    """Спирмен, место лучшей года в ранжировании прошлого и наоборот (доля от числа конфигураций, 1/C = лучшее), доля общих из 10."""
    rp, ry = rankdata(sp), rankdata(sy)
    rho = float(np.corrcoef(rp, ry)[0, 1]) if rp.std() > 0 and ry.std() > 0 else float("nan")
    bp, by = min(_top(sp, 1)), min(_top(sy, 1))
    c = len(sp)
    return {"spirmen": rho, "mesto_luchshej_goda_v_proshlom": float(rankdata(-sp, "min")[by] / c),
            "mesto_vybrannoj_po_proshlomu_v_godu": float(rankdata(-sy, "min")[bp] / c),
            "sovpadenie_desyatok": len(_top(sp, 10) & _top(sy, 10)) / 10.0,
            "sharp_vybrannoj_v_proshlom": float(sp[bp]), "sharp_vybrannoj_v_godu": float(sy[bp]),
            "sharp_luchshej_goda": float(sy[by])}


def _sdelki(vh, k):
    q = np.quantile(vh, [0.5, 0.9])
    return {f"{k}_konf_menshe_5": int((vh < 5).sum()), f"{k}_konf_menshe_10": int((vh < 10).sum()),
            f"{k}_konf_menshe_20": int((vh < 20).sum()), f"{k}_mediana": float(q[0]), f"{k}_q90": float(q[1]),
            f"{k}_max": float(vh.max())}


def ustojchivost_bumagi(papka, s, t):
    """(строки устойчивости, строки числа сделок) по годам 2022–2025 и двум комиссиям отбора."""
    kesh = Kesh(papka)
    pos, index = kesh.poz(s, t)
    pos = np.asarray(pos)
    ustoj, sdel = [], []
    for god in GODA:
        (a, b), (c, d) = okna_goda(kesh, t, god)
        for comm in KOMISSII:
            sp_u = YD.statistiki_okna(pos, kesh.lr(t), kesh.god_id(t), a, b, comm)
            sy_u = YD.statistiki_okna(pos, kesh.lr(t), kesh.god_id(t), c, d, comm)
            sp, sy = (YD.ocenki(x, n, "sharp")[0][index] for x, n in ((sp_u, b - a), (sy_u, d - c)))
            base = {"strategiya": s, "ticker": t, "god": god, "komissiya": comm}
            ustoj.append({**base, **_sravnit(sp, sy)})
            if comm == KOMISSII[0]:
                vp, vy = sp_u[index, 4], sy_u[index, 4]
                top = sorted(_top(sp, 10))
                sdel.append({**base, "dnej_okna": b - a, **_sdelki(vp, "okno"), **_sdelki(vy, "god"),
                             "desyatka_proshlogo_vhodov_mediana": float(np.median(vp[top])),
                             "desyatka_proshlogo_vhodov_min": float(vp[top].min())})
    return ustoj, sdel


def _rab(a):
    return ustojchivost_bumagi(*a)
