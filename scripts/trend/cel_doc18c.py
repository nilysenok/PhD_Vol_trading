"""Т-009, Л47: дополнительные разделы CEL_KRUG18.md. MA: показатели каждого участника ансамбля отдельно (длины 40, 45, 50, 55, 60, 75, 100 с тем же режимом выхода — строки реестра, в том числе справочные `MAu`) и разброс
Шарпа участников. MA, MB: число дней «полного выхода» (последний день позиции бумаги, `cel_doc15c.day_kinds`) против основы и доля прибыльных среди них. MC: наибольшее число бумаг в позиции одновременно, среднее
число и средняя длина позиции (подряд идущих дней бумаги в позиции) против основы. Всё — по сохранённым рядам разработки и реестру; прибыльный день — доходность дня после комиссии больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc16c as C16  # noqa: E402
import cel_doc18b as B18  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

pct = C16.pct


def part_name(n, xe):
    """Имя точки-участника: S3 с каналом N (M = N) и тем же режимом выхода (`xd` — xe)."""
    if n == 50:
        return G18.S3X if xe else G18.S3F
    return f"S3-H1-N{n}-MN-L-f0{'+xd' if xe else ''}+dm63a63top3wNu+dv"


def parts_of(pt):
    """Имена участников ансамбля S3 точки pt."""
    return [part_name(n, bool(pt.xe)) for n in pt.ens]


def ma_blocks(by, ids):
    """(участники отдельно: шесть показателей; ансамбль и разброс Шарпа участников: Шарп ансамбля, наименьший и наибольший Шарп участников, разброс (наибольший − наименьший), положение ансамбля)."""
    allp, nodes = G18.all_by_name18(), G18.family_nodes("MA")
    used = sorted({(n, bool(allp[x].xe)) for x in nodes for n in allp[x].ens}, key=lambda t: (t[1], t[0]))
    perf = [[f"N{n}{'x' if xe else ''}"] + B11.perf(by.loc[part_name(n, xe)]) for n, xe in used]
    rows = []
    for x in nodes:
        sh = [float(by.loc[p, "sharpe"]) for p in parts_of(allp[x])]
        e = float(by.loc[x, "sharpe"])
        rows.append([ids[x], f"{e:.3f}", f"{min(sh):.3f}", f"{max(sh):.3f}", f"{max(sh) - min(sh):.3f}", "ниже" if e < min(sh) else "выше" if e > max(sh) else "между"])
    return B18.block(B18.HEADS["perf"][:1] + ["Шарп", "дох.%", "экс.%", "сд/г", "прос.%", "приб.%"], perf), B18.block(["id", "ансамбль", "мин.уч", "макс.уч", "разбр.", "полож."], rows)


def exit_rows(by, ids, names, path_of):
    """Строки: id, дней полного выхода точки, у основы, доля прибыльных среди дней выхода точки и основы, %."""
    out = []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B18.ref_of(n)))
        out.append([ids[n], d["cnt"][1], b["cnt"][1], pct(d["win"][1], d["cnt"][1]), pct(b["win"][1], b["cnt"][1])])
    return out


def position_stats(path, win=None):
    """(наибольшее число бумаг в позиции в один день, среднее число бумаг в позиции по дням окна, средняя длина позиции — дней подряд в позиции у бумаги, число позиций) по сохранённому ряду разработки."""
    wc, _ = R.load_series(path)
    rows = M.rows_of(wc, *(win or R.WIN["full"]))
    act = np.abs(wc.P[rows]) > 0
    starts = act & ~np.vstack([np.zeros((1, act.shape[1]), bool), act[:-1]])
    n = int(starts.sum())
    cnt = act.sum(axis=1)
    return int(cnt.max()), float(cnt.mean()), float(act.sum() / n) if n else 0.0, n


def mc_rows(ids, names, path_of, stats):
    """(строки «число бумаг»: id, наибольшее число бумаг на местах на одном баре (`maxn`, `cel/vol_krug18.json`) и наибольшее число бумаг с позицией в один день — точка и основа; строки «длина»: id, среднее
    число бумаг по дням, средняя длина позиции в днях (точка, основа) и отношение длин)."""
    num, ln = [], []
    for n in names:
        ref = B18.ref_of(n)
        a, b = position_stats(path_of(n)), position_stats(path_of(ref))
        num.append([ids[n], stats[n]["maxn"], stats[ref]["maxn"], a[0], b[0]])
        ln.append([ids[n], f"{a[1]:.2f}", f"{b[1]:.2f}", f"{a[2]:.1f}", f"{b[2]:.1f}", f"{a[2] / b[2]:.2f}" if b[2] else "—"])
    return num, ln


def sections(by, ids, path_of, stats):
    """Разделы MA (участники, разброс), «день полного выхода» (MA, MB), MC (число бумаг, длина позиции)."""
    perf, spread = ma_blocks(by, ids)
    ex, (num, ln) = [n for f in ("MA", "MB") for n in G18.family_nodes(f)], mc_rows(ids, G18.family_nodes("MC"), path_of, stats)
    out = ["Участники ансамблей MA отдельно (`N{длина}`; `x` — выход раз в день): шесть показателей по реестру:", "", perf, "",
           "Ансамбль и его участники: Шарп ансамбля, наименьший и наибольший Шарп участников его набора, разброс Шарпа участников, положение ансамбля:", "", spread, "",
           "Дни полного выхода (последний день позиции бумаги) за 2015–2021: точка, её основа; доля прибыльных среди этих дней, %: точка, основа:", "",
           B18.block(["id", "дней", "осн", "приб.%", "осн.%"], exit_rows(by, ids, ex, path_of)), "",
           "MC: наибольшее число бумаг одновременно — на одном баре на местах (`бар`) и в один день с позицией (`день`; внутри дня выход одной бумаги и вход другой считаются обеими): точка, основа:", "",
           B18.block(["id", "бар", "осн", "день", "осн"], num), "",
           "MC: среднее число бумаг в позиции по дням, средняя длина позиции в днях (подряд идущих дней бумаги в позиции): точка, основа; отношение длин:", "",
           B18.block(["id", "ср.бум", "осн", "дл.дн", "осн", "дл/осн"], ln)]
    return out


if __name__ == "__main__":
    assert part_name(50, False) == G18.S3F and part_name(50, True) == G18.S3X and part_name(60, True) == "S3-H1-N60-MN-L-f0+xd+dm63a63top3wNu+dv"
    print("OK")
