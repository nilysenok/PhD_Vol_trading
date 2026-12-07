"""Т-009, Л44: «из чего складывается доля прибыльных дней» для CEL_KRUG16.md — по сохранённому ряду разработки точки: как в круге 15 (`cel_doc15c`: дни входа, выхода и прочие, доля прибыльных среди каждого вида, по годам) и
дополнительно: доля прибыльных дней по всем парам бумага × день вместе и как среднее по бумагам (определение карточки: бумага без дней в позиции входит нулём), число бумаг с менее чем MIN_DAYS днями в позиции
за период и их доля прибыльных дней (по их дням вместе), заходы бумаг в отбор и средняя длина захода (из `cel/vol_krug16.json`, считает `cel_sel16.selection_runs`). Прибыльный день — доходность дня после
комиссии (`G − C` сохранённого ряда) больше нуля; день входа — первый день позиции, день выхода — последний (`cel_doc15c.day_kinds`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc15c as C15  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

MIN_DAYS = 50
YEARS, KINDS, pct, day_kinds = C15.YEARS, C15.KINDS, C15.pct, C15.day_kinds


def decompose(path, win=None):
    """Как `cel_doc15c.decompose` плюс 'tick': [[дней в позиции, прибыльных] по каждой из 17 бумаг] и 'mean': среднее по 17 бумагам доли прибыльных дней, % (бумага без дней — 0)."""
    wc, _ = R.load_series(path)
    rows = M.rows_of(wc, *(win or R.WIN["full"]))
    cnt, wins = np.zeros(3, int), np.zeros(3, int)
    year = {y: np.zeros(2, int) for y in YEARS}
    tick = []
    for j in range(M.NT):
        m = rows & wc.M[:, j]
        days = wins_j = 0
        if m.any():
            pos, net, yr = wc.P[m, j], wc.G[m, j] - wc.C[m, j], wc.dates[m].astype("datetime64[Y]").astype(int) + 1970
            k = day_kinds(pos)
            for i in (1, 2, 3):
                cnt[i - 1] += int((k == i).sum())
                wins[i - 1] += int(((k == i) & (net > 0)).sum())
            for y in YEARS:
                sel = (k > 0) & (yr == y)
                year[y] += (int(sel.sum()), int((sel & (net > 0)).sum()))
            days, wins_j = int((k > 0).sum()), int(((k > 0) & (net > 0)).sum())
        tick.append([days, wins_j])
    mean = 100 * float(np.mean([w / d if d else 0.0 for d, w in tick]))
    return {"n": int(cnt.sum()), "cnt": cnt.tolist(), "win": wins.tolist(), "year": {y: v.tolist() for y, v in year.items()}, "tick": tick, "mean": mean}


def few_days(d, lim=MIN_DAYS):
    """(число бумаг с менее чем lim днями в позиции (в том числе без дней), из них совсем без дней, прибыльных дней среди дней этих бумаг, дней этих бумаг)."""
    few = [(n, w) for n, w in d["tick"] if n < lim]
    return len(few), sum(1 for n, _ in few if n == 0), sum(w for _, w in few), sum(n for n, _ in few)


def share_rows(ids, items, stats):
    """Блоки: (дни: id, дней, вх%, вых%, ост%), (приб.: id, вход, выход, прочие, общая, среднее по 17 бумагам, wr_t реестра), (годы), (малые: id, бумаг<50, без дней, приб.% их дней), (заходы: id, заходов, ср.длина сес., ср. периодов).
    items — [(имя, {decompose}, wr_t)]; stats — {имя: статистика из `vol_krug16.json`}."""
    days, prof, years, few, runs = [], [], [], [], []
    for n, d, wr in items:
        c, w, tot = d["cnt"], d["win"], d["n"]
        days.append([ids[n], tot] + [pct(x, tot) for x in c])
        prof.append([ids[n]] + [pct(a, b) for a, b in zip(w, c)] + [pct(sum(w), tot), f"{d['mean']:.1f}", f"{wr:.1f}"])
        years.append([ids[n]] + [pct(d["year"][y][1], d["year"][y][0]) for y in YEARS] + [pct(sum(w), tot)])
        k, z, fw, fd = few_days(d)
        few.append([ids[n], k, z, pct(fw, fd)])
        st = stats.get(n)
        runs.append([ids[n]] + (["—"] * 3 if st is None or "sel_runs" not in st else [st["sel_runs"], f"{st['sel_ses']:.0f}", f"{st['sel_per']:.1f}"]))
    return days, prof, years, few, runs


if __name__ == "__main__":
    d = {"tick": [[0, 0], [10, 4], [49, 20], [50, 30], [200, 100]]}
    assert few_days(d) == (3, 1, 24, 59) and pct(24, 59) == "40.7" and pct(0, 0) == "—"
    print("OK")
