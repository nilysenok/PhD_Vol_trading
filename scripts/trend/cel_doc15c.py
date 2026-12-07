"""Т-009, Л43: «из чего складывается доля прибыльных дней» (CEL_KRUG15.md) — по сохранённому ряду разработки точки: дни в позиции (пары бумага × день, |позиция| > 0), доли дней входа, выхода и остальных,
доля прибыльных среди каждого вида, доля прибыльных дней по годам 2015–2021. День входа — первый день позиции (предыдущий день бумаги без позиции; первый день окна с позицией — тоже вход); день выхода —
последний день позиции (следующий день без позиции; последний день окна выходом не считается), однодневная позиция — день входа; остальные — прочие. Прибыльный день — доходность дня после комиссии
(`G − C` сохранённого ряда, как `cel_metr.ticker_rows`) больше нуля. Доля общая — по всем парам, не среднее по бумагам (как `wr_t`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

YEARS = range(2015, 2022)
KINDS = ("вход", "выход", "прочие")


def day_kinds(pos):
    """Вид каждого дня бумаги по позиции pos (массив по дням): 0 — нет позиции, 1 — день входа, 2 — день выхода, 3 — прочий день в позиции."""
    act = np.abs(pos) > 0
    prev = np.r_[False, act[:-1]]
    nxt = np.r_[act[1:], True]                                                  # день после последнего дня окна считается днём в позиции: выходом он не бывает
    entry = act & ~prev
    exit_ = act & ~entry & ~nxt
    return np.where(entry, 1, np.where(exit_, 2, np.where(act, 3, 0)))


def decompose(path, win=None):
    """{'n': дней в позиции, 'cnt': [входов, выходов, прочих], 'win': [прибыльных среди каждого вида], 'year': {год: (дней, прибыльных)}} по сохранённому ряду path за окно win (по умолчанию — разработка)."""
    wc, _ = R.load_series(path)
    rows = M.rows_of(wc, *(win or R.WIN["full"]))
    cnt, wins = np.zeros(3, int), np.zeros(3, int)
    year = {y: np.zeros(2, int) for y in YEARS}
    for j in range(M.NT):
        m = rows & wc.M[:, j]
        if not m.any():
            continue
        pos, net, yr = wc.P[m, j], wc.G[m, j] - wc.C[m, j], wc.dates[m].astype("datetime64[Y]").astype(int) + 1970
        k = day_kinds(pos)
        for i in (1, 2, 3):
            cnt[i - 1] += int((k == i).sum())
            wins[i - 1] += int(((k == i) & (net > 0)).sum())
        for y in YEARS:
            sel = (k > 0) & (yr == y)
            year[y] += (int(sel.sum()), int((sel & (net > 0)).sum()))
    return {"n": int(cnt.sum()), "cnt": cnt.tolist(), "win": wins.tolist(), "year": {y: v.tolist() for y, v in year.items()}}


def pct(a, b):
    return "—" if not b else f"{100 * a / b:.1f}"


def share_rows(ids, items):
    """Строки блоков: (дни: id, дней, вх%, вых%, ост%), (приб.: id, вход, выход, прочие, всего, wr_t), (годы: id, 15…21, всего). items — [(имя, {decompose}, wr_t)]."""
    days, prof, years = [], [], []
    for n, d, wr in items:
        c, w, tot = d["cnt"], d["win"], d["n"]
        days.append([ids[n], tot] + [pct(x, tot) for x in c])
        prof.append([ids[n]] + [pct(a, b) for a, b in zip(w, c)] + [pct(sum(w), tot), f"{wr:.1f}"])
        years.append([ids[n]] + [pct(d["year"][y][1], d["year"][y][0]) for y in YEARS] + [pct(sum(w), tot)])
    return days, prof, years


if __name__ == "__main__":
    k = day_kinds(np.array([0, 1, 1, 1, 0, 1, 0, 1, 1.0]))
    assert list(k) == [0, 1, 3, 2, 0, 1, 0, 1, 3] and pct(1, 4) == "25.0"          # последний день окна в позиции — не выход
    print("OK")
