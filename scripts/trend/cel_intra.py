"""Т-005, Л30: внутридневные правила круга 9 (семейство CD) — часовые бары 10…18, только длинные, позиция на последнем баре дня закрывается (ночью 0); один день — самостоятельный:
состояние на закрытии бара t — позиция, которую держит следующий бар; состояние последнего бара дня всегда 0, поэтому ночь, гэп и ставка на позицию не ложатся; комиссия 0,05 % за вход и за выход каждый день.

S3i — пробой диапазона открытия: вход (на закрытии бара t, не последнего в дне), когда часовое закрытие выше максимума первых k баров дня (диапазон — только завершённые бары: бар t идёт после k-го бара дня)
и выше максимума high предыдущих D завершённых дней (D = 0 — условия нет; меньше D предыдущих дней — входа нет); один вход в день; условие дня: нет (c0) / основа B3x (H1 N50 M=N) в длинном состоянии
на закрытии прошлого дня (cb) / то же и отбор бумаг `lm63top3` (в `cel_run9`). Выход — закрытие последнего бара дня.
S4i — Supertrend на часовых (непрерывный по дням ряд): ev — вход только на перевороте вверх внутри дня (предыдущий бар — того же дня); re — вход на втором баре дня, если направление вверх, и на перевороте вверх;
выход — переворот вниз либо последний бар дня; в течение дня входов может быть несколько.
Исполнение: `close` — по закрытию бара сигнала; `next` — по открытию следующего бара, но выход на последнем баре дня — по его закрытию в обоих режимах (`Bars.xc`)."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_div as DIV  # noqa: E402
import cel_strat as S  # noqa: E402

B3X = (50, 50)                       # основа B3x: канал N = 50, выход M = N


def day_bounds(b):
    """(начала, концы) дней по барам: бары дня — b[начало:конец]."""
    starts = np.flatnonzero(np.r_[True, b.day[1:] != b.day[:-1]])
    return starts, np.r_[starts[1:], len(b.c)]


def opening_high(h, start, k, j):
    """Максимум high первых k баров дня к бару j: определён, только когда все k баров завершены до бара j (j ≥ start + k); иначе NaN — входа нет."""
    return float(h[start:start + k].max()) if j >= start + k else float("nan")


def close_day(s, last):
    """Позиция на последнем баре дня закрывается: состояние последнего бара — 0."""
    s[last] = 0


def state_s3i(b, k, dprev, cond=None):
    """Состояние S3i по барам (int8). cond — состояние основы B3x по барам (None — условия дня нет): вход возможен, если на закрытии прошлого дня оно длинное."""
    s = np.zeros(len(b.c), np.int8)
    starts, ends = day_bounds(b)
    dayhi = np.array([b.h[a:e].max() for a, e in zip(starts, ends)])
    for di, (a, e) in enumerate(zip(starts, ends)):
        if cond is not None and (di == 0 or cond[a - 1] != 1):
            continue
        if dprev > 0 and di < dprev:
            continue
        hip = dayhi[di - dprev:di].max() if dprev > 0 else -np.inf
        for j in range(a, e):
            oh = opening_high(b.h, a, k, j)
            if oh == oh and b.c[j] > oh and b.c[j] > hip:
                s[j:e] = 1
                break
        close_day(s, e - 1)
    return s


def state_s4i(b, p, m, mode, d=None):
    """Состояние S4i по барам (int8); mode — ev | re; d — направление Supertrend (+1 / −1) по барам (None — считается здесь)."""
    d = S.supertrend_dir(b.h, b.l, b.c, p, m) if d is None else d
    s = np.zeros(len(b.c), np.int8)
    starts, ends = day_bounds(b)
    for a, e in zip(starts, ends):
        cur = 0
        for j in range(a, e):
            if cur == 1 and d[j] != 1:
                cur = 0
            elif cur == 0:
                flip = j > a and d[j] == 1 and d[j - 1] == -1
                if flip or (mode == "re" and j == a + 1 and d[j] == 1):
                    cur = 1
            s[j] = cur
        close_day(s, e - 1)
    return s


def states_cd(mk, pt):
    """{бумага: состояние баров H1} точки CD (до отбора бумаг)."""
    out = {}
    for t, b in mk.bars["H1"].items():
        if pt.r9 == "S3i":
            cond = S.donchian_state(b.h, b.l, b.c, B3X[0], B3X[1], False) if pt.cnd != "c0" else None
            out[t] = state_s3i(b, pt.a, pt.b, cond)
        else:
            out[t] = state_s4i(b, pt.a, pt.b, pt.mode)
    return out


def intraday_market(mk):
    """Рынок с закрытием по последнему бару дня в обоих исполнениях (`xc` — все последние бары дней H1)."""
    return replace(mk, bars={**mk.bars, "H1": {t: replace(b, xc=DIV.last_of_day(b).astype(float)) for t, b in mk.bars["H1"].items()}})
