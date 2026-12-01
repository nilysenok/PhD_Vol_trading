"""П3-K1U: чистый счёт устойчивости K1s — таблицы потерь пары, варианты 1–6 карточки, правило «устойчив / частично / не устойчив». Ничего не читает и не пишет.

L — таблица потерь пары (date, ticker, year, a, b): a — новая (гибрид + K1s), b — база; Δ — улучшение М17, % (плюс — a лучше), p — DM по STAT_CARD (`stat.core.dm_m17`), одностороннее.
Плацебо берут g² исходных строк слоя и кладут их на другие строки того же ключа (`place_shift`, `place_perm`); g не пересчитывается."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17
from models_v2.gl3v.stat import core
from models_v2.gl3v.t4k1u import spec as S


def loss(y, fs: list, add) -> np.ndarray:
    """Потеря строки: QLIKE при F = f + add (слой в уровнях), потери усредняются по зёрнам (№ 221)."""
    return np.mean([evalq.qlike(y, np.asarray(f, float) + add) for f in fs], axis=0)


def table(key: pd.DataFrame, qa, qb) -> pd.DataFrame:
    d = pd.to_datetime(key["date"])
    return pd.DataFrame({"date": d.to_numpy(), "ticker": key["ticker"].to_numpy(), "year": d.dt.year.to_numpy(), "a": np.asarray(qa, float), "b": np.asarray(qb, float)})


def years_of(L: pd.DataFrame) -> list:
    return sorted(int(y) for y in L["year"].unique())


def stats(L: pd.DataFrame, h: int, years=None) -> dict:
    """Δ (%), p DM, T, М17 обеих сторон на таблице; `years` — подмножество лет (по умолчанию все годы таблицы)."""
    ys = years_of(L) if years is None else list(years)
    Ly = L[L["year"].isin(ys)].reset_index(drop=True)
    r = core.dm_m17([], [], h, L=Ly)
    return dict(delta=float(r["rel_pct"]), p=float(r["p1"]), T=int(r["T"]), m17_a=float(r["m17_a"]), m17_b=float(r["m17_b"]), n_rows=int(len(Ly)))


def drop_dates(L: pd.DataFrame, dates) -> pd.DataFrame:
    """Строки без заданных d-дат (все бумаги)."""
    ds = pd.DatetimeIndex(list(dates)).to_numpy("datetime64[ns]")
    return L[~np.isin(L["date"].to_numpy("datetime64[ns]"), ds)].reset_index(drop=True)


def v1(L: pd.DataFrame, h: int, top5=None) -> dict:
    """Вариант 1: без пяти главных дат. Список — записанная константа `spec.TOP5`, в счёте не пересчитывается (мутант «топ-5 пересчитан после счёта»)."""
    dates = S.TOP5 if top5 is None else top5
    Lx = drop_dates(L, dates)
    return stats(Lx, h) | dict(n_dropped=int(len(L) - len(Lx)))


def v2(L: pd.DataFrame, h: int) -> dict:
    """Вариант 2: без d = 2022-02-22; на dev этой даты нет — вариант не отличается от базы (`in_window` = False)."""
    Lx = drop_dates(L, [S.D_0222])
    return stats(Lx, h) | dict(in_window=bool(len(Lx) != len(L)))


def v3(L: pd.DataFrame, years=None) -> dict:
    """Вариант 3: Δ по каждой бумаге (улучшение её QLIKE, %), число бумаг с Δ ≥ 0, Δ без каждой бумаги (М17 по 16)."""
    ys = years_of(L) if years is None else list(years)
    T = M17.per_ticker(L, ["a", "b"], ys)
    per = 100.0 * (1.0 - T["a"] / T["b"])
    loto = {t: 100.0 * (1.0 - float(T["a"].drop(t).mean()) / float(T["b"].drop(t).mean())) for t in T.index}
    return dict(per=per.to_dict(), n_ge0=int((per >= 0).sum()), n=int(len(per)), loto=loto, loto_min=min(loto.values()), loto_max=max(loto.values()))


def v4(L: pd.DataFrame, years=None) -> dict:
    """Вариант 4: Δ по годам (М17 внутри года), число лет с Δ > 0, leave-one-year-out (М17 по остальным годам)."""
    ys = years_of(L) if years is None else list(years)
    by, _ = M17.m17_by_year(L, ["a", "b"], ys)
    per = {int(y): float(100.0 * (1.0 - r["a"] / r["b"])) for y, r in by.iterrows()}
    loyo = {}
    for y in ys:
        rest = [x for x in ys if x != y]
        q = M17.m17(M17.per_ticker(L, ["a", "b"], rest))
        loyo[y] = float(100.0 * (1.0 - q["a"] / q["b"]))
    return dict(per=per, n_pos=int(sum(v > 0 for v in per.values())), n=len(per), loyo=loyo, loyo_min=min(loyo.values()))


# ---------- плацебо: размещение g² исходных строк слоя ----------

class Index:
    """Индексы ключа для размещения: (бумага, t⁺) -> строка; строки бумаги по календарному году t⁺."""

    def __init__(self, key: pd.DataFrame):
        self.tick = key["ticker"].to_numpy()
        self.tp = pd.to_datetime(key["tp"]).to_numpy("datetime64[ns]")
        self.row = {(t, p): i for i, (t, p) in enumerate(zip(self.tick, self.tp))}
        yr = pd.to_datetime(key["tp"]).dt.year.to_numpy()
        self.group: dict = {}
        for i, (t, y) in enumerate(zip(self.tick, yr)):
            self.group.setdefault((t, int(y)), []).append(i)
        self.group = {k: np.asarray(v, int) for k, v in self.group.items()}
        self.year = yr


def place_shift(g2, ix: Index, cal_t: dict, k: int, allowed=S.SHIFTS) -> tuple:
    """g² строк слоя — на k сессий календаря своей бумаги; (массив, число потерянных событий). k вне `allowed` (в том числе 0 = факт, ±1…±4) — отказ."""
    if k not in allowed:
        raise ValueError(f"сдвиг k = {k} не допускается: {sorted(allowed)}")
    g2 = np.asarray(g2, float)
    out, lost = np.zeros(len(g2)), 0
    for i in np.flatnonzero(g2 > 0):
        c = cal_t[ix.tick[i]]
        j = int(np.searchsorted(c, ix.tp[i]))
        jj = j + k
        r = ix.row.get((ix.tick[i], c[jj])) if (j < len(c) and c[j] == ix.tp[i] and 0 <= jj < len(c)) else None
        if r is None:
            lost += 1
        else:
            out[r] = max(out[r], g2[i])
    return out, lost


def place_perm(g2, ix: Index, rng: np.random.Generator) -> np.ndarray:
    """g² строк слоя — в случайную строку той же бумаги и того же календарного года t⁺ (в том числе в ту же; без переноса через границу бумага × год)."""
    g2 = np.asarray(g2, float)
    out = np.zeros(len(g2))
    for i in np.flatnonzero(g2 > 0):
        cand = ix.group[(ix.tick[i], int(ix.year[i]))]
        r = int(cand[int(rng.integers(len(cand)))])
        out[r] = max(out[r], g2[i])
    return out


def fast_delta(qa, qb, tick_code: np.ndarray, year: np.ndarray, years, n_tick: int) -> float:
    """Δ, % по потерям строк через bincount: М17 = среднее по бумагам средних потерь строк лет `years` (то же, что `M17.m17(per_ticker)`)."""
    m = np.isin(year, list(years))
    cnt = np.bincount(tick_code[m], minlength=n_tick).astype(float)
    a = np.bincount(tick_code[m], weights=np.asarray(qa, float)[m], minlength=n_tick) / cnt
    b = np.bincount(tick_code[m], weights=np.asarray(qb, float)[m], minlength=n_tick) / cnt
    return float(100.0 * (1.0 - a.mean() / b.mean()))


def p_perm(d_perm, d_fact: float) -> float:
    """p = (1 + #{Δ_плацебо ≥ Δ_факт}) / (R + 1)."""
    d = np.asarray(d_perm, float)
    return float((1 + int((d >= d_fact).sum())) / (len(d) + 1))


def placebo_summary(d_shift: dict, d_perm, d_fact: float) -> dict:
    """(д): ни один сдвиг не даёт Δ больше половины факта; p перестановки < 0,05."""
    mx = max(d_shift.values()) if d_shift else float("nan")
    p = p_perm(d_perm, d_fact)
    return dict(max_shift=float(mx), shift_ok=bool(all(v <= S.PLACEBO_FRAC * d_fact for v in d_shift.values())), p_perm=p, perm_ok=bool(p < S.P_PLACEBO), ok=bool(all(v <= S.PLACEBO_FRAC * d_fact for v in d_shift.values()) and p < S.P_PLACEBO))


# ---------- правило ----------

def rule_a(rows: list) -> bool:
    """(а): у каждой строки без пяти дат Δ > 0 и p < 0,10."""
    return bool(rows) and all(r["delta"] > 0 and r["p"] < S.P_A for r in rows)


def decide(a: bool, c: bool, g: bool, d: bool) -> str:
    """«Устойчив» — выполнены (а), (в), (г), (д); «частично» — три из четырёх; иначе «не устойчив» (карточка, разд. 3)."""
    n = int(a) + int(c) + int(g) + int(d)
    return "устойчив" if n == 4 else "частично" if n == 3 else "не устойчив"
