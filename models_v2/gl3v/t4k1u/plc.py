"""П4-K1U: плацебо-перестановка варианта 6 с R = 10 000 и зерном 20261202 — отступление от предрегистрации 1 (Ж-331; `K1S_UST_CARD.md`, разд. 3а, записано до счёта).

Не меняются: формула p = (1 + #{Δ_плацебо ≥ Δ_факт}) / (R + 1), способ (событие — в случайную строку той же бумаги и того же года t⁺, g исходного события, как `calc.place_perm`),
поправка Холма на m = 36 (число зарегистрированных пар), порог 0,05. Новых регистраций нет. Модуль не читает файлов и ничего не пишет; константы `spec.py` (регистрация) не затронуты.
Перестановки векторизованы: потери меняются только в размещённых строках, Δ_r считается добавками к суммам по бумагам."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t4k1u import calc as C, spec as S

R_PERM2 = 10_000
SEED2 = 20261202
M_HOLM = 36
N_TICK = 17


class Refusal(Exception):
    pass


def params_ok(R: int, seed: int) -> None:
    """Параметры отступления: R = 10 000, зерно 20261202 (иное — отказ до счёта)."""
    if (R, seed) != (10_000, 20261202):
        raise Refusal(f"параметры плацебо R = {R}, зерно {seed} ≠ объявленным R = 10000, зерно 20261202")


def holm36(ps) -> np.ndarray:
    """Холм по семейству проверок с m = 36 (число зарегистрированных пар); иное m — отказ."""
    m = S.n_pairs()
    if m != M_HOLM:
        raise Refusal(f"m Холма = {m} ≠ 36")
    return stats.holm(np.asarray(ps, float), m)


def draw_rows(ix: C.Index, ev: np.ndarray, R: int, seed: int) -> np.ndarray:
    """Матрица (R, число событий): строка ключа, куда перестановка r кладёт событие e (равновероятно среди строк его бумаги × года)."""
    groups = [ix.group[(ix.tick[i], int(ix.year[i]))] for i in ev]
    n = np.array([len(g) for g in groups])
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    flat = np.concatenate(groups) if groups else np.zeros(0, int)
    u = np.random.default_rng(seed).random((R, len(ev)))
    pick = np.minimum((u * n[None, :]).astype(int), n[None, :] - 1)
    return flat[start[None, :] + pick]


def deltas_of_rows(rows: np.ndarray, g_ev: np.ndarray, y, base, tick_code: np.ndarray, year: np.ndarray, years, chunk: int = 500) -> np.ndarray:
    """Δ, % для каждой перестановки по размещениям `rows` (R, E) событий с g² = `g_ev`; при совпадении строк берётся максимум (как `calc.place_perm`).
    Итог совпадает с `calc.fast_delta` на размещённом массиве (до порядка суммирования)."""
    y, base = np.asarray(y, float), np.asarray(base, float)
    N = len(y)
    m = np.isin(year, list(years))
    q0 = evalq.qlike(y, base)
    cnt = np.bincount(tick_code[m], minlength=N_TICK).astype(float)
    b_t = np.bincount(tick_code[m], weights=q0[m], minlength=N_TICK) / cnt
    out = np.empty(len(rows))
    for s in range(0, len(rows), chunk):
        rc = rows[s:s + chunk]
        k = rc.shape[0]
        key = (np.arange(k)[:, None] * N + rc).ravel()
        g = np.broadcast_to(g_ev[None, :], rc.shape).ravel()
        o = np.argsort(key, kind="stable")
        ks, gs = key[o], g[o]
        first = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
        uk, gmax = ks[first], np.maximum.reduceat(gs, first)
        r, row = uk // N, uk % N
        dl = (evalq.qlike(y[row], base[row] + gmax) - q0[row]) * m[row]
        add = np.bincount(r * N_TICK + tick_code[row], weights=dl, minlength=k * N_TICK).reshape(k, N_TICK) / cnt[None, :]
        a_t = np.bincount(tick_code[m], weights=q0[m], minlength=N_TICK) / cnt + add
        out[s:s + k] = 100.0 * (1.0 - a_t.mean(axis=1) / b_t.mean())
    return out


def perm_deltas(d: dict, years, R: int | None = None, seed: int | None = None) -> np.ndarray:
    """Δ плацебо-перестановок (R штук) семейства A на данных `data.load`; параметры — только 10 000 / 20261202."""
    R = R_PERM2 if R is None else R
    seed = SEED2 if seed is None else seed
    params_ok(R, seed)
    return perm_deltas_free(d, years, R, seed)


def perm_deltas_free(d: dict, years, R: int, seed: int) -> np.ndarray:
    """То же без сверки параметров (для тестов на малых R)."""
    key = d["key"]
    code = pd.factorize(key["ticker"])[0]
    yr = pd.to_datetime(key["date"]).dt.year.to_numpy()
    g2 = np.asarray(d["g2"], float)
    ev = np.flatnonzero(g2 > 0)
    rows = draw_rows(d["ix"], ev, R, seed)
    return deltas_of_rows(rows, g2[ev], key["y"].to_numpy(float), np.exp(d["lb0"]), code, yr, years)
