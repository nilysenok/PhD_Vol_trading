"""Л15: блочный бутстрап по дням для итога по лучшему из 56 (CHEST_ITOG.md) — чистые функции, без чтения данных.
Блок 20 сессий, 2000 повторов, seed 20261204 (карточка, «Устойчивость лучшего»)."""
from __future__ import annotations

from math import sqrt

import numpy as np

SEED, BLOCK, REPEATS = 20261204, 20, 2000
PPY = 252


def block_indices(T, block, repeats, rng):
    """Индексы повторов (repeats × T): ceil(T / block) блоков из `block` подряд идущих дней, начало блока — равномерно из [0, T − block] (скользящие блоки,
    ряд не замыкается в кольцо); склеенный ряд усекается до T дней. block = 1 — обычное перемешивание с возвращением (то, чем бутстрап быть не должен)."""
    if not 1 <= block <= T:
        raise ValueError(f"блок {block} вне [1, {T}]")
    nb = -(-T // block)
    starts = rng.integers(0, T - block + 1, size=(repeats, nb))
    return (starts[:, :, None] + np.arange(block)).reshape(repeats, nb * block)[:, :T]


def boot_stats(excess, total, net, seed=SEED, block=BLOCK, repeats=REPEATS):
    """Шарп избыточный (mean(excess)·√252 / std(total, ddof = 1)) и доходность (mean(net)·252·100, %/год) по каждому из повторов. Дни выбираются
    одинаково для трёх рядов (ряды одного портфеля)."""
    ex, tot, nt = (np.asarray(x, float) for x in (excess, total, net))
    if not len(ex) == len(tot) == len(nt):
        raise ValueError("ряды разной длины")
    idx = block_indices(len(ex), block, repeats, np.random.default_rng(seed))
    sd = tot[idx].std(axis=1, ddof=1)
    sharpe = np.where(sd > 1e-12, ex[idx].mean(axis=1) * sqrt(PPY) / np.where(sd > 1e-12, sd, 1.0), 0.0)
    return sharpe, nt[idx].mean(axis=1) * PPY * 100.0


def summarize(sharpe, ret, target, level=0.90):
    """90 %-й интервал (5-й и 95-й процентили) Шарпа и доходности; доли повторов с Шарпом выше цели и выше нуля."""
    a = (1 - level) / 2 * 100
    return {"sharpe_lo": float(np.percentile(sharpe, a)), "sharpe_hi": float(np.percentile(sharpe, 100 - a)),
            "ret_lo": float(np.percentile(ret, a)), "ret_hi": float(np.percentile(ret, 100 - a)),
            "share_above_target": float((sharpe > target).mean()), "share_above_zero": float((sharpe > 0).mean()), "repeats": len(sharpe)}


if __name__ == "__main__":
    i = block_indices(100, 20, 3, np.random.default_rng(1))
    assert i.shape == (3, 100) and (np.diff(i[:, :20], axis=1) == 1).all()
    x = np.random.default_rng(2).normal(0.001, 0.01, 500)
    s1, r1 = boot_stats(x, x, x, repeats=50)
    s2, r2 = boot_stats(x, x, x, repeats=50)
    assert (s1 == s2).all() and (r1 == r2).all()
    print("OK")
