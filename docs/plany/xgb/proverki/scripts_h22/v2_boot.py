"""П4 своим бутстрапом + сверка с функцией проекта stat/boot (resample / boot_m17), seed 2811, B = 9999.

Свой бутстрап: стационарный Политис — Романо по датам; индексы строятся ПОШАГОВО (позиция t: с вероятностью 1/block — новый случайный старт,
иначе предыдущий индекс + 1 по кругу). Выборка — набор дат целиком (все бумаги даты входят вместе); М17* = среднее по бумагам от средней потери
бумаги по выбранным датам (знаменатель — число выбранных строк бумаги; дата без строки бумаги ни в числитель, ни в знаменатель не входит).
Свой RNG: np.random.default_rng(2811) — поток отличается от проекта, поэтому сравнивается доля с допуском ±1,5 п. п.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V

SP = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/e4bfa5d9-529c-4705-a3f5-d82cc04223f3/scratchpad")
B, SEED = 9999, 2811


def stationary(T: int, block: float, n: int, rng) -> np.ndarray:
    idx = np.empty((n, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, n)
    jump = rng.random((n, T)) < 1.0 / block
    start = rng.integers(0, T, (n, T))
    for t in range(1, T):
        idx[:, t] = np.where(jump[:, t], start[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def m17_star(A, P, idx):
    """A, P: дата×бумага. Для каждой выборки: счётчики дат -> средняя потеря бумаги -> среднее по бумагам."""
    n, T = idx.shape
    out = np.empty(n)
    for i in range(n):
        w = np.bincount(idx[i], minlength=T).astype(float)
        out[i] = ((w @ A) / (w @ P)).mean()
    return out


def run_dates(L, block, n=B, seed=SEED, chunk=250):
    A, P, _, _ = V.wide(L)
    T = len(A)
    rng = np.random.default_rng(seed)
    res = []
    for s in range(0, n, chunk):
        res.append(m17_star(A, P, stationary(T, block, min(chunk, n - s), rng)))
    return np.concatenate(res)


def summ(x):
    return {"share": float((x >= V.GOAL).mean()), "p05": float(np.percentile(x, 5)), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "mean": float(x.mean())}


if __name__ == "__main__":
    L = pd.read_pickle(SP / "L_l6.pkl")
    S = V.strict_L(L)
    W = V.nowk(L)
    rows = []
    author = {("osn", 44): 0.378337833783, ("osn", 22): 0.367536753675, ("osn", 126): 0.371337133713, ("strict", 44): 0.375737573757, ("nowk", 44): 0.409140914091}
    for nm, X, blk in (("osn", L, 44), ("osn", L, 22), ("osn", L, 126), ("strict", S, 44), ("nowk", W, 44)):
        x = run_dates(X, blk)
        s = summ(x)
        s.update(window=nm, block=blk, author=author[(nm, blk)], diff_pp=100 * (s["share"] - author[(nm, blk)]))
        rows.append(s)
        print(nm, blk, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    # годы с возвращением (9 лет, строки года целиком) и бумаги с возвращением
    yrs = np.array(sorted(L["year"].unique()))
    Sy = np.array([[L[(L.year == y) & (L.ticker == t)]["a"].sum() for y in yrs] for t in sorted(L.ticker.unique())])
    Ny = np.array([[((L.year == y) & (L.ticker == t)).sum() for y in yrs] for t in sorted(L.ticker.unique())], float)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, 9, (B, 9))
    xs = np.array([((np.bincount(r, minlength=9) @ Sy.T) / (np.bincount(r, minlength=9) @ Ny.T)).mean() for r in ix])
    s = summ(xs); s.update(window="osn", block="years", author=0.336933693369, diff_pp=100 * (s["share"] - 0.336933693369)); rows.append(s); print("years", s)
    q = L.groupby("ticker")["a"].mean().to_numpy()
    xt = q[rng.integers(0, 17, (B, 17))].mean(axis=1)
    s = summ(xt); s.update(window="osn", block="tickers", author=0.205920592059, diff_pp=100 * (s["share"] - 0.205920592059)); rows.append(s); print("tickers", s)
    pd.DataFrame(rows).to_csv(Path(__file__).parent.parent / "V22_BOOT_OWN.csv", index=False)
