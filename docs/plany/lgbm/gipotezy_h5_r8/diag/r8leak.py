"""В17-H5T, гейт G5: параметры слоёв PIT. Синтетика с известным ответом (наклон, t кластеров, усадка) + порча RV на реальном зерне 42
+ мутант «пара закрыта по d». Порча — RV × 1000 у строк с t⁺ > X0 только у бумаг с чётным номером: одинаковая для всех бумаг даты порча
снимается вычитанием среднего по дате (первая версия проверки была нечувствительна). Две точки X0: при X0 = 2019-06-28 параметр H5-31
ещё усажен к 0 (нечувствительно), поэтому мутант должен ловиться хотя бы в одной из двух точек; реальный код — Δ = 0 в обеих.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r8feat as FT
import r8lib as L8

X0S = (pd.Timestamp("2019-06-28"), pd.Timestamp("2020-06-30"))


def synthetic() -> bool:
    rng = np.random.default_rng(7)
    n, k = 2000, 2
    X = rng.normal(size=(n, k))
    cl = np.arange(n) // 20
    y = X @ np.array([0.3, 0.0]) + rng.normal(size=n)
    b, t = L8.ols_cluster(y, X, cl)
    bh = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ bh
    S = np.array([X[cl == c].T @ u[cl == c] for c in np.unique(cl)])
    Ai = np.linalg.inv(X.T @ X)
    th = bh / np.sqrt(np.diag(Ai @ S.T @ S @ Ai))
    sh = np.array([bh[j] * max(0.0, 1 - 4 / th[j] ** 2) for j in range(k)])
    ok = np.allclose(b, bh, atol=1e-12) and np.allclose(t, th, rtol=1e-10) and np.allclose(L8.shrink(b, t), sh, atol=1e-12) \
        and abs(t[0]) > 2 > abs(t[1]) and L8.shrink(b, t)[1] == 0.0
    m0, _ = L8.mean_cluster(np.r_[np.ones(10), -np.ones(10)] + 1.0, np.repeat([0, 1], 10))
    return bool(ok and m0 == 1.0)


def leak(M) -> int:
    syn = synthetic()
    D = M.load()
    f0 = D["B"][0]
    even = np.array([FT.TICKERS.index(t) % 2 == 0 for t in f0["ticker"]])
    allsp = M.layer_specs()
    sp = [s for s in allsp if s[0] in ("H5-30", "H5-31", "H5-41", allsp[-1][0])]
    res = {}
    for X0 in X0S:
        f2 = f0.assign(rv=np.where((pd.to_datetime(f0["tp"]) > X0) & even, f0["rv"] * 1000.0, f0["rv"]))
        pre = (f0["date"] <= X0).to_numpy()
        for mode, cbd in (("реальный", False), ("мутант закрытия", True)):
            for lid, kind, cols, _ in sp:
                g0 = L8.run([f0], kind, cols, close_by_d=cbd)[0][0]["G"].to_numpy()
                g2 = L8.run([f2], kind, cols, close_by_d=cbd)[0][0]["G"].to_numpy()
                res[(X0.date(), mode, lid)] = float(np.abs(g0[pre] - g2[pre]).max())
    real0 = all(v == 0.0 for (_, md, _), v in res.items() if md == "реальный")
    caught = all(max(v for (_, md, l2), v in res.items() if md != "реальный" and l2 == lid) > 0 for lid, *_ in sp)
    ok = syn and real0 and caught
    print(f"синтетика (наклон, t кластеров, усадка, |t| < 2 → 0): {'= ручному ответу' if syn else 'РАСХОЖДЕНИЕ'}; строки d ≤ X0: "
          + "; ".join(f"{x0} {md} {lid} {v:.2e}" for (x0, md, lid), v in res.items())
          + f"; реальный код Δ = 0 везде: {real0}; мутант пойман у каждого слоя хотя бы в одной X0: {caught}" + (": ok" if ok else ": НЕТ"))
    return 0 if ok else 1
