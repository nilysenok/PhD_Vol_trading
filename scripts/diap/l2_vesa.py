"""L2: взвешенные портфели стратегии — формулы stage5b_perstrat_portfolio.py.

Строки: веса 102-129 (W2, W3), 181-210 (обучение), 224-361 (walk-forward по тестовым годам).
"""
import numpy as np
import pandas as pd

from l2_yadro import COMM, OOS_YEARS, finish, ticker_net


def inv_vol(vols):
    """stage5b:107-111."""
    inv = 1.0 / np.maximum(vols, 1e-10)
    return inv / inv.sum()


def risk_parity(cov, n_iter=100):
    """stage5b:114-138."""
    n = cov.shape[0]
    w = np.ones(n) / n
    for _ in range(n_iter):
        pv = np.sqrt(w @ cov @ w)
        if pv < 1e-12:
            return np.ones(n) / n
        rc = np.maximum(w * (cov @ w / pv), 1e-12)
        w_new = np.maximum(w * (pv / n / rc), 0.0)
        s = w_new.sum()
        w = w_new / s if s > 1e-12 else np.ones(n) / n
    return w


def weights(train, reg=1e-10, rng=None, shum=0.0):
    """stage5b:181-210 без W4: равный, 1/vol, равный вклад в риск (по обучающим чистым доходностям).
    reg — регуляризация ковариации (в исходнике 1e-10); rng и shum — только для проверки неустойчивости
    (l2_w3_shum.py): симметричный шум с σ = shum добавляется к ковариации."""
    n = train.shape[1]
    cov = train.cov().values + np.eye(n) * reg
    if rng is not None and shum > 0:
        e = rng.normal(0.0, shum, (n, n))
        cov = cov + (e + e.T) / 2
    return {"W1_EW": np.ones(n) / n, "W2_InvVol": inv_vol(train.std().values),
            "W3_RiskParity": risk_parity(cov)}


def wide_net(d, comm=COMM):
    """stage5b:236-275: матрица дата × бумага; пропуск = 0."""
    t = ticker_net(d, comm)
    tk = sorted(t["ticker"].unique())
    net = t.pivot(index="date", columns="ticker", values="net")[tk].fillna(0.0)
    ap = t.pivot(index="date", columns="ticker", values="abs_pos")[tk].fillna(0.0)
    return net, ap


def portfolio_weighted(d, rf, scheme, comm=COMM, **wkw):
    """stage5b:277-340: веса по данным до года теста (2022 — <30 строк, равные), применяются в году.
    wkw — reg, rng, shum для weights (по умолчанию как в исходнике)."""
    net, ap = wide_net(d, comm)
    chunks = []
    for y in OOS_YEARS:
        m = (net.index >= pd.Timestamp(f"{y}-01-01")) & (net.index < pd.Timestamp(f"{y + 1}-01-01"))
        if not m.any():
            continue
        train = net[net.index < pd.Timestamp(f"{y}-01-01")]
        n = net.shape[1]
        w = np.ones(n) / n if len(train) < 30 else weights(train, **wkw)[scheme]
        chunks.append(pd.DataFrame({"portfolio_return": net[m].values @ w,
                                    "portfolio_exposure": ap[m].values @ w}, index=net.index[m]))
    port = pd.concat(chunks).sort_index()
    port["turnover"] = 0.0  # в метрики S5/S6 не входит
    return finish(port, rf)
