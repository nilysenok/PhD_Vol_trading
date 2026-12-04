"""Таблицы Л2: подход A по бумагам и годам; заготовка разбора эффекта C и D из позиций."""
from __future__ import annotations

import numpy as np
import pandas as pd

from metriki_lib import BPY, WF, calendar_factor, max_dd_cumsum, net_returns, per_ticker, sharpe_plain, sharpe_unified, trades

PRINT_A = {"S3_Donchian": dict(sharpe=0.62, ret=16.4, expo=50.7, tpy=4.0, dd=-34.9, win=51.6),
           "S4_Supertrend": dict(sharpe=0.92, ret=14.8, expo=31.6, tpy=2.8, dd=-28.0, win=52.2)}
YEARS = (2022, 2023, 2024, 2025, 2026)


def _wr(tr):
    return sum(v > 0 for v in tr) / len(tr) * 100 if tr else float("nan")


def by_ticker(pos, strat, end, kr) -> pd.DataFrame:
    s = per_ticker(pos, strat, "A", end)
    rows = []
    for t, x in s.items():
        r, p = net_returns(x), x["position"].to_numpy(float)
        cal = calendar_factor(x.index, kr)
        tr = trades(p, r)
        rows.append(dict(strategy=strat, ticker=t, days=len(x), sharpe_net=sharpe_plain(r),
                         sharpe_unified=sharpe_unified(r + (1 - np.abs(p)) * cal, cal), ret=r.mean() * BPY * 100,
                         expo=np.abs(p).mean() * 100, tpy=len(tr) / (len(x) / BPY), win=_wr(tr),
                         dd=max_dd_cumsum(r) * 100))
    d = pd.DataFrame(rows)
    for k in ("sharpe_unified", "ret", "expo", "tpy", "win", "dd"):
        d["вклад_в_расхождение_" + k] = (d[k] - PRINT_A[strat][k if k != "sharpe_unified" else "sharpe"]) / len(d)
    return d


def by_year(pos, strat, end, kr) -> pd.DataFrame:
    s = per_ticker(pos, strat, "A", end)
    rows = []
    for y in YEARS:
        ew, sh, un, ex, dd, tp, wn = [], [], [], [], [], [], []
        for t, x in s.items():
            g = x[x["test_year"] == y]
            if len(g) < 5:
                continue
            r, p = net_returns(g), g["position"].to_numpy(float)
            cal = calendar_factor(g.index, kr)
            ew.append(pd.Series(r, index=g.index))
            sh.append(sharpe_plain(r))
            un.append(sharpe_unified(r + (1 - np.abs(p)) * cal, cal) if len(r) >= 30 else float("nan"))
            ex.append(np.abs(p).mean() * 100)
            dd.append(max_dd_cumsum(r) * 100)
            tr = trades(p, r)
            tp.append(len(tr) / max(len(r) / BPY, 0.5))
            wn += tr
        e = pd.concat(ew, axis=1).fillna(0).mean(axis=1)
        rows.append(dict(strategy=strat, year=y, days=len(e), last_date=str(e.index.max().date()),
                         sharpe_ew=sharpe_plain(e.to_numpy()), sharpe_ticker_mean=np.mean(sh),
                         sharpe_unified_mean=np.nanmean(un) if not np.all(np.isnan(un)) else float("nan"), ret_ew=e.mean() * BPY * 100, expo=np.mean(ex),
                         tpy=np.mean(tp), win=_wr(wn), dd_mean=np.mean(dd)))
    return pd.DataFrame(rows)


def _segments(p: np.ndarray):
    out, i, n = [], 0, len(p)
    while i < n:
        if p[i] != 0:
            j = i
            while j + 1 < n and p[j + 1] != 0:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def effect_trades(pos, strat, end) -> pd.DataFrame:
    """Сделки A/B/C/D по сегментам позиции; сделки A, отсутствующие в C и в D (по годам входа)."""
    sa = per_ticker(pos, strat, "A", end)
    rows = {y: dict(strategy=strat, year=y) for y in YEARS}
    for y in YEARS:
        for k in ("A", "B", "C", "D"):
            rows[y]["trades_" + k] = 0
        for k in ("C", "D"):
            rows[y].update({f"A_cut_{k}_full": 0, f"A_cut_{k}_entry": 0, f"A_cut_{k}_net": 0.0, f"A_kept_{k}_net": 0.0})
    for app in ("A", "B", "C", "D"):
        for t, x in per_ticker(pos, strat, app, end).items():
            p = x["position"].to_numpy(float)
            for i, _ in _segments(p):
                rows[int(x["test_year"].iloc[i])]["trades_" + app] += 1
    for t, xa in sa.items():
        pa, ra = xa["position"].to_numpy(float), net_returns(xa)
        for k in ("C", "D"):
            xk = per_ticker(pos, strat, k, end).get(t)
            pk = xk["position"].reindex(xa.index).fillna(0).to_numpy(float)
            for i, j in _segments(pa):
                r = rows[int(xa["test_year"].iloc[i])]
                tot = float(ra[i:j + 1].sum())
                full = not np.any(pk[i:j + 1] != 0)
                r[f"A_cut_{k}_full"] += int(full)
                r[f"A_cut_{k}_entry"] += int(pk[i] == 0)
                r[f"A_cut_{k}_net"] += tot if full else 0.0
                r[f"A_kept_{k}_net"] += 0.0 if full else tot
    return pd.DataFrame(rows.values())


def effect_returns(pos, strat, end) -> pd.DataFrame:
    """Вклад C и D по годам: Δдоходность, Δволатильность EW; дни, где X = 0 при A ≠ 0 («выключено») и наоборот."""
    fr = {}
    for app in ("A", "C", "D"):
        s = per_ticker(pos, strat, app, end)
        fr[app] = (pd.DataFrame({t: pd.Series(net_returns(x), index=x.index) for t, x in s.items()}).fillna(0),
                   pd.DataFrame({t: x["position"] for t, x in s.items()}).fillna(0))
    rows = []
    for y in YEARS:
        base, pa = fr["A"]
        m = base.index.year == y
        row = dict(strategy=strat, year=y, ret_A=base[m].mean(axis=1).mean() * BPY * 100,
                   vol_A=base[m].mean(axis=1).std(ddof=1) * np.sqrt(BPY) * 100)
        for k in ("C", "D"):
            nk, pk = fr[k]
            nk, pk = nk.reindex(base.index).fillna(0), pk.reindex(base.index).fillna(0)
            off = (pk == 0) & (pa != 0)
            on = (pk != 0) & (pa == 0)
            ek = nk[m].mean(axis=1)
            n = m.sum()
            row.update({f"ret_{k}": ek.mean() * BPY * 100, f"vol_{k}": ek.std(ddof=1) * np.sqrt(BPY) * 100,
                        f"d_ret_{k}": row[f"ret_A"] * -1 + ek.mean() * BPY * 100,
                        f"{k}_off_share_of_A_days": off[m].to_numpy().sum() / max((pa[m] != 0).to_numpy().sum(), 1),
                        f"{k}_off_A_net_ret": base[m].where(off[m], 0).sum(axis=1).sum() / base.shape[1] / n * BPY * 100,
                        f"{k}_on_extra_ret": nk[m].where(on[m], 0).sum(axis=1).sum() / base.shape[1] / n * BPY * 100,
                        f"{k}_sign_flip_days": int(((np.sign(pk) != np.sign(pa)) & (pk != 0) & (pa != 0))[m].to_numpy().sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def effect_months(pos, strat, end, top: int = 6) -> pd.DataFrame:
    ser = {}
    for app in ("A", "C", "D"):
        s = per_ticker(pos, strat, app, end)
        ser[app] = pd.DataFrame({t: pd.Series(net_returns(x), index=x.index) for t, x in s.items()}).fillna(0).mean(axis=1)
    out = []
    for k in ("C", "D"):
        d = (ser[k].reindex(ser["A"].index).fillna(0) - ser["A"]).groupby(ser["A"].index.to_period("M")).sum() * 100
        a = ser["A"].groupby(ser["A"].index.to_period("M")).sum() * 100
        t = d.reindex(d.abs().sort_values(ascending=False).index)[:top]
        out += [dict(strategy=strat, approach=k, month=str(m), diff_vs_A_pct=v, A_month_pct=a[m]) for m, v in t.items()]
    return pd.DataFrame(out)


def trade_log_check(pos, end) -> pd.DataFrame:
    t = pd.read_parquet(WF / "trade_log.parquet", filters=[("tf", "==", "daily"), ("exit_date", "<=", end),
                                                         ("strategy", "in", ["S3_Donchian", "S4_Supertrend"])])
    t = t[t["entry_date"] >= pd.Timestamp("2022-01-01")]
    rows = []
    for (s, a), g in t.groupby(["strategy", "approach"]):
        n = sum(len(_segments(x["position"].to_numpy(float))) for x in per_ticker(pos, s, a, end).values())
        rows.append(dict(strategy=s, approach=a, log_rows=len(g), log_unique=len(g.drop_duplicates(
            ["ticker", "entry_date", "exit_date", "direction", "entry_price"])), trades_from_positions=n))
    return pd.DataFrame(rows)
