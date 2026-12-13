"""Л12, часть 2: разбор провала честного отбора — вся сетка без отбора, резерв, разложение база → do_goda_Y, связь прошлого с будущим.
Счёт пишет csv в docs/plany/trend/chest/razbor/; текст CHEST_RAZBOR.md — chest_doc.py из этих csv. Ничего не подбирается.
Положения (диагностика, не отбор): сетка без отбора — сигнал × ВСЯ сетка управления риском (352), исполнение — первый элемент сетки
(без слоя исполнения); позиции — один прогон бэктеста до 1 января 2026 (бэктест причинный); тест — позиции 2022–2025, комиссия 0,05 %.
"""
from __future__ import annotations

import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402
import chest_sel as CS  # noqa: E402

DIR = CL.OUT / "razbor"
COMM_T, COMM_S = 0.0005, 0.0040
WINDOWS = (("exp", None), ("K2", 2), ("K3", 3), ("K5", 5))
VARIANTS = {"baza": "baza", "do_goda_Y": "R-040-zap"}          # как в коде / отбор до 1 января Y (каталоги chest/)


def sharpe_rows(net):
    """Шарп (√252, ddof=1) по строкам матрицы (комбинации × дни); std < 1e-12 → 0, как в calc_sharpe_v4."""
    sd = net.std(axis=1, ddof=1)
    return np.where(sd > 1e-12, net.mean(axis=1) * sqrt(252) / np.where(sd > 1e-12, sd, 1.0), 0.0)


def net_of(P, lr, comm):
    return P * lr - np.abs(np.diff(P, axis=1, prepend=0.0)) * comm


def rank_corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def year_idx(ctx, i22, i26):
    """Срезы лет внутри маски 2022–2025 (индексы столбцов матрицы теста)."""
    b = [ctx.swf._year_bounds(ctx.dates, y)[0] - i22 for y in (2022, 2023, 2024, 2025)] + [i26 - i22]
    return [(b[i], b[i + 1]) for i in range(4)]


def grid_one(ctx, sid):  # xtask: длинная — один проход по матрице позиций сетки собирает все сводки (память: матрицы не пересчитываются)
    """Вся сетка бумаги для стратегии: матрицы позиций и сводки (формат — см. ключи результата)."""
    swf, v4 = ctx.swf, ctx.v4
    W = swf.WARMUP
    i22, i26 = swf._year_bounds(ctx.dates, 2022)[0], swf._year_bounds(ctx.dates, 2025)[1]
    ep0 = swf.expand_grid(v4.EXEC_GRID_DAILY)[0]
    sigs = swf.expand_grid(swf.SIGNAL_GRIDS[sid])
    P, mism = [], 0
    for sp in sigs:
        for rm in v4.TREND_RM_GRID_V4:
            raw = ctx.bt(sid, sp, rm, i26)
            ex = ctx.exec_(sid, sp, raw, ep0)
            mism += int(np.sum(ex != raw))
            P.append(ex.astype(np.float32))
    P = np.array(P)
    lr = ctx.lr
    Pt, lt = P[:, i22:i26], lr[i22:i26]
    Nt, ys = net_of(Pt, lt, COMM_T), year_idx(ctx, i22, i26)
    ent = np.zeros_like(Pt, dtype=bool)
    ent[:, 1:] = (np.abs(Pt[:, 1:]) > 0) & (np.abs(Pt[:, :-1]) == 0)
    S_y = np.stack([sharpe_rows(Nt[:, a:b]) for a, b in ys], axis=1)
    R_y = np.stack([Nt[:, a:b].sum(axis=1) * 100 for a, b in ys], axis=1)
    E_y = np.stack([ent[:, a:b].sum(axis=1) for a, b in ys], axis=1)
    nyr = Nt.shape[1] / 252
    whole = {"sharpe": sharpe_rows(Nt), "ret": Nt.sum(axis=1) / max(nyr, 0.01) * 100, "expo": np.abs(Pt).mean(axis=1) * 100,
             "tpy": ent.sum(axis=1) / max(nyr, 0.01)}
    nets = {c: net_of(P[:, W:], lr[W:], c) for c in (COMM_S, COMM_T)}
    rho = []
    for k, Y in enumerate((2022, 2023, 2024, 2025)):
        for label, K in WINDOWS:
            lo = W if K is None else max(W, swf._year_bounds(ctx.dates, Y - K)[0])
            hi = swf._year_bounds(ctx.dates, Y)[0] - 1
            if hi - lo < 30:
                continue
            for c in (COMM_S, COMM_T):
                tr = sharpe_rows(nets[c][:, lo - W:hi - W])
                rho.append((Y, label, c, rank_corr(tr, S_y[:, k])))
    pbar = Pt.mean(axis=0)
    return {"dates": ctx.dates[i22:i26].values.astype("datetime64[ns]").astype("int64"), "N": Nt.astype(np.float32),
            "E": np.abs(Pt).astype(np.float32), "S_y": S_y, "R_y": R_y, "ent_y": E_y, "whole": whole, "rho": rho, "mism": mism,
            "nbar": net_of(pbar[None, :], lt, COMM_T)[0], "ebar": np.abs(pbar), "n_sig": len(sigs), "n_rm": len(v4.TREND_RM_GRID_V4)}


def t_grid(ticker):
    ctx = CR.ctx_of(ticker)
    return ticker, {sid: grid_one(ctx, sid) for sid in CS.SIDS}


# ---------------------------------------------------------------- портфель ALL/EW по матрицам
def portfolio(Nsum, Esum, rf, cd):
    """Избыточный и торговый Шарп и доходность портфеля ALL/EW (формула pech_excess_sharpe при E ≤ 1): Nsum, Esum — (комбинации × дни),
    уже поделены на число бумаг. total = N + (1−E)·rf/365·cd; excess = total − rf/365·cd."""
    rfd = rf / 365.0 * cd
    total = Nsum + (1.0 - Esum) * rfd
    excess = total - rfd
    sd = total.std(axis=1, ddof=1)
    exc = excess.mean(axis=1) * sqrt(252) / sd
    return exc, sharpe_rows(Nsum), Nsum.mean(axis=1) * 252 * 100


def quant(x):
    return {"mean": float(np.mean(x)), "median": float(np.median(x)), "q10": float(np.quantile(x, .1)), "q90": float(np.quantile(x, .9))}


def union_index(daily):
    d = pd.DatetimeIndex(sorted(daily.loc[(daily["date"] >= "2022-01-01") & (daily["date"] < "2026-01-01"), "date"].unique()))
    return d


def ens_year_stats(pos):
    """Ансамбль (файл позиций): по (стратегия, бумага) — net 0,05 % по строкам 2022–2025, по годам: Шарп, сумма net %, входы."""
    out = {}
    p = pos[pos["year"] <= 2025]
    for (s, t), g in p.groupby(["strategy", "ticker"]):
        g = g.sort_values("date")
        pp, gr = g["position"].to_numpy(float), g["daily_gross_return"].to_numpy(float)
        net = gr - np.abs(np.diff(pp, prepend=0.0)) * COMM_T
        ent = np.r_[False, (np.abs(pp[1:]) > 0) & (np.abs(pp[:-1]) == 0)]
        yrs = g["date"].dt.year.to_numpy()
        out[(s, t)] = {y: (float(sharpe_rows(net[yrs == y][None, :])[0]), float(net[yrs == y].sum() * 100), int(ent[yrs == y].sum()))
                       for y in (2022, 2023, 2024, 2025)}
    return out


def pct(grid, x):
    return float(((grid < x).sum() + 0.5 * (grid == x).sum()) / len(grid))


def run(workers=2):  # xtask: длинная — накопление сумм по бумагам из потока результатов пула и запись пяти csv
    DIR.mkdir(parents=True, exist_ok=True)
    daily = AS.load_daily()
    U = union_index(daily)
    kr = CL.kr_diss().reindex(U.union(CL.kr_diss().index)).ffill().reindex(U).bfill().to_numpy(float)
    cd = AI.cal_days(U)
    pos = {v: CL.read_pos(CL.OUT / d / CR.OUTS[0]) for v, d in VARIANTS.items()}
    ens = {v: ens_year_stats(pos[v]) for v in pos}
    acc = {sid: None for sid in CS.SIDS}
    rows_t, rows_p, rows_r, extra = [], [], [], {sid: {"mism": 0, "nbar": 0, "ebar": 0, "n": 0} for sid in CS.SIDS}
    with CR.make_pool(workers) as pool:
        for ticker, res in sorted(pool.imap_unordered(t_grid, AS.TICKERS)):
            for sid, g in res.items():
                ix = np.searchsorted(U.values.astype("datetime64[ns]").astype("int64"), g["dates"])
                if acc[sid] is None:
                    acc[sid] = [np.zeros((g["N"].shape[0], len(U))), np.zeros((g["N"].shape[0], len(U)))]
                acc[sid][0][:, ix] += g["N"]
                acc[sid][1][:, ix] += g["E"]
                ex = extra[sid]
                ex["mism"] += g["mism"]
                ex["n"] += 1
                ex["nbar"] = ex["nbar"] + np.bincount(ix, weights=g["nbar"], minlength=len(U))
                ex["ebar"] = ex["ebar"] + np.bincount(ix, weights=g["ebar"], minlength=len(U))
                w, sh = g["whole"], g["whole"]["sharpe"]
                rows_t.append({"strategy": sid, "ticker": ticker, "n_combos": len(sh), "sh_mean": sh.mean(), "sh_median": np.median(sh),
                               "sh_q10": np.quantile(sh, .1), "sh_q90": np.quantile(sh, .9), "sh_pos": float((sh > 0).mean()),
                               "ret_mean": w["ret"].mean(), "ret_median": np.median(w["ret"]), "ret_q10": np.quantile(w["ret"], .1),
                               "ret_q90": np.quantile(w["ret"], .9), "expo_mean": w["expo"].mean(), "tpy_mean": w["tpy"].mean(),
                               "n_sig": g["n_sig"], "n_rm": g["n_rm"]})
                rows_r += [{"strategy": sid, "ticker": ticker, "test_year": Y, "window": lab, "comm": c, "rho": r} for Y, lab, c, r in g["rho"]]
                for v in ens:
                    sn = {"S3": "S3", "S4": "S4"}[sid]
                    for k, y in enumerate((2022, 2023, 2024, 2025)):
                        s, r, e = ens[v][(sn, ticker)][y]
                        rows_p.append({"variant": v, "strategy": sid, "ticker": ticker, "test_year": y, "ens_sharpe": s, "ens_ret": r,
                                       "ens_entries": e, "pct_sharpe": pct(g["S_y"][:, k], s), "pct_ret": pct(g["R_y"][:, k], r),
                                       "grid_sharpe_mean": g["S_y"][:, k].mean(), "grid_ret_mean": g["R_y"][:, k].mean(),
                                       "grid_entries_mean": g["ent_y"][:, k].mean()})
    pd.DataFrame(rows_t).to_csv(DIR / "grid_ticker.csv", index=False)
    pd.DataFrame(rows_r).to_csv(DIR / "corr.csv", index=False)
    pd.DataFrame(rows_p).to_csv(DIR / "pairs.csv", index=False)
    pd.DataFrame(decomp(pos)).to_csv(DIR / "decomp.csv", index=False)
    pd.DataFrame(portfolio_rows(acc, extra, U, kr, cd, pos)).to_csv(DIR / "grid_portfolio.csv", index=False)
    return 0


def portfolio_rows(acc, extra, U, kr, cd, pos):
    """Портфель ALL/EW: по сетке (общий индекс набора на все бумаги), по усреднённым позициям, и те же функции на позициях базы / do_goda_Y."""
    n, out = len(AS.TICKERS), []
    for sid in CS.SIDS:
        N, E = acc[sid][0] / n, acc[sid][1] / n
        exc, trd, ret = portfolio(N, E, kr, cd)
        for name, x in (("sharpe_excess", exc), ("sharpe_trading", trd), ("ret", ret)):
            out.append({"strategy": sid, "what": f"сетка: {name}", **quant(x), "share_pos": float((x > 0).mean()), "n": len(x)})
        ex = extra[sid]
        e2, t2, r2 = portfolio((ex["nbar"] / n)[None, :], (ex["ebar"] / n)[None, :], kr, cd)
        for name, x in (("sharpe_excess", e2), ("sharpe_trading", t2), ("ret", r2)):
            out.append({"strategy": sid, "what": f"усреднённые позиции сетки: {name}", "mean": float(x[0]), "n": 1})
        out.append({"strategy": sid, "what": "несовпадение слоя исполнения с позицией бэктеста (баров)", "mean": float(ex["mism"]), "n": 1})
        for v, p in pos.items():
            e3, t3, r3 = _port_from_pos(p, sid, U, kr, cd)
            for name, x in (("sharpe_excess", e3), ("sharpe_trading", t3), ("ret", r3)):
                out.append({"strategy": sid, "what": f"{v} (те же формулы): {name}", "mean": x, "n": 1})
    return out


def _port_from_pos(pos, sid, U, kr, cd):
    """Те же формулы портфеля на файле позиций (контроль: совпадает с A_ITOG.md в третьем знаке)."""
    N, E = np.zeros(len(U)), np.zeros(len(U))
    g = pos[(pos["strategy"] == sid) & (pos["year"] <= 2025)]
    for t, x in g.groupby("ticker"):
        x = x.sort_values("date")
        p = x["position"].to_numpy(float)
        ix = U.get_indexer(x["date"])
        N[ix] += x["daily_gross_return"].to_numpy(float) - np.abs(np.diff(p, prepend=0.0)) * COMM_T
        E[ix] += np.abs(p)
    e, t, r = portfolio((N / 17)[None, :], (E / 17)[None, :], kr, cd)
    return float(e[0]), float(t[0]), float(r[0])


def decomp(pos):
    """Разложение база → do_goda_Y: вклад (бумага, год) в доходность портфеля ALL/EW, % в год (net 0,05 % / 17)."""
    rows = []
    a, b = (_year_ret(pos[v]) for v in ("baza", "do_goda_Y"))
    for k in sorted(a):
        rows.append({"strategy": k[0][:2], "ticker": k[1], "test_year": k[2], "ret_baza": a[k], "ret_dgy": b[k], "delta_contrib": (a[k] - b[k]) / 17})
    return rows


def _year_ret(p):
    out = {}
    for (s, t), g in p[p["year"] <= 2025].groupby(["strategy", "ticker"]):
        g = g.sort_values("date")
        pp = g["position"].to_numpy(float)
        net = g["daily_gross_return"].to_numpy(float) - np.abs(np.diff(pp, prepend=0.0)) * COMM_T
        for y, v in pd.Series(net).groupby(g["date"].dt.year.to_numpy()).sum().items():
            out[(s, t, int(y))] = float(v * 100)
    return out


if __name__ == "__main__":
    n = np.array([[1.0, -1.0, 2.0, 0.0]])
    assert abs(sharpe_rows(n)[0] - n.mean() * sqrt(252) / n.std(ddof=1)) < 1e-12
    assert sharpe_rows(np.zeros((1, 5)))[0] == 0.0
    assert abs(rank_corr(np.arange(5.0), np.arange(5.0) ** 2) - 1.0) < 1e-12
    assert pct(np.array([1.0, 2.0, 3.0]), 2.0) == 0.5
    print("OK")
