"""Л8: сборка таблиц (DataFrame) из результатов a_itog_lib; текст A_ITOG.md — a_itog.py."""
import numpy as np
import pandas as pd

import a_itog_lib as A
import sharpe_pech_lib as L

LABEL = {"sharpe": "Шарп (избыточный, портфель, напечатанный вариант)", "ret": "доходность, %/год", "expo": "экспозиция, %",
         "tpy": "сделок в год", "dd": "просадка, % (среднее по 17 бумагам, не портфеля)", "wr": "доля прибыльных (дней в позиции), %"}
SRC = {
    "sharpe": "stage5c_extended_portfolio.py:257 (compute_metrics) через run_part1; ставка — ряд диссертации (a_itog/stavka_dissertacii.csv)",
    "ret": "stage5_msp.py:151-152,161 (compute_per_ticker_stats): Σnet/(n/252)·100, среднее по 17 бумагам округлённых значений",
    "expo": "stage5_msp.py:134,162: mean|pos|·100, среднее по 17 бумагам",
    "tpy": "stage5_msp.py:137-138,163: входы/(n/252), среднее по 17 бумагам округлённых значений",
    "dd": "stage5_msp.py:141-144,164: max(peak−cumsum(net))·100, знак минус, среднее по 17 бумагам",
    "wr": "stage5_msp.py:147-148,165: доля дней с |pos|>0 и net>0, среднее по 17 бумагам",
    "corr": "v4_data_43.py:108-143 (table_2_correlation_matrix): EW net 0,05 %, объединение дат, пропуск = 0",
}


def main_table(res1, agg1, corr1):
    """Семь строк на стратегию (шесть показателей; корреляция — один раз, в конце)."""
    rows = []
    for s in L.STRATS:
        var = A.PRINTED_VARIANT[s]
        for k in A.IND:
            r = float(A.pick(res1, s, *var)["sharpe_excess"]) if k == "sharpe" else float(agg1[s][k])
            p = A.PRINTED[s][k]
            rows.append({"strategy": s, "indicator": k, "label": LABEL[k], "printed": p, "repro": r,
                         "dev_pct": A.dev_pct(p, r), "within5": A.within5(p, r),
                         "source": SRC[k] + (f"; вариант {var[0]}/{var[1]}" if k == "sharpe" else "")})
    rows.append({"strategy": "S3–S4", "indicator": "corr", "label": "корреляция S3–S4", "printed": A.PRINTED_CORR,
                 "repro": corr1, "dev_pct": A.dev_pct(A.PRINTED_CORR, corr1), "within5": A.within5(A.PRINTED_CORR, corr1),
                 "source": SRC["corr"]})
    return pd.DataFrame(rows)


def periods_table(parts):
    """parts: [(метка периода, число сессий, res, agg, corr, rate_note)] → строки стратегия × период."""
    rows = []
    for name, n_sess, res, agg, corr, note in parts:
        for s in L.STRATS:
            pv, ew = A.pick(res, s, *A.PRINTED_VARIANT[s]), A.pick(res, s, "ALL", "EW")
            bs, bw = A.best_by_rule(res, s)
            rows.append({"strategy": s, "period": name, "sessions": n_sess, **{k: float(agg[s][k]) for k in A.IND[1:]},
                         "sharpe_printed_variant": float(pv["sharpe_excess"]), "sharpe_all_ew": float(ew["sharpe_excess"]),
                         "best_by_rule": f"{bs}/{bw}", "sharpe_best_by_rule": float(A.pick(res, s, bs, bw)["sharpe_excess"]),
                         "corr_s3_s4": corr, "rate": note})
    return pd.DataFrame(rows)


def rate_sharpe_table(runs):
    """runs: {название ставки: res} → Шарп четырёх ячеек (напечатанные варианты и ALL/EW)."""
    rows = []
    for name, res in runs.items():
        row = {"rate": name}
        for s in L.STRATS:
            for sel, w in A.VARIANTS[s]:
                row[f"{s} {sel}/{w}"] = float(A.pick(res, s, sel, w)["sharpe_excess"])
        rows.append(row)
    return pd.DataFrame(rows)


def ticker_table(pt, ex_whole, params, years, info=None):
    """17 × 2: торговый Шарп (код), избыточный (stage5c на одной бумаге), доходность, экспозиция, сделки, просадка,
    доли прибыльных дней и сделок; при наличии params.csv — параметры ранга 1 по годам, число наборов из 10 с критерием
    ранга 1 (`same_crit_<год>`) и проход отбора (`pass_<год>`: main / reserve)."""
    d = pt.copy()
    d["sharpe_excess"] = [ex_whole.get((s, t), np.nan) for s, t in zip(d["strategy"], d["ticker"])]
    d["trades_total"] = d["n_trades"]
    d["max_dd_pct"] = -d["max_dd_pct"]
    d = d.rename(columns={"trades_yr": "trades_per_year", "win_rate": "win_rate_days"})
    cols = ["strategy", "ticker", "n_days", "sharpe_trading", "sharpe_excess", "ann_ret_pct", "exposure", "trades_total",
            "trades_per_year", "max_dd_pct", "win_rate_days", "win_rate_trades"]
    d = d[cols]
    if params is not None:
        for y in years:
            d[f"params_{y}"] = [params.get((s, t, y), "") for s, t in zip(d["strategy"], d["ticker"])]
            if info is not None:
                d[f"same_crit_{y}"] = [info.get((s, t, y), {}).get("n_same", "") for s, t in zip(d["strategy"], d["ticker"])]
                d[f"pass_{y}"] = [info.get((s, t, y), {}).get("pass", "") for s, t in zip(d["strategy"], d["ticker"])]
    return d


def year_portfolio_table(cache, kr, years):
    rows = []
    for s in L.STRATS:
        for sel, w in A.VARIANTS[s]:
            t = A.portfolio_by_year(cache[(s, "A", sel, w, "inst")], kr)
            t = t[t["year"].isin(years)]
            rows.append(t.assign(strategy=s, variant=f"{sel}/{w}", printed=(sel, w) == A.PRINTED_VARIANT[s]))
    c = pd.concat(rows, ignore_index=True)
    return c[["strategy", "variant", "printed", "year", "n_sessions", "sharpe_excess", "sharpe_trading_net", "sharpe_trading_gross"]]


def positive_counts(ty):
    """Число бумаг с положительным Шарпом по годам (из таблицы бумага × год)."""
    g = ty.groupby(["strategy", "year"])
    return pd.DataFrame({"n_tickers": g.size(), "positive_trading_net": g["sharpe_trading_net"].apply(lambda x: int((x > 0).sum())),
                         "positive_excess": g["sharpe_excess"].apply(lambda x: int((x > 0).sum()))}).reset_index()


def reference_rows(sprav, kr, agg1, res1, c1=None):
    """Справочные строки (а)–(г): шесть показателей кода диссертации, Шарп избыточный ALL/EW (ставка диссертации), торговый
    после комиссии ALL/EW, просадка портфеля ALL/EW. (а) — по тем же позициям (c1 — ряды stage5c основного счёта);
    (б)–(г) — каталоги Л9; нет каталога — статус «ждёт Л9»."""
    rows = []
    for s in L.STRATS:
        rows.append(_ref("а", "ALL/EW без выбора варианта", "посчитано", s, agg1[s], res1, c1, kr))
    for key, d in A.SPRAV_DIRS.items():
        f = sprav / d / "daily_positions.parquet"
        if not f.exists():
            rows.append({"ref": key, "name": d, "status": "ждёт Л9", "strategy": "", "sha": ""})
            continue
        pos = A.read_v4_positions(f, A.END1)
        res, cache = A.run_cells(pos, kr, light=True)
        agg = A.agg_indicators(A.per_ticker_table(pos))
        for s in L.STRATS:
            rows.append({**_ref(key, d, "посчитано", s, agg[s], res, cache, kr), "sha": A.sha(f)})
    return pd.DataFrame(rows)


def _ref(key, name, status, s, agg, res, cache=None, kr=None):
    pv, ew = A.pick(res, s, *A.PRINTED_VARIANT[s]), A.pick(res, s, "ALL", "EW")
    net = A.net_series(cache[(s, "A", "ALL", "EW", "inst")], kr) if cache is not None else None
    dd_s, dd_c = A.portfolio_dd(net) if net is not None else (np.nan, np.nan)
    return {"ref": key, "name": name, "status": status, "strategy": s, **{k: float(agg[k]) for k in A.IND[1:]},
            "sharpe_all_ew": float(ew["sharpe_excess"]), "sharpe_trading_net": A._sh(net) if net is not None else np.nan,
            "dd_portfolio_cumsum": dd_s, "dd_portfolio_compound": dd_c,
            "sharpe_printed_variant": float(pv["sharpe_excess"]), "sha": ""}


def oos_table(oos, yp):
    """Вне выборки (2026): число сессий, доходность за период, экспозиция, торговый Шарп портфеля ALL/EW после комиссии.
    yp — таблица Шарпа по годам (year_portfolio_table)."""
    rows = []
    for s in L.STRATS:
        r = yp[(yp["strategy"] == s) & (yp["variant"] == "ALL/EW") & (yp["year"] == 2026)].iloc[0]
        rows.append({"strategy": s, **oos[s], "sharpe_trading_net_all_ew": float(r["sharpe_trading_net"]), "n_sessions_portfolio": int(r["n_sessions"])})
    return pd.DataFrame(rows)
