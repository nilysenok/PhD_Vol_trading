"""Сверка позиций кода с эталоном и таблицы K1 (A_PO_BUMAGAM_GODAM.csv, A_SVODKA.csv)."""
import numpy as np
import pandas as pd

from . import dannye, metriki
from .stavka import kalendarnye_dni

STRAT = ["S1", "S2"]
D = dannye.DATA
ETALON_POZ = D / "walkforward" / "wf_positions_A.parquet"
PER_TICKER = D / "descriptive" / "per_ticker_stats.csv"
PERSTRAT = D / "msp" / "perstrat_results.csv"
DAILY = D / "msp" / "perstrat_daily_returns"
# столбец метрик -> (столбец в per_ticker_stats.csv, знаков после запятой в файле)
MAP_PT = {"dohodnost_pct": ("ann_ret_pct", 2), "ekspoziciya_pct": ("exposure", 1),
          "sdelok_v_god": ("trades_yr", 1), "prosadka_pct": ("max_dd_pct", 2),
          "pribylnyh_pct": ("win_rate", 1), "sharpe_torg": ("sharpe_trading", 3)}
NAPECHATANO = {  # (стратегия, ключ) -> (значение, знаков)
    ("S1", "sharpe_izbytochnyj"): (2.00, 2), ("S2", "sharpe_izbytochnyj"): (1.98, 2),
    ("S1", "dohodnost_pct"): (4.3, 1), ("S2", "dohodnost_pct"): (4.4, 1),
    ("S1", "ekspoziciya_pct"): (4.1, 1), ("S2", "ekspoziciya_pct"): (3.9, 1),
    ("S1", "sdelok_v_god"): (2.1, 1), ("S2", "sdelok_v_god"): (1.6, 1),
    ("S1", "prosadka_pct"): (6.0, 1), ("S2", "prosadka_pct"): (4.8, 1),
    ("S1", "pribylnyh_pct"): (57.1, 1), ("S2", "pribylnyh_pct"): (58.8, 1),
}


def zagruzit_etalon():
    df = pd.read_parquet(ETALON_POZ)
    df = dannye.obrezat_granitsu(df)
    return df[df["strategy"].isin(STRAT)].reset_index(drop=True)


def sverit_pozicii(kod, et):
    """Клетки (стратегия, бумага, год): дней, совпавших позиций, первая расходящаяся дата."""
    m = kod.merge(et, on=["strategy", "ticker", "date"], how="outer", suffixes=("_k", "_e"), indicator=True)
    m["year"] = m["year_k"].fillna(m["year_e"]).astype(int)
    m["eq"] = (m["_merge"] == "both") & (m["position_k"] == m["position_e"])
    m["eq_g"] = (m["_merge"] == "both") & (m["daily_gross_return_k"] == m["daily_gross_return_e"])
    rows = []
    for (s, t, y), g in m.groupby(["strategy", "ticker", "year"]):
        bad = g[~g["eq"]].sort_values("date")
        rows.append({"strategy": s, "ticker": t, "year": y, "n_kod": int(g["position_k"].notna().sum()),
                     "n_etalon": int(g["position_e"].notna().sum()), "sovpalo": int(g["eq"].sum()),
                     "sovpalo_gross": int(g["eq_g"].sum()),
                     "pervaya_raskhozhdenie": bad["date"].iloc[0].date().isoformat() if len(bad) else ""})
    return pd.DataFrame(rows)


def _met(df, comm=metriki.KOMISSIYA):
    df = df.sort_values("date")
    net = metriki.chistaya(df["position"].values, df["daily_gross_return"].values, comm)
    return metriki.metriki_bumagi(df["position"].values, net)


def tablica_bumagi_godam(kod, et, cells, stats):
    """Показатели по бумаге и году (код против эталона) + строки «весь период» против per_ticker_stats."""
    out = []
    for r in cells.itertuples():
        sel = lambda d: d[(d.strategy == r.strategy) & (d.ticker == r.ticker) & (d.year == r.year)]
        k, e = _met(sel(kod)), _met(sel(et))
        row = r._asdict(); row.pop("Index")
        row["istochnik_etalona"] = "wf_positions_A.parquet, метрики пересчитаны тем же кодом"
        for key in MAP_PT:
            row[key + "_kod"], row[key + "_etalon"] = k[key], e[key]
        out.append(row)
    for s in STRAT:
        for t in sorted(kod["ticker"].unique()):
            k = _met(kod[(kod.strategy == s) & (kod.ticker == t)])
            f = stats[(stats.strategy == s) & (stats.ticker == t)].iloc[0]
            row = {"strategy": s, "ticker": t, "year": "2022-2025", "n_kod": k["n"],
                   "n_etalon": int(f["n_days"]), "istochnik_etalona": "per_ticker_stats.csv (округлён)"}
            for key, (col, dg) in MAP_PT.items():
                row[key + "_kod"], row[key + "_etalon"] = round(k[key], dg), float(f[col])
            out.append(row)
    return pd.DataFrame(out)


def portfel_strategii(kod, strat, rf_cd, kr_ann, comm=metriki.KOMISSIYA):
    """Портфель 1/17 из позиций кода; rf_cd, kr_ann — pandas Series по датам."""
    s = kod[kod.strategy == strat].sort_values(["ticker", "date"])
    net = pd.concat({t: pd.Series(metriki.chistaya(g["position"].values, g["daily_gross_return"].values, comm),
                                  index=g["date"].values) for t, g in s.groupby("ticker")}, axis=1)
    ab = s.assign(a=s["position"].abs()).pivot(index="date", columns="ticker", values="a")
    idx = net.index
    return metriki.portfel(net, ab.reindex(idx), rf_cd.reindex(idx).values, kr_ann.reindex(idx).values)


def stavka_iz_csv(strat_csv="S1_A_W1_EW_inst.csv"):
    """Запасной вариант («потолок»): произведение ставки на дни из сохранённого total − excess."""
    df = pd.read_csv(DAILY / strat_csv, index_col=0, parse_dates=True)
    rf = (df["total_ret"] - df["excess_ret"]).astype(float)
    return rf, pd.Series(rf.values / kalendarnye_dni(rf.index) * 365.0, index=rf.index)
