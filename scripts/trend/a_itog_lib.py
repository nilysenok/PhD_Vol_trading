"""Л8: подход A, итоговые таблицы S3/S4. Определения — из кода диссертации (строки кода в комментариях и в A_ITOG.md);
под напечатанные числа ничего не подбирается. moex_volatility/** только читается и импортируется (через sharpe_pech_lib).
Данные позже 2026-02-27 не читаются (обрезка при чтении, L.CUTOFF); фактический конец сохранённых позиций — 2026-02-03.
"""
import contextlib
import glob
import hashlib
import io
import sys
import tempfile
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sharpe_pech_lib as L  # noqa: E402

ROOT = L.ROOT
OUT = ROOT / "docs/plany/trend/a_itog"
SPRAV = ROOT / "docs/plany/trend/a_sprav"
OWNER_RATE = ROOT / "docs/plany/trend/cbr_key_rate.parquet"
PTS_CSV = L.STRAT / "descriptive/per_ticker_stats.csv"
P2026 = L.STRAT / "walkforward_v4/daily_positions_2026.parquet"
MSP = L.STRAT / "msp"
RATE_PATTERNS = ["perstrat_daily_returns/*.csv", "extended_daily_returns/*.csv", "bcd_extended_daily_returns/*.csv"]
BPY, COMM = 252, 0.0005                      # stage5_msp.py:44, 52 (inst)
END1, END2 = pd.Timestamp("2025-12-31"), pd.Timestamp("2026-02-03")
COLS = ["date", "ticker", "strategy", "year", "position", "daily_gross_return"]
IND = ["sharpe", "ret", "expo", "tpy", "dd", "wr"]
PRINTED = {"S3": {"sharpe": 0.62, "ret": 16.4, "expo": 50.7, "tpy": 4.0, "dd": -34.9, "wr": 51.6},
           "S4": {"sharpe": 0.92, "ret": 14.8, "expo": 31.6, "tpy": 2.8, "dd": -28.0, "wr": 52.2}}
PRINTED_CORR = 0.86
PRINTED_VARIANT = {"S3": ("POSITIVE", "EW"), "S4": ("ALL", "IV")}
VARIANTS = {"S3": [("POSITIVE", "EW"), ("ALL", "EW")], "S4": [("ALL", "IV"), ("ALL", "EW")]}
SPRAV_DIRS = {"б": "do_goda_Y", "в": "kom_005", "г": "do_goda_Y_kom_005"}


def within5(printed, repro):
    """±5 % от НАПЕЧАТАННОГО (не от воспроизведённого)."""
    return bool(abs((repro - printed) / abs(printed) * 100.0) <= 5.0)


def dev_pct(printed, repro):
    return (repro - printed) / abs(printed) * 100.0


def sha(path):
    return L.sha256(path)


# ---------------------------------------------------------------- позиции
def _norm_v4(q):
    q = q.assign(date=pd.to_datetime(q["date"]).dt.normalize(), strategy=q["strategy"].map(L.V4NAME),
                 year=q["test_year"])
    return q[q["strategy"].isin(L.STRATS)][COLS]


def read_v4_positions(path, end):
    """Позиции формата daily_positions (date, strategy, tf, ticker, approach, test_year, position, daily_gross_return),
    дневной ТФ, подход A, S3/S4; обрезка по CUTOFF и по end — сразу при чтении."""
    f = [("date", "<=", min(pd.Timestamp(end), L.CUTOFF) + pd.Timedelta(days=1)), ("tf", "==", "daily"),
         ("approach", "==", "A"), ("strategy", "in", list(L.V4NAME))]
    q = _norm_v4(pd.read_parquet(path, filters=f))
    return q[q["date"] <= min(pd.Timestamp(end), L.CUTOFF)].reset_index(drop=True)


def load_a_positions(end):
    """wf_positions_A (2022–2025) + daily_positions_2026 (A, действуют параметры, выбранные для 2025:
    run_v4_2026_fix.py:1-12), строки с date <= end."""
    end = min(pd.Timestamp(end), L.CUTOFF)
    p = L.read_saved("A")[COLS]
    d = p[p["date"] <= end]
    if end > pd.Timestamp("2025-12-31"):
        d = pd.concat([d, read_v4_positions(P2026, end)], ignore_index=True)
    return d.sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)


# ------------------------------------------------- показатели по бумаге (stage5_msp.py:104-170)
def trade_wins(pos, net):
    """Сделки по входам кода (|pos[i]|>0 при |pos[i-1]|==0, i>=1). P&L сделки — Σ net от входа до дня выхода включительно
    (в день выхода |pos|=0, там комиссия выхода); без выхода до конца окна — до последнего дня. Возвращает (сделок, прибыльных)."""
    act, n = np.abs(pos) > 0, len(pos)
    nt = nw = 0
    i = 1
    while i < n:
        if act[i] and not act[i - 1]:
            j = i
            while j + 1 < n and act[j + 1]:
                j += 1
            end = min(j + 1, n - 1)
            nt += 1
            nw += int(net[i:end + 1].sum() > 0)
            i = j + 1
        i += 1
    return nt, nw


def ticker_stats(pos, gross, comm=COMM):
    """Копия расчёта compute_per_ticker_stats (строки 124-165): значения округлены как в коде; плюс сделки целиком."""
    dp = np.diff(pos, prepend=0.0)
    net = gross - np.abs(dp) * comm                                   # :124-125
    n = len(net)
    n_years = max(n / BPY, 0.01)                                      # :127
    s_net = np.std(net, ddof=1)
    sh = np.mean(net) * sqrt(BPY) / s_net if s_net > 1e-12 else 0.0   # :130-131
    expo = np.mean(np.abs(pos))                                       # :134
    entries = int(np.sum((np.abs(pos[1:]) > 0) & (np.abs(pos[:-1]) == 0)))   # :137
    cum = np.cumsum(net)                                              # :141
    max_dd = np.max(np.maximum.accumulate(cum) - cum) * 100 if n > 0 else 0.0   # :142-144
    active = net[np.abs(pos) > 0]                                     # :147
    win = np.mean(active > 0) * 100 if len(active) > 0 else 0.0       # :148
    ann = np.sum(net) / n_years * 100                                 # :151-152
    nt, nw = trade_wins(pos, net)
    return {"sharpe_trading": round(sh, 3), "ann_ret_pct": round(ann, 2), "exposure": round(expo * 100, 1),
            "trades_yr": round(entries / n_years, 1), "max_dd_pct": round(max_dd, 2), "win_rate": round(win, 1),
            "n_days": n, "n_trades": entries, "n_win_trades": nw,
            "win_rate_trades": round(nw / nt * 100, 1) if nt else 0.0}


def per_ticker_table(pos):
    """17 бумаг × стратегии: показатели кода (по строкам бумаги, как в коде; len < 30 — пропуск, :119)."""
    rows = []
    for s in L.STRATS:
        for t in L.TICKERS:
            sub = pos[(pos["strategy"] == s) & (pos["ticker"] == t)].sort_values("date")
            if len(sub) < 30:
                continue
            rows.append({"strategy": s, "ticker": t, **ticker_stats(sub["position"].values, sub["daily_gross_return"].values)})
    return pd.DataFrame(rows)


def agg_indicators(pt):
    """Среднее по бумагам округлённых значений: strategy → {ret, expo, tpy, dd (знак минус), wr, sharpe_ticker}."""
    out = {}
    for s, g in pt.groupby("strategy"):
        out[s] = {"ret": g["ann_ret_pct"].mean(), "expo": g["exposure"].mean(), "tpy": g["trades_yr"].mean(),
                  "dd": -g["max_dd_pct"].mean(), "wr": g["win_rate"].mean(), "sharpe_ticker": g["sharpe_trading"].mean(),
                  "tpy_trades": (g["n_trades"] / (g["n_days"] / BPY)).mean(), "wr_trades": g["win_rate_trades"].mean(),
                  "wr_trades_pool": g["n_win_trades"].sum() / max(g["n_trades"].sum(), 1) * 100,
                  "n_trades_sum": int(g["n_trades"].sum()),
                  "n_tickers": len(g), "n_days_max": int(g["n_days"].max())}
    return out


def oos_period(pos, year=2026):
    """Вне выборки (параметры 2025, обучены по 30.12.2025): по стратегии — число сессий года, доходность за период
    (Σnet·100 по строкам года, среднее по бумагам; не годовая), экспозиция (mean|pos|·100, среднее по бумагам).
    net считается по всей истории бумаги (Δпозиции на стыке лет верна)."""
    out = {}
    for s in L.STRATS:
        rets, expos, days = [], [], set()
        for t in L.TICKERS:
            g = pos[(pos["strategy"] == s) & (pos["ticker"] == t)].sort_values("date")
            if len(g) < 30:
                continue
            net = g["daily_gross_return"].values - np.abs(np.diff(g["position"].values, prepend=0.0)) * COMM
            m = (g["date"].dt.year == year).values
            if m.sum() == 0:
                continue
            rets.append(net[m].sum() * 100)
            expos.append(np.abs(g["position"].values[m]).mean() * 100)
            days |= set(g["date"][m])
        out[s] = {"sessions": len(days), "n_tickers": len(rets), "ret_period": float(np.mean(rets)), "expo": float(np.mean(expos))}
    return out


def ew_net(pos, strat, comm=COMM):
    """v4_data_43.py:108-143: net по бумагам, объединение дат, пропуск = 0, равные веса."""
    fr = {}
    for t, g in pos[pos["strategy"] == strat].groupby("ticker"):
        g = g.sort_values("date")
        net = g["daily_gross_return"].values - np.abs(np.diff(g["position"].values, prepend=0.0)) * comm
        fr[t] = pd.Series(net, index=g["date"].values)
    return pd.DataFrame(fr).sort_index().fillna(0.0).mean(axis=1)


def corr_s3_s4(pos):
    both = pd.DataFrame({s: ew_net(pos, s) for s in L.STRATS}).sort_index().fillna(0.0)
    return float(both["S3"].corr(both["S4"]))


# ------------------------------------------------------------------- ставка
def cal_days(idx):
    """stage5c compute_cal_days (213-217): первая строка 1, далее календарные дни с предыдущей строки."""
    c = np.ones(len(idx))
    if len(idx) > 1:
        c[1:] = np.diff(idx.values).astype("timedelta64[D]").astype(float)
    return c


def implied_rate(root=MSP, patterns=RATE_PATTERNS):
    """Из сохранённых дневных рядов: total_ret − excess_ret = rf_d·cal_days (stage5c:460-461) → годовая ставка = разность·365/cal_days.
    Возвращает (DataFrame: date, cal_days, stavka_x_dni, stavka_annual), число файлов, макс. разброс по файлам (годовая ставка)."""
    cols, files = [], []
    for pat in patterns:
        for f in sorted(glob.glob(str(Path(root) / pat))):
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            cols.append((d["total_ret"] - d["excess_ret"]).rename(Path(f).name))
            files.append(f)
    M = pd.concat(cols, axis=1)
    if M.isna().any().any():
        raise ValueError("ряды разных файлов покрывают разные даты: ряд ставки не единый")
    cd = cal_days(M.index)
    ann = M.mul(365.0 / cd, axis=0)
    spread = float((ann.max(axis=1) - ann.min(axis=1)).max())
    x = M.mean(axis=1)
    out = pd.DataFrame({"date": M.index, "cal_days": cd, "stavka_x_dni": x.values,
                        "stavka_annual": np.round(x.values * 365.0 / cd, 10)})
    return out, len(files), spread


def rate_series(df):
    return pd.Series(df["stavka_annual"].values, index=pd.DatetimeIndex(df["date"]), name="key_rate")


def rate_diff_periods(impl, repo):
    """Периоды, где ставка диссертации ≠ ставке ряда репозитория (ряд репозитория протянут ffill на даты диссертации)."""
    r = repo.reindex(impl.index.union(repo.index)).ffill().reindex(impl.index)
    pairs = list(zip(np.round(impl.values, 9), np.round(r.values, 9)))
    rows, i = [], 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1] == pairs[i]:
            j += 1
        a, b = pairs[i]
        if not (abs(a - b) <= 1e-9):
            rows.append({"date_from": impl.index[i].date(), "date_to": impl.index[j].date(), "n_days": j - i + 1,
                         "dissertation": a, "repo": b})
        i = j + 1
    return pd.DataFrame(rows)


def read_owner_rate(path):
    """Формат KR_PATH (stage5c:50, 86-95): столбцы date, key_rate (доля годовых). Обрезка ≤ CUTOFF при чтении."""
    k = L.clip_date(pd.read_parquet(path))
    if not {"date", "key_rate"} <= set(k.columns):
        raise ValueError(f"нужны столбцы date, key_rate; есть {list(k.columns)}")
    s = k.set_index(pd.to_datetime(k["date"]))["key_rate"].sort_index().astype(float)
    if not (0 < s.max() < 1.5):
        raise ValueError("key_rate ожидается долей годовых (0,16), не процентами")
    return s


def rate_for_period2(diss, repo, dates):
    """Ряд диссертации — до 2025-12-30; для дат 2026 (ряда диссертации нет) — ряд репозитория (ffill)."""
    d26 = pd.DatetimeIndex([d for d in dates if d > diss.index.max()])
    r = repo.reindex(repo.index.union(d26)).ffill().reindex(d26)
    return pd.concat([diss, r.rename("key_rate")])


# ------------------------------------------------ портфель (stage5c run_part1, импорт без правки)
def run_cells(pos, kr, years=(2022, 2023, 2024, 2025), light=False):
    """Все 15 вариантов × 2 комиссии подхода A для S3, S4 (stage5c.run_part1); возвращает (результаты, ряды).
    light — только ALL/POSITIVE × EW/IV и комиссия inst (каждая ячейка считается независимо, значения те же; без правила выбора варианта)."""
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        m = L.load_stage5c(td)
        m.OOS_YEARS = list(years)
        if light:
            m.SELECTIONS, m.WEIGHT_SCHEMES, m.COMM_DAILY = ["ALL", "POSITIVE"], ["EW", "IV"], {"inst": COMM}
        return m.run_part1({"A": pos}, kr)


def inst_cells(res):
    return res[res["comm_label"] == "inst"]


def pick(res, strat, sel, w):
    r = inst_cells(res)
    return r[(r["strategy"] == strat) & (r["selection"] == sel) & (r["weight_scheme"] == w)].iloc[0]


def best_by_rule(res, strat):
    """Правило stage5c (505-510): максимум sharpe_trading внутри (стратегия, подход, комиссия)."""
    r = inst_cells(res)
    r = r[r["strategy"] == strat]
    b = r.loc[r["sharpe_trading"].idxmax()]
    return b["selection"], b["weight_scheme"]


def _sh(x, den=None):
    den = x if den is None else den
    s = np.std(den, ddof=1)
    return float(np.mean(x) * sqrt(BPY) / s) if len(den) > 1 and s > 1e-12 else float("nan")


def net_series(c, kr):
    """Σw·net после комиссии по ряду stage5c: net = total − fdr + margin (без процента на свободный капитал)."""
    rf = kr.reindex(c.index).ffill().bfill().values
    cd, e = cal_days(c.index), c["exposure"].values
    return c["total_ret"].values - np.maximum(0, 1 - e) * rf / 365 * cd + np.maximum(0, e - 1) * (rf + 0.02) / 365


def portfolio_dd(net):
    """Просадка портфеля, % (знак минус): (по накопленной сумме — как stage5_msp.py:141-144, без нулевой точки;
    по составной кривой Π(1+net), пик не ниже 1)."""
    cum = np.cumsum(net)
    eq = np.r_[1.0, np.cumprod(1.0 + net)]
    return float(-np.max(np.maximum.accumulate(cum) - cum) * 100), float(np.min(eq / np.maximum.accumulate(eq) - 1.0) * 100)


def portfolio_by_year(c, kr):
    """c — ряд stage5c (trading_ret = Σw·gross, total_ret, excess_ret, exposure). Шарп по календарным годам:
    избыточный = mean(excess)·√252/std(total, ddof=1) (stage5c:256-257); торговый после комиссии = Σw·net (net = total − fdr + margin)."""
    net = net_series(c, kr)
    rows = []
    for y in sorted(set(c.index.year)):
        m = c.index.year == y
        rows.append({"year": int(y), "n_sessions": int(m.sum()),
                     "sharpe_excess": _sh(c["excess_ret"].values[m], c["total_ret"].values[m]),
                     "sharpe_trading_net": _sh(net[m]), "sharpe_trading_gross": _sh(c["trading_ret"].values[m])})
    return pd.DataFrame(rows)


def series_parts(gross, pos, rf, cd, comm=COMM):
    """Одна бумага (w = 1): net, total, excess по формуле stage5c (как pech_excess_sharpe, но с рядами)."""
    net = gross - np.abs(np.diff(pos, prepend=0.0)) * comm
    e = np.abs(pos)
    total = net + np.maximum(0, 1 - e) * rf / 365 * cd - np.maximum(0, e - 1) * (rf + 0.02) / 365
    return net, total, total - rf / 365 * cd


def ticker_year_table(pos, kr, years):
    """Бумага × год: торговый Шарп после комиссии (по строкам бумаги, как sharpe_trading) и избыточный (календарь объединения
    дат стратегии, пропуски — нули, как в stage5c). Ряды режутся по годам после расчёта на всей истории (Δpos на границе года верен)."""
    rows = []
    for s in L.STRATS:
        ps = pos[pos["strategy"] == s]
        dates = pd.DatetimeIndex(sorted(ps["date"].unique()))
        rf, cd = kr.reindex(dates).ffill().bfill().values, cal_days(dates)
        for t in L.TICKERS:
            g = ps[ps["ticker"] == t].sort_values("date")
            if len(g) < 30:
                continue
            u = g.set_index("date").reindex(dates).fillna(0.0)
            _, total, ex = series_parts(u["daily_gross_return"].values, u["position"].values, rf, cd)
            net_own = g["daily_gross_return"].values - np.abs(np.diff(g["position"].values, prepend=0.0)) * COMM
            for y in years:
                m, mo = dates.year == y, g["date"].dt.year.values == y
                if mo.sum() > 1:
                    rows.append({"strategy": s, "ticker": t, "year": y, "n_days": int(mo.sum()),
                                 "sharpe_trading_net": _sh(net_own[mo]), "sharpe_excess": _sh(ex[m], total[m])})
    return pd.DataFrame(rows)


def ticker_excess_whole(pos, kr):
    """Избыточный Шарп бумаги за весь период (stage5c для одной бумаги, ставка kr)."""
    out = {}
    for s in L.STRATS:
        ps = pos[pos["strategy"] == s]
        dates = pd.DatetimeIndex(sorted(ps["date"].unique()))
        rf, cd = kr.reindex(dates).ffill().bfill().values, cal_days(dates)
        for t in L.TICKERS:
            g = ps[ps["ticker"] == t]
            if len(g) < 30:
                continue
            u = g.set_index("date").reindex(dates).fillna(0.0)
            _, total, ex = series_parts(u["daily_gross_return"].values, u["position"].values, rf, cd)
            out[(s, t)] = _sh(ex, total)
    return out


# ------------------------------------------------------------ параметры, входы
def read_params(path):
    """params.csv листа Л9: strategy (S3_Donchian или S3), ticker, test_year, rank (ансамбль top-10 по критерию на обучении), далее
    параметры → строка «k=v; …» набора ранга 1 по (стратегия, бумага, год). Остальные 9 наборов — в самом params.csv."""
    d = pd.read_csv(path)
    d = d[d["rank"] == 1] if "rank" in d.columns else d
    rest = [c for c in d.columns if c not in ("strategy", "ticker", "test_year", "rank", "train_last_date")]
    out = {}
    for _, r in d.iterrows():
        s = L.V4NAME.get(r["strategy"], r["strategy"])
        out[(s, r["ticker"], int(r["test_year"]))] = "; ".join(
            f"{k}={r[k]:.6g}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in rest if pd.notna(r[k]))
    return out


def read_top10_info(path):
    """По (стратегия, бумага, год) из params.csv: сколько из 10 наборов ансамбля имеют тот же критерий обучения, что ранг 1
    (точное равенство), и проход отбора ('main' — основной фильтр, 'reserve' — «10 лучших по Шарпу»)."""
    return top10_info(pd.read_csv(path, float_precision="round_trip"))


def top10_info(d):
    """То же по таблице params.csv (DataFrame; критерий прочитан без потери точности)."""
    out = {}
    for (s, t, y), g in d.groupby(["strategy", "ticker", "test_year"]):
        g = g.sort_values("rank")
        out[(L.V4NAME.get(s, s), t, int(y))] = {"n_same": int((g["criterion_train"] == g["criterion_train"].iloc[0]).sum()),
                                                "n_sets": len(g), "pass": str(g["selection_pass"].iloc[0])}
    return out


def inputs_sha(extra=()):
    h = hashlib.sha256()
    for pat in RATE_PATTERNS:
        for f in sorted(glob.glob(str(MSP / pat))):
            h.update(Path(f).name.encode() + sha(f).encode())
    items = {"walkforward/wf_positions_A.parquet": sha(L.WF / "wf_positions_A.parquet"),
             "walkforward_v4/daily_positions_2026.parquet": sha(P2026),
             "descriptive/per_ticker_stats.csv": sha(PTS_CSV), "msp/extended_perstrat.csv": sha(L.EXT_CSV),
             "msp/*daily_returns/*.csv (свёртка имён и sha всех файлов)": h.hexdigest(),
             "macro/key_rate_cbr.parquet": sha(L.KR_MACRO), "fastbt/rates/key_rate_cbr_vladelec.csv": sha(L.KR_VLAD)}
    for name, p in extra:
        if Path(p).exists():
            items[name] = sha(p)
    return items
