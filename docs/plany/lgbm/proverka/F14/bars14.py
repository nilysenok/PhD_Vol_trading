"""F14: признаки диапазона дня lx, lx5 своим кодом из баров M10 (без lgbm_h1a.rng / lgbm_h1g.bars).
Определение — карточка H1-2 (по тексту): основная сессия = бары 10:00…18:40 календарного дня d; день-сессия — будний с ≥ 42 барами;
x_d = E_перест[D_d] / RV_d; D — размах пути цены (от открытия) при перестановке баров 2…K (1000 перестановок, seed = [номер бумаги, ordinal даты]);
lx = ln x; lx5 = среднее lx пяти последних строк таблицы сессий (все пять определены).
Чтение баров — потоком пакетов ≤ 256 строк с отсечкой begin < cut ПРИ чтении (пакет на границе обрезается до выхода в память)."""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import pc14 as pc

BARS = pc.EXT / "data/iss_check/bars_10m_full"
COLS = ["begin", "open", "high", "low", "close"]
N_PERM, MIN_BARS, BATCH = 1000, 42, 256
TICKERS = tuple(pc.data.TICKERS)
READS: list = []


def load_bars(t: str, cut=pc.FWD, since=None) -> pd.DataFrame:
    """Бары бумаги t с begin < cut (и ≥ since, если задано), по возрастанию begin."""
    cut = pd.Timestamp(cut)
    assert cut <= pc.FWD
    parts, last, nb = [], None, 0
    for b in pq.ParquetFile(str(BARS / f"{t}.parquet")).iter_batches(batch_size=BATCH, columns=COLS):
        nb += 1
        x = b.to_pandas()
        assert x["begin"].is_monotonic_increasing and (last is None or x["begin"].iloc[0] >= last), f"{t}: бары не по порядку"
        last = x["begin"].iloc[-1]
        ok = x["begin"] < cut
        if since is not None:
            ok &= x["begin"] >= pd.Timestamp(since)
        if ok.any():
            parts.append(x[ok])
        if not (x["begin"] < cut).all():
            break
    READS.append((t, str(cut.date()), nb))
    out = pd.concat(parts, ignore_index=True)
    assert out["begin"].max() < cut
    return out


def day_table(bars: pd.DataFrame, k: int) -> pd.DataFrame:
    """Все дни с барами основной сессии: date, K (число баров), dow, rvs (RV в %², сумма (100 r)²), xD (только для дней-сессий: K ≥ 42 и будний), keep."""
    m = (bars["begin"].dt.hour * 60 + bars["begin"].dt.minute).to_numpy()
    b = bars[(m >= 600) & (m <= 1120)].sort_values("begin").reset_index(drop=True)
    day = b["begin"].dt.normalize().to_numpy()
    o, h, l, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    first = np.r_[True, day[1:] != day[:-1]]
    lc = np.log(c)
    r = np.where(first, np.log(c / o), lc - np.r_[np.nan, lc[:-1]])
    base = np.where(first, o, np.r_[np.nan, c[:-1]])
    u, lo = np.log(h / base), np.log(l / base)
    ud, st, K = np.unique(day, return_index=True, return_counts=True)
    dow = pd.DatetimeIndex(ud).dayofweek.to_numpy()
    keep = (K >= MIN_BARS) & (dow < 5)
    xd, rvs = np.full(len(ud), np.nan), np.full(len(ud), np.nan)
    for i in range(len(ud)):
        a, kk = st[i], K[i]
        rvs[i] = float(((100 * r[a:a + kk]) ** 2).sum())
        if not keep[i]:
            continue
        rg = np.random.default_rng([k, pd.Timestamp(ud[i]).toordinal()])
        rr, uu, ll = r[a:a + kk], u[a:a + kk], lo[a:a + kk]
        c1 = rr[0]
        ident = np.arange(1, kk)

        def rng_of(ix):
            cum = c1 + np.cumsum(rr[ix], axis=-1)
            prev = np.concatenate([np.full(cum.shape[:-1] + (1,), c1), cum[..., :-1]], axis=-1)
            return np.maximum(uu[0], (prev + uu[ix]).max(-1)) - np.minimum(ll[0], (prev + ll[ix]).min(-1))
        ix = rg.permuted(np.tile(ident, (N_PERM, 1)), axis=1)
        dexp = float(1e4 * (rng_of(ix) ** 2).mean())
        xd[i] = dexp / rvs[i] if rvs[i] > 0 else np.nan
    return pd.DataFrame({"date": pd.DatetimeIndex(ud), "K": K, "dow": dow, "rvs": rvs, "xD": xd, "keep": keep})


def feats_of(tab: pd.DataFrame, mode: str = "honest") -> pd.DataFrame:
    """(date, lx, lx5) по таблице дней-сессий. mode next — МУТАНТ: признак дня d берётся у следующей сессии таблицы (бар d+1)."""
    t = tab[tab["keep"]].reset_index(drop=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        lx = np.log(t["xD"].where(t["xD"] > 0)).replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame({"date": t["date"], "lx": lx})
    out["lx5"] = out["lx"].rolling(5, min_periods=5).mean()
    if mode == "next":
        out[["lx", "lx5"]] = out[["lx", "lx5"]].shift(-1)
    return out


def all_feats(cut=pc.FWD, mode: str = "honest", tickers=TICKERS) -> tuple:
    """(таблица признаков 17 бумаг по (date, ticker), таблицы дней по бумагам)."""
    feats, days = [], {}
    for t in tickers:
        k = TICKERS.index(t)
        tab = day_table(load_bars(t, cut), k)
        days[t] = tab
        feats.append(feats_of(tab, mode).assign(ticker=t))
    return pd.concat(feats, ignore_index=True), days


if __name__ == "__main__":
    # самопроверка на синтетике: монотонный рост (high = close, low = open, r = c) → x_D = K, lx = ln K; K < 42 → NaN; выходной день → не сессия
    rows = []
    for d in pd.bdate_range("2019-03-04", periods=7):
        for j in range(53):
            o = 100.0 * np.exp(0.001 * j)
            rows.append((d + pd.Timedelta(minutes=600 + 10 * j), o, o * np.exp(0.001), o, o * np.exp(0.001)))
    syn = pd.DataFrame(rows, columns=COLS)
    f = feats_of(day_table(syn, 0))
    assert np.allclose(f["lx"], np.log(53.0), atol=1e-9, rtol=0), f["lx"].tolist()
    assert f["lx5"].iloc[:4].isna().all() and np.allclose(f["lx5"].iloc[4:], np.log(53.0), atol=1e-9, rtol=0)
    short = syn[~((syn["begin"].dt.normalize() == pd.Timestamp("2019-03-06")) & (syn["begin"].dt.hour >= 16))]  # 36 баров < 42
    ft = feats_of(day_table(short, 0))
    assert len(ft) == 6 and ft["lx"].notna().all() and ft["lx5"].isna().iloc[:4].all() and ft["lx5"].notna().iloc[4:].all(), ft
    print("bars14 self-check OK")
