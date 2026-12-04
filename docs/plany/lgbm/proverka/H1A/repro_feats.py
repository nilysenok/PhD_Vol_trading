"""G1: независимое построение vol20, vol60, lx, lx5 по тексту карточек H1-1/H1-2 (без импорта lgbm_h1a) и сверка с FEATURES.parquet.

Читает: панель (common.data.load, dev), бары begin < 2021-12-31 (только чтение из основной копии gl3v). Пишет: scratch/mine_features.parquet.
Определение x_D — по тексту `t4/c1_m10.py` (docstring + `_perm_range`), воспроизведено самостоятельно.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h1a")
CUT = pd.Timestamp("2021-12-31")
AUTH = Path("data/regen/gl3v_lgbm/h1a/FEATURES.parquet")
NPERM, MINB = 1000, 42


def vol_feats(panel):
    out = []
    for t, g in panel.sort_values(["ticker", "date"]).groupby("ticker"):
        v = g["volume"].to_numpy(float)
        res = {"vol20": np.full(len(v), np.nan), "vol60": np.full(len(v), np.nan)}
        for d in range(len(v)):
            if not v[d] > 0:
                continue
            for name, w in (("vol20", 20), ("vol60", 60)):
                prev = v[max(0, d - w):d]          # строго раньше d, не более w строк
                prev = prev[prev > 0]
                if len(prev) >= 10:
                    res[name][d] = np.log(v[d]) - np.log(np.median(prev))
        out.append(pd.DataFrame({"date": g["date"].to_numpy(), "ticker": t, **res}))
    return pd.concat(out, ignore_index=True)


def xd_day(c, hi, lo, rg):
    """c, hi, lo — log(close/open1 ...) уровни: r_k, u_k, l_k относительно предыдущего close (для 1-го — open)."""
    r, u, l = c, hi, lo
    K = len(r)
    c1, hi0, lo0 = r[0], u[0], l[0]

    def rng_of(ix):
        cum = c1 + np.cumsum(r[ix], axis=-1)
        prev = np.concatenate([np.full(cum.shape[:-1] + (1,), c1), cum[..., :-1]], axis=-1)
        return np.maximum(hi0, (prev + u[ix]).max(-1)) - np.minimum(lo0, (prev + l[ix]).min(-1))
    idx = rg.permuted(np.tile(np.arange(1, K), (NPERM, 1)), axis=1)
    return 1e4 * float((rng_of(idx) ** 2).mean())


def lx_feats(t, k, include_evening=False):
    b = pd.read_parquet(EXT / f"data/iss_check/bars_10m_full/{t}.parquet", filters=[("begin", "<", CUT)],
                        columns=["begin", "open", "high", "low", "close"]).sort_values("begin").reset_index(drop=True)
    assert b["begin"].max() < CUT
    hm = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    if not include_evening:                                            # include_evening=True — только для мутанта
        b = b[(hm >= 600) & (hm <= 1120)].reset_index(drop=True)      # 10:00…18:40 включительно
    day = b["begin"].dt.normalize().to_numpy()
    ud, st, K = np.unique(day, return_index=True, return_counts=True)
    o, h, l_, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    rows = []
    for d0, a0, kk in zip(ud, st, K):
        if kk < MINB or pd.Timestamp(d0).dayofweek >= 5:
            continue
        sl = slice(a0, a0 + kk)
        base = np.r_[o[a0], c[a0:a0 + kk - 1]]
        r = np.log(c[sl] / base)
        u, lo = np.log(h[sl] / base), np.log(l_[sl] / base)
        rv = float(((100 * r) ** 2).sum())
        dexp = xd_day(r, u, lo, np.random.default_rng([k, pd.Timestamp(d0).toordinal()]))
        rows.append((pd.Timestamp(d0), dexp / rv))
    t_ = pd.DataFrame(rows, columns=["date", "xD"])
    t_["lx"] = np.log(t_["xD"].where(t_["xD"] > 0))
    t_["lx5"] = [np.mean(t_["lx"].iloc[i - 4:i + 1]) if i >= 4 else np.nan for i in range(len(t_))]
    t_["ticker"] = t
    return t_[["date", "ticker", "lx", "lx5"]]


if __name__ == "__main__":
    SCR.mkdir(parents=True, exist_ok=True)
    panel = data.load("dev", "diss")
    assert panel["date"].max() <= CUT
    v = vol_feats(panel)
    L = pd.concat([lx_feats(t, k) for k, t in enumerate(data.TICKERS)], ignore_index=True)
    mine = v.merge(L, on=["date", "ticker"], how="left")
    mine.to_parquet(SCR / "mine_features.parquet")
    a = pd.read_parquet(AUTH)
    m = a.merge(mine, on=["date", "ticker"], how="outer", suffixes=("_a", "_m"), indicator=True)
    print("строк автора", len(a), "моих", len(mine), "в обоих", int((m["_merge"] == "both").sum()), "только автор/только мои",
          int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum()))
    for c in ["vol20", "vol60", "lx", "lx5"]:
        x, y = m[c + "_a"].to_numpy(float), m[c + "_m"].to_numpy(float)
        nanA, nanM = np.isnan(x), np.isnan(y)
        both = ~nanA & ~nanM
        dd = np.abs(x - y)
        ok = (nanA == nanM) & (np.where(both, dd, 0) <= 1e-9)
        print(f"{c}: доля совпавших строк {ok.mean():.6f}  max|Δ| (где оба определены) {np.nanmax(np.where(both, dd, np.nan)):.3e}  "
              f"NaN автор {nanA.sum()} / мои {nanM.sum()} (из {len(m)}), NaN-расхождений {int((nanA != nanM).sum())}, строк вне допуска {int((~ok).sum())}")
