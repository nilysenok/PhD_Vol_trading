"""Л7а: разложение прироста Шарпа в трёх порядках слагаемых и диапазоны долей по каналам. Только чтение."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import effekt_cd_lib as L  # noqa: E402

CHANNELS = (("cut_trades", "отсечение сделок (торговля − комиссия)"), ("fdr", "процент на свободный капитал"),
            ("vol", "падение волатильности"))


def order_tables(s: str, P: dict) -> tuple:
    """(три порядка по каждому из C, D; диапазон долей по каналам). P — портфели {A, C, D}."""
    rows, rng = [], []
    for a in ("C", "D"):
        part = []
        for o in L.ORDERS:
            t = L.decompose(P["A"], P[a], order=o)
            sh = dict(share_cut_trades=(t["T_trade"] + t["T_comm"]) / t["dS"], share_fdr=t["T_fdr"] / t["dS"],
                      share_vol=t["T_vol"] / t["dS"])
            part.append(dict(strategy=s, approach=a, order=o, dS=t["dS"], T_trade=t["T_trade"], T_comm=t["T_comm"],
                             T_fdr=t["T_fdr"], T_vol=t["T_vol"], residual=t["residual"], **sh))
        rows += part
        for key, name in CHANNELS:
            v = [r[f"share_{key}"] for r in part]
            rng.append(dict(strategy=s, approach=a, channel=name, share_min_pct=min(v) * 100, share_max_pct=max(v) * 100,
                            share_sym_pct=part[0][f"share_{key}"] * 100))
    return pd.DataFrame(rows), pd.DataFrame(rng)


def range_text(rng: pd.DataFrame, s: str, a: str, channel_key: str) -> str:
    name = dict(CHANNELS)[channel_key]
    r = rng[(rng.strategy == s) & (rng.approach == a) & (rng.channel == name)].iloc[0]
    return f"{r.share_min_pct:.0f}…{r.share_max_pct:.0f} %"
