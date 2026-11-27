"""T1 цикл 4: анализ остатков FINAL (ряд T1-C2-B0, h = 22) на dev 2017–2021 — только чтение. Остаток e = ln y − ln f. Таблицы описательные, не правило принятия;
таблица «по уровню» построена после просмотра результатов гипотез (метка в отчёте) и обосновывает следующую гипотезу, а не выбор."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c4 import c4_feat, c4_spec as S

LAGS = (1, 5, 22, 44)


def residuals() -> pd.DataFrame:
    b = pd.read_parquet(engine.OUT / f"{S.REF}_h{S.H}.parquet")
    b = b[b["date"].dt.year >= 2017].reset_index(drop=True)
    b["ql"] = evalq.qlike(b["y"], b["f"])
    b["e"] = np.log(b["y"]) - np.log(b["f"])
    b["yr"] = b["date"].dt.year
    return b


def by_year(b: pd.DataFrame) -> pd.DataFrame:
    g = b.groupby("yr")
    return pd.DataFrame({"n": g.size(), "qlike": g["ql"].mean(), "bias_mean_e": g["e"].mean(), "bias_median_e": g["e"].median(), "sd_e": g["e"].std()}).reset_index()


def by_ticker(b: pd.DataFrame) -> pd.DataFrame:
    g = b.groupby("ticker")
    return pd.DataFrame({"qlike": g["ql"].mean(), "bias_mean_e": g["e"].mean()}).reset_index()


def summary(b: pd.DataFrame) -> pd.DataFrame:
    """Доля верхнего 1 % строк в сумме потерь; доля дисперсии e, общая по бумагам в дате; автокорреляция дневного среднего e."""
    q = b["ql"].sort_values(ascending=False)
    dm = b.groupby("date")["e"].mean()
    rows = [("top1pct_share_of_loss", float(q.iloc[:len(q) // 100].sum() / q.sum())), ("common_var_share", float(dm.var() / b["e"].var()))]
    rows += [(f"autocorr_daily_mean_lag{k}", float(dm.autocorr(k))) for k in LAGS]
    return pd.DataFrame(rows, columns=["metric", "value"])


def by_level(b: pd.DataFrame) -> pd.DataFrame:
    """После просмотра: терцили ln f (по строкам dev) — среднее e и QLIKE; корреляция e с ln рыночного 22-дневного уровня и с ln f."""
    p = engine.panel("dev")
    B, _ = c4_feat.market_block(p)
    mk = pd.Series(B[:, 2], index=pd.MultiIndex.from_arrays([p["date"], p["ticker"]]))
    b = b.assign(lnf=np.log(b["f"]), lnm=mk.reindex(pd.MultiIndex.from_arrays([b["date"], b["ticker"]])).to_numpy())
    b["tercile"] = pd.qcut(b["lnf"], 3, labels=["низкий", "средний", "высокий"])
    t = b.groupby("tercile", observed=True).agg(n=("e", "size"), bias_mean_e=("e", "mean"), qlike=("ql", "mean")).reset_index().rename(columns={"tercile": "group"})
    t["group"] = "ln f: " + t["group"].astype(str)
    c = pd.DataFrame([{"group": "corr(e, ln f)", "n": len(b), "bias_mean_e": float(b["e"].corr(b["lnf"])), "qlike": np.nan},
                      {"group": "corr(e, ln MRV_m)", "n": len(b), "bias_mean_e": float(b["e"].corr(b["lnm"])), "qlike": np.nan}])
    return pd.concat([t, c], ignore_index=True)


def build() -> dict:
    b = residuals()
    return {"dev_resid_year.csv": by_year(b).to_csv(index=False), "dev_resid_ticker.csv": by_ticker(b).to_csv(index=False),
            "dev_resid_sum.csv": summary(b).to_csv(index=False), "dev_resid_level.csv": by_level(b).to_csv(index=False)}
