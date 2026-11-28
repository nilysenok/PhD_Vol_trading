"""Р5-C6H1: расчёты Г карточки C6_CARD_h1.md разд. 2 (Р-Г0, Р-Г2, Р-Г3) и условия исполнения ступеней; только свойства входов, без QLIKE кандидатов.

Запуск: `python3 -m models_v2.gl3v.t4c6.h1_g` — печатает числа для `G_h1.md` (dev: даты и t⁺ ≤ 2021-12-31).
Условия: N1 — Р-Г0 (≥ 90 % сессий с open первого бара и закрытием прошлого бара) и Р-Г2 (≥ 200 строк dev с q̃ > 2); G2 — Р-Г3 (|corr(x_G, x_D)| ≤ 0,9).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4 import c1_m10 as M, c1_stage as ST
from models_v2.gl3v.t4c5 import events as EV, h1_load as LD
from models_v2.gl3v.t4c6 import h1_feat as FE, h1_walk as W

AVAIL_MIN, Q2_MIN, CORR_MAX, Q2_CUT = 0.90, 200, 0.9, 2.0
FAMILY = {"N1": "N1", "N1p": "N1", "N1k": "N1", "G2": "G2", "G2p": "G2", "G2k": "G2"}


class NotExecuted(RuntimeError):
    """Ступень не исполняется: условие карточки не выполнено."""


def schema(ticker: str = "SBER") -> list:
    """Имена столбцов файла баров (без чтения строк)."""
    return list(pq.read_schema(M.BARS / f"{ticker}.parquet").names)


def avail(fr: pd.DataFrame, feat: pd.DataFrame) -> dict:
    """Р-Г0: доля строк кадра (ticker, date), у которых есть open первого бара даты и закрытие предыдущего бара."""
    m = fr[["ticker", "date"]].merge(feat[["ticker", "date", "ok", "q"]], on=["ticker", "date"], how="left")
    ok = m["ok"].eq(True)
    by_year = ok.groupby(m["date"].dt.year).mean()
    return {"share": float(ok.mean()), "by_year": by_year.to_dict(), "share_q": float(np.isfinite(m["q"]).mean()), "n": int(len(m))}


def q_by_year(fr: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Р-Г2: распределение q по годам на строках кадра (n, среднее, sd, квантили)."""
    m = fr[["ticker", "date"]].merge(feat[["ticker", "date", "q"]], on=["ticker", "date"], how="left")
    m = m[np.isfinite(m["q"])]
    g = m.groupby(m["date"].dt.year)["q"]
    return pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std(ddof=1), "q05": g.quantile(0.05), "q50": g.median(), "q95": g.quantile(0.95)})


def gap_keys(fr: pd.DataFrame) -> set:
    cal = np.sort(fr["date"].unique()).astype("datetime64[ns]")
    ev = EV.with_gap(EV.load_svod(), cal)
    return set(zip(ev["ticker"], ev["gap"]))


def q2_counts(fr: pd.DataFrame, feat: pd.DataFrame, steps: list | None = None) -> dict:
    """Р-Г2: число строк dev с q̃ > 2 (μ, s — по пулу месяца, PIT) и сколько из них — дни гэпа (только счёт): день d = дата гэпа; t⁺ = дата гэпа."""
    steps = ST.steps_of(fr) if steps is None else steps
    qt = W.ztilde(fr, steps, W.x_of("N1", fr, feat))
    hit = np.isfinite(qt) & (qt > Q2_CUT)
    gk = gap_keys(fr)
    on_d = np.array([(t, d) in gk for t, d in zip(fr["ticker"], fr["date"])])
    on_tp = np.array([(t, d) in gk for t, d in zip(fr["ticker"], fr["tp"])])
    return {"n_q2": int(hit.sum()), "n_q2_gap_d": int((hit & on_d).sum()), "n_q2_gap_tp": int((hit & on_tp).sum()),
            "n_rows_qt": int(np.isfinite(qt).sum()), "n_rows": int(len(fr)), "n_gap_d": int(on_d.sum())}


def corr_gd(feat: pd.DataFrame, tbl: pd.DataFrame, end: pd.Timestamp = M.END) -> dict:
    """Р-Г3: корреляция x_G с x_D (xD склада C1) и с lg по сессиям dev."""
    m = feat[feat["date"] <= end][["ticker", "date", "xG"]].merge(tbl[["ticker", "date", "xD", "lg"]], on=["ticker", "date"])
    m = m[np.isfinite(m["xG"]) & np.isfinite(m["xD"]) & (m["xD"] > 0) & np.isfinite(m["lg"])]
    return {"n": int(len(m)), "xD": float(m["xG"].corr(m["xD"])), "ln_xD": float(m["xG"].corr(np.log(m["xD"]))),
            "xD_spearman": float(m["xG"].corr(m["xD"], method="spearman")), "lg": float(m["xG"].corr(m["lg"]))}


def conditions(a: dict, q2: dict, c: dict) -> dict:
    """-> {'N1': (ok, причина), 'G2': (ok, причина)} по порогам карточки."""
    n1 = ("не исполняется: Р-Г0" if a["share"] < AVAIL_MIN else
          "не исполняется: нет строк для проявления" if q2["n_q2"] < Q2_MIN else "")
    g2 = "не исполняется: дубль D1" if not abs(c["xD"]) <= CORR_MAX else ""
    return {"N1": (n1 == "", n1), "G2": (g2 == "", g2)}


def run_guarded(name: str, cond: dict, fr, feat, lf0, **kw) -> tuple:
    """Исполняет ступень только при выполненном условии семейства."""
    ok, why = cond[FAMILY[name]]
    if not ok:
        raise NotExecuted(f"{name}: {why}")
    return W.run_step(name, fr, feat, lf0, **kw)


def load_dev() -> tuple:
    """-> (кадр B0 dev, склад признаков ≤ 2021-12-31, склад C1 (r2) для x_D, lg)."""
    fr = LD.load_h1()
    feat = FE.features(end=LD.DEV_END)
    tbl = pd.read_parquet(M.OUT, columns=["ticker", "date", "xD", "lg"], filters=[("date", "<=", LD.DEV_END)])
    return fr, feat, tbl


def main() -> None:
    fr, feat, tbl = load_dev()
    a, q2, c = avail(fr, feat), q2_counts(fr, feat), corr_gd(feat, tbl)
    print("schema SBER:", schema())
    print("Р-Г0:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items() if k != "by_year"})
    print("Р-Г0 по годам:", {int(k): round(v, 4) for k, v in a["by_year"].items()})
    print("Р-Г2 q по годам:\n", q_by_year(fr, feat).round(4).to_string())
    print("Р-Г2 счёт:", q2)
    print("Р-Г3:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()})
    print("условия:", conditions(a, q2, c))


if __name__ == "__main__":
    main()
