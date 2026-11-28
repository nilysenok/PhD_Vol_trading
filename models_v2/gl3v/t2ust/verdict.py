"""Вывод об устойчивости по таблицам (правила, не ручной текст): достигнута ли цель, зависит ли от HYDR, зёрен, лет."""
from __future__ import annotations

import pandas as pd

from . import calc, inputs as I


def facts(h: int, hy: pd.DataFrame, loto: pd.DataFrame, years: pd.DataFrame, seeds: pd.DataFrame) -> dict:
    """Факты горизонта h (окно full) из готовых таблиц."""
    tg = I.TARGET[h]
    r = hy[(hy["h"] == h) & (hy["window"] == "full") & (hy["model"] == "xgb")].iloc[0]
    lo = loto[(loto["h"] == h) & (loto["window"] == "full")]
    sd = seeds[(seeds["h"] == h) & seeds["seed"].str.startswith("зерно")]
    y = years[years["h"] == h]
    sh = calc.count_years(y.rename(columns={"diff_har": "diff"}))
    sl = calc.count_years(y.rename(columns={"diff_lgb": "diff"}))
    reached = r["m17"] <= tg
    return {"h": h, "target": tg, "m17": r["m17"], "reached": bool(reached), "m17_without_hydr": r["m17_without_hydr"],
            "hydr_dep": bool(reached and r["m17_without_hydr"] > tg), "n_loto_above": int((lo["m17_without"] > tg).sum()),
            "loto_min": float(lo["m17_without"].min()), "loto_max": float(lo["m17_without"].max()),
            "loto_min_ticker": lo.loc[lo["m17_without"].idxmin(), "ticker"], "loto_max_ticker": lo.loc[lo["m17_without"].idxmax(), "ticker"],
            "seed_min": float(sd["m17_full"].min()), "seed_max": float(sd["m17_full"].max()),
            "seed_dep": bool(reached != (sd["m17_full"].max() <= tg)) , "seed_wo_hydr_min": float(sd["m17_full_without_hydr"].min()),
            "vs_har": sh, "vs_lgb": sl, "share_2022": float(y.loc[y["year"] == 2022, "m17_xgb"].iloc[0] / y["m17_xgb"].sum()),
            "hydr_pct": float(r["contribution_pct"])}


def sentence(f: dict) -> str:
    """Итог по h: «устойчив» только если цель достигнута и не зависит от HYDR и зерна; иначе — перечень зависимостей."""
    c = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731
    if not f["reached"]:
        return f"цель {c(f['target'])} не достигнута (М17 full {c(f['m17'])})"
    deps = [d for d, on in ((f"HYDR (без неё М17 {c(f['m17_without_hydr'])} выше цели {c(f['target'])})", f["hydr_dep"]), ("зерна", f["seed_dep"])) if on]
    return "результат устойчив к HYDR и зерну" if not deps else "результат зависит от " + " и ".join(deps)
