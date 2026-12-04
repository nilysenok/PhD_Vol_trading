"""H22B: кадр dev (F3 + панель), кандидат, срез, правило остановки, таблицы. Только dev: любая t⁺ > 31.12.2021 — отказ."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22b import inputs, leak, rel, sloy, store, train

F3_PATH = inputs.EXT / "data/regen/gl3v/T3/T3c3.F3.h22.s0.parquet"
M17_F3_DEV = 0.526468  # FIX/FIX_h22.json
STOP_YEARS = (2017, 2018, 2019)
STOP_LIMIT = -2.0  # %, карточка: хуже среза более чем на 2 %


def frame(pr: pd.DataFrame) -> pd.DataFrame:
    """Кадр F3 dev с датой цели и якорем; факт ряда должен совпасть с RV дня t+22 панели."""
    f3 = pd.read_parquet(F3_PATH, columns=["date", "ticker", "rv", "f"])
    f3["date"] = pd.to_datetime(f3["date"])
    D = f3.merge(pr[["date", "ticker", "tp", "y", "lm252"]], on=["date", "ticker"], how="left", validate="one_to_one")
    if D["tp"].isna().any() or D["tp"].max() > inputs.CUT or D["date"].max() > inputs.CUT:
        raise SystemExit("отказ: строка без t⁺ или с t⁺/датой > 31.12.2021")
    assert np.allclose(D["rv"], D["y"], rtol=1e-12), "факт ряда ≠ RV панели"
    if (D["rv"] <= 0).any():
        raise SystemExit(f"отказ: {(D['rv'] <= 0).sum()} строк F3 с rv ≤ 0 (кадр не как у диагностики)")
    return D.sort_values(["date", "ticker"]).reset_index(drop=True)


def _z(D: pd.DataFrame, Z: pd.DataFrame) -> pd.Series:
    m = D[["date", "ticker"]].merge(Z[["date", "ticker", "zhat"]], on=["date", "ticker"], how="left", validate="one_to_one")
    return pd.Series(m["zhat"].to_numpy(float), index=D.index)


def cand_ln(D: pd.DataFrame, Z: pd.DataFrame) -> pd.Series:
    """ln F кандидата = M_d + ẑ (центрирован); строки без ẑ — как F3."""
    return rel.combine(np.log(D["f"]), _z(D, Z), D["date"])


def seed_mean(Zs: list[pd.DataFrame]) -> pd.DataFrame:
    """Геометрическое среднее зёрен F = среднее ẑ (ln F = M_d + ẑ линейно по ẑ). Строки обязаны совпасть по ключам."""
    base = Zs[0][["date", "ticker", "rv"]].copy()
    for Z in Zs[1:]:
        assert (Z["date"].to_numpy() == base["date"].to_numpy()).all() and (Z["ticker"].to_numpy() == base["ticker"].to_numpy()).all()
    base["zhat"] = np.mean([Z["zhat"].to_numpy() for Z in Zs], axis=0)
    return base


def stop_rule(D: pd.DataFrame, Z42: pd.DataFrame) -> dict:
    """Правило остановки: шаги 2017–2019, зерно 42; хуже среза более чем на 2 % — остановка."""
    f3, fs = D["f"].to_numpy(), sloy.slice_f(D)
    fc = np.exp(cand_ln(D, Z42).to_numpy())
    vs, v3 = sloy.row(D, fs, fc, STOP_YEARS), sloy.row(D, f3, fc, STOP_YEARS)
    return {"years": "2017-2019", "seed": 42, "M17_cand": vs["M17"], "M17_slice": vs["M17_base"], "effect_vs_slice_pct": vs["effect_pct"],
            "effect_vs_f3_pct": v3["effect_pct"], "limit_pct": STOP_LIMIT, "decision": "STOP" if vs["effect_pct"] < STOP_LIMIT else "GO"}


def verdict(r3: dict, rs: dict, seeds: dict, ctrl: dict) -> dict:
    """Условия карточки H22-3: R2 к F3 (а)–(д), срез (≥ 1,0 % и p < 0,10), контроль (< половины эффекта)."""
    c = {"а: эффект ≥ 1,0 %": r3["effect_pct"] >= 1.0,
         "б: ≥ 3 лет из 5 и худший ≥ −5 %": r3["years_better"] >= 3 and r3["worst_year_pct"] >= -5.0,
         "в: ≥ 10 бумаг": r3["tickers_better"] >= 10,
         "г: p DM < 0,10": r3["dm_p1"] < 0.10,
         "д: знак на каждом зерне (+)": all(v["effect_pct"] > 0 for v in seeds.values()),
         "срез: эффект к срезу ≥ 1,0 %": rs["effect_pct"] >= 1.0,
         "срез: p DM к срезу < 0,10": rs["dm_p1"] < 0.10,
         "контроль: эффект < половины": ctrl["effect_pct"] < 0.5 * r3["effect_pct"]}
    r2 = all(list(c.values())[:5])
    return {"conditions": c, "R2": r2, "justified": r2 and all(list(c.values())[5:7]) and c["контроль: эффект < половины"]}


def build_all(D: pd.DataFrame, seeds=train.SEEDS) -> dict:
    """Все строки итога по рядам на диске (только чтение рядов)."""
    Zs = {s: store.read_all("Z", s) for s in seeds}
    Zf = seed_mean(list(Zs.values()))
    f3, fs = D["f"].to_numpy(), sloy.slice_f(D)
    fin = np.exp(cand_ln(D, Zf).to_numpy())
    per = {s: sloy.row(D, f3, np.exp(cand_ln(D, Z).to_numpy())) for s, Z in Zs.items()}
    ctrl = sloy.row(D, f3, np.exp(cand_ln(D, store.read_all("ZP", 42)).to_numpy()))
    r3, rs = sloy.row(D, f3, fin), sloy.row(D, fs, fin)
    ident = leak.identity_max(cand_ln(D, Zf), np.log(D["f"]), D["date"])
    return {"final_vs_f3": r3, "final_vs_slice": rs, "slice_vs_f3": sloy.row(D, f3, fs), "seeds": per, "control": ctrl,
            "verdict": verdict(r3, rs, per, ctrl), "identity_max": ident, "max_tp": str(max(Z["tp"].max() for Z in Zs.values()).date()),
            "steps": sorted({int(y) for Z in Zs.values() for y in Z["year"].unique()})}
