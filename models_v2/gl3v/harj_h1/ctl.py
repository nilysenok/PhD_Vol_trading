"""HARJ-H1: готовые ряды проекта (только чтение) и контроль воспроизведения ступеней 1в и 2 (допуск 1e-9 по f; rv и t⁺ равны; ключи равны).
Ряды в файлах доходят до 2026 года по дате; в расчёт и сверку берутся только годы окна (`metr.clip`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, spec as S

T1 = S.SAVED / "T1"


def _frame(df: pd.DataFrame, f: str = "f", rv: str = "rv", tp: str = "tp") -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(df["date"]), "ticker": df["ticker"], "rv": df[rv], "f": df[f], "tp": pd.to_datetime(df[tp])}).reset_index(drop=True)


def saved(name: str, window: str) -> pd.DataFrame:
    """Готовый ряд проекта в формате (date, ticker, rv, f, tp), строки окна. name: 1v, 2, 6, exact (точная без КЛ), K1E1, R9."""
    w = window
    if name == "1v":
        d = pd.read_parquet(T1 / f"T1s4.R1.KL0.dev.h1.parquet") if w == "dev" else pd.read_parquet(T1 / "T1s4.R1.KL1.full.h1.parquet")
        out = _frame(d) if w == "dev" else _frame(d.assign(f=d["f"] / d["c"]))  # full: КЛ0 = ряд с КЛ1, делённый на c
    elif name == "2":
        out = _frame(pd.read_parquet(T1 / f"T1s5.K1.KL0.{w}.h1.parquet"))
    elif name == "6":
        out = _frame(pd.read_parquet(S.SAVED / f"KAL/KAL.HARJ.KL1.{w}.h1.parquet"), f="f_s0")
    elif name == "exact":
        out = _frame(pd.read_parquet(T1 / "T1-FULL-FINAL_h1.parquet"), rv="y", tp="t_plus")
    elif name == "K1E1":
        out = _frame(pd.read_parquet(T1 / f"T1s5.Z.K1E1.KL0.{w}.h1.parquet"))
    elif name == "R9":
        out = _frame(pd.read_parquet(S.SAVED / f"UPR11/UPR11.HJ1.R9.{w}.parquet"))
    else:
        raise ValueError(name)
    return metr.clip(out, w)


def compare(mine: pd.DataFrame, saved_df: pd.DataFrame) -> dict:
    """Сверка своего ряда с готовым на общих ключах: ключи, rv, t⁺, максимальное относительное расхождение f."""
    a, b = mine.set_index(["date", "ticker"]).sort_index(), saved_df.set_index(["date", "ticker"]).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    rel = float(np.max(np.abs(a["f"].to_numpy() / b["f"].to_numpy() - 1.0))) if len(common) else float("nan")
    return {"n_mine": len(mine), "n_saved": len(saved_df), "n_common": len(common), "keys_equal": len(common) == len(mine) == len(saved_df),
            "rv_equal": bool(np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy())), "tp_equal": bool((a["tp"] == b["tp"]).all()), "max_rel_f": rel,
            "ok": bool(len(common) == len(mine) == len(saved_df) and rel <= S.TOL_REPRO and np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy()) and (a["tp"] == b["tp"]).all())}


def recorded_check(name: str, window: str, q: float) -> dict:
    """Сверка М17 готовой ступени с числом, записанным в карточке (округлено до 6 знаков)."""
    want = S.RECORDED[name][window]
    return {"step": name, "window": window, "mine": q, "recorded": want, "abs_diff": abs(q - want), "ok": abs(q - want) <= S.TOL_REC}
