"""Старый DM (табл. 3.7: 13,55 / 3,41 / 7,03): воспроизведение процедуры старой программы на сохранённых прогнозах и ступенчатая декомпозиция (Р4-STAT, п. 3).

Данные — `moex_volatility/results/final/data/predictions_walkforward` (печатный HAR-J и `hybrid_adaptive`), строки 2017–2025 (2026 не читается).
Старая процедура: d = QLIKE(HAR-J) − QLIKE(гибрид) по строке; t = mean/(std/√n) по пулу строк (`update_final.dm_test` с lag = max(1, h − 1) — на массиве строк в порядке файла).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats as sps

from ..common import evalq, stats
from ..common.m17_series import WF
from . import boot, core
from . import series as S

PRINT = {1: 13.55, 5: 3.41, 22: 7.03}  # табл. 3.7 диссертации
PRINT_D1 = {"har": 0.796, "hyb": 0.762}  # печатные D1 h = 5 (HAR-J, гибрид)
VARIANTS = {"hybrid_adaptive": "hybrid_adaptive_h5_annual", "hybrid_best": "hybrid_best_h5_annual", "hybrid_v2": "hybrid_v2_h5_annual",
            "hybrid (walk_forward_full)": "hybrid_h5_annual"}


def qlike_old(y, f):
    """QLIKE старой программы (`update_final.qlike_per_obs`): прогноз зажат снизу 1e-10."""
    r = y / np.clip(f, 1e-10, None)
    return r - np.log(r) - 1.0


def _read(name: str) -> pd.DataFrame:
    d = pd.read_parquet(WF / f"{name}.parquet", filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
    return d[["date", "ticker", "rv_actual", "rv_pred"]]


def rows(h: int, hyb: str = "hybrid_adaptive") -> pd.DataFrame:
    """Строки HAR-J в порядке файла с потерей гибрида; ключи (date, ticker) сверены."""
    har, hy = _read(f"har_h{h}_annual"), _read(f"{hyb}_h{h}_annual" if hyb == "hybrid_adaptive" else hyb)
    m = har.merge(hy, on=["date", "ticker"], suffixes=("", "_h"), how="inner", validate="one_to_one")
    assert np.allclose(m["rv_actual"], m["rv_actual_h"]), "факт rv разный"
    return pd.DataFrame({"date": m["date"], "ticker": m["ticker"], "har": qlike_old(m["rv_actual"], m["rv_pred"]), "hyb": qlike_old(m["rv_actual"], m["rv_pred_h"])})


def t_simple(d: np.ndarray) -> float:
    """Простое t по пулу строк (как `update_final.dm_test` на независимых строках): конечные d, mean/(std ddof = 1/√n)."""
    d = d[np.isfinite(d)]
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def dm_old(d: np.ndarray, h: int) -> float:
    """`dm_test` старой программы: Бартлетт, lag = max(1, h − 1), на массиве строк в порядке файла (np.cov, ddof = 1)."""
    lag, T = max(1, h - 1), len(d)
    s = np.var(d, ddof=1) + sum(2 * (1 - k / (lag + 1)) * np.cov(d[k:], d[:-k])[0, 1] for k in range(1, lag + 1))
    return float(d.mean() / np.sqrt(s / T))


def scale_for(R: pd.DataFrame, target: float) -> float:
    """Множитель потерь гибрида c, при котором простое t равно target (гипотеза «потери умножены на c»)."""
    f = lambda c: t_simple((R["har"] - c * R["hyb"]).to_numpy()) - target  # noqa: E731
    return float(optimize.brentq(f, 0.5, 1.2))


def decompose(h: int) -> dict:
    """Ступени: пул строк → Бартлетт по порядку строк → ряд средних по дате (Ньюи–Уэст) → D_t по (45) + HLN → бутстрап по датам."""
    R = rows(h)
    d = (R["har"] - R["hyb"]).to_numpy()
    nw = stats.dm(R.assign(date=pd.to_datetime(R["date"])).sort_values(["date", "ticker"]), "har", "hyb", h)
    fh, fr = S.current("hyb", h), S.current("har", h)
    L = core.pair_losses(fh, fr, h, "full")
    r = core.dm_m17(fh, fr, h, "full", L=L)
    bt = boot.boot_m17(L, h, boot.B_MAIN)
    return {"h": h, "n": len(d), "T": r["T"], "mean_d": float(d.mean()), "t_simple": t_simple(d), "t_old_rows": dm_old(d, h),
            "t_daily_hac": nw["nw"]["t"], "lag_daily": nw["nw"]["lag"], "t_dt": r["dm"], "t_dt_hln": r["dm_hln"], "lag_dt": r["lag"], "p1_dt": r["p1"],
            "p_boot": bt["p_boot"], "rel_pct": r["rel_pct"], "sum_check": core.sum_check(L), "p_simple": float(sps.norm.sf(abs(t_simple(d)))) * 2}


def h5_variants() -> list:
    """h = 5: простое t для всех сохранённых вариантов гибрида против печатного HAR-J (поиск ряда, дающего 3,41), и ряд V1 из walkforward_all_h5(_corrected)."""
    out = []
    for lab, f in VARIANTS.items():
        R = rows(5, lab if lab == "hybrid_adaptive" else f)
        out.append((lab, len(R), t_simple((R["har"] - R["hyb"]).to_numpy())))
    for fname in ("walkforward_all_h5", "walkforward_all_h5_corrected"):
        w = pd.read_parquet(WF / f"{fname}.parquet", filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
        d = qlike_old(w["rv_actual"], w["pred_HAR-J"]) - qlike_old(w["rv_actual"], w["pred_V1_Adaptive"])
        out.append((f"{fname}: pred_V1_Adaptive", len(w), t_simple(d.to_numpy())))
    return out


def hypotheses() -> dict:
    """Проверка механизмов 3,41 на h = 5: множитель потерь, печатные D1 при фактическом разбросе d, согласованность p."""
    R = rows(5)
    d = (R["har"] - R["hyb"]).to_numpy()
    sd = d.std(ddof=1)
    return {"c_for_341": scale_for(R, 3.41), "t_at_0955": t_simple((R["har"] - 0.955 * R["hyb"]).to_numpy()),
            "t_print_means": (PRINT_D1["har"] - PRINT_D1["hyb"]) / (sd / np.sqrt(len(d))), "p_of_341": float(2 * sps.norm.sf(3.41)),
            "t_for_p0001": float(sps.norm.isf(0.0001 / 2)), "mean_qlike_har": float(R["har"].mean()), "mean_qlike_hyb": float(R["hyb"].mean())}


def sibling_files() -> dict:
    """Файлы печатной программы: строки h = 5 в `dm_tests_dissertation_FINAL.csv` и `dm_tests_final.csv`; совпадение остальных строк."""
    base = WF.parents[1] / "metrics_extra"
    a = pd.read_csv(base / "dm_tests_dissertation_FINAL.csv").set_index(["horizon", "test"])
    b = pd.read_csv(base / "dm_tests_final.csv").set_index("horizon")
    same = {}
    for h in (1, 5, 22):
        for t in ("QLIKE", "MSE", "MAE"):
            same[(h, t)] = (float(a.loc[(f"h={h}", t), "t_stat"]), float(b.loc[f"h{h}", f"{t}_t"]), float(a.loc[(f"h={h}", t), "p_value"]))
    return same
