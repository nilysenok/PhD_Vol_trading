"""T1 цикл 10 (h = 22): регрессоры вариантов RS1 (знаковая доля полувариаций), Q1 (ln RV_d·√rkurt_d), J1a/J1b (блок скачков 5 → 1) и проверка входов (карточка, разд. 1, 4, 6).

Все столбцы — по строкам бумаги, кончающимся днём d (PIT). Матрица FINAL — первые 8 столбцов (`t1.feat.build`, jump k0); добавки — в конце, поэтому вложение в FINAL — исключение нулевого столбца.
`share_signed`, `sqrt_kurt`, `jump_share_m` — точки подмены для тестов-мутантов (вызываются через глобальные имена модуля)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine, feat

from . import c10_spec as S

CFG = engine.cfg_full(S.FINAL_CFG)
TOL_ID = 1e-12  # относительный допуск тождества rsv_pos + rsv_neg = rv
RAW_COLS = ["date", "ticker", "rv", "rsv_pos", "rsv_neg", "rkurt"]


class InputError(Exception):
    """Источник не удовлетворяет проверке входа (карточка, разд. 1)."""


def share_signed(p: pd.DataFrame) -> np.ndarray:
    """s_d = (RS⁺ − RS⁻)/(RS⁺ + RS⁻) дня d; при RS⁺ + RS⁻ ≤ 0 — 0 (Д4, карточка разд. 2). При RS⁺ = RS⁻ строго 0."""
    pos, neg = p["rsv_pos"].to_numpy(float), p["rsv_neg"].to_numpy(float)
    den, out = pos + neg, np.zeros(len(p))
    m = den > 0
    out[m] = (pos[m] - neg[m]) / den[m]
    return out


def sqrt_kurt(p: pd.DataFrame) -> np.ndarray:
    """√rkurt дня d (rkurt = Σr⁴/(RV² + 1e-10) из панели)."""
    return np.sqrt(p["rkurt"].to_numpy(float))


def jump_share_m(p: pd.DataFrame, w: int = 22) -> np.ndarray:
    """Σ_w J / Σ_w RV по w строкам бумаги, кончающимся днём d (RV с подстановкой Д4, как окна FINAL); NaN в первых w − 1 строках бумаги."""
    s, jj, tk = feat.rv_pos(p)[0], p["jump"].fillna(0.0), p["ticker"]
    roll = lambda x: x.groupby(tk, sort=False).transform(lambda v: v.rolling(w).sum())  # noqa: E731
    return (roll(jj) / roll(s)).to_numpy(float)


def build22(p: pd.DataFrame, variant: str) -> tuple:
    """(X, ok) варианта: B0 — матрица FINAL (8 столбцов); RS1/Q1/RSQ — FINAL + добавки; J1a — d, w, m, ln J_t; J1b — d, w, m, доля скачка за месяц. Строки ok — как у FINAL."""
    X0, ok = feat.build(p, CFG)
    if variant == "B0":
        return X0, ok
    if variant in S.EXTRAS:
        cols = {"s": share_signed(p), "q": X0[:, 0] * sqrt_kurt(p)}
        return np.column_stack([X0] + [cols[c] for c in S.EXTRAS[variant]]), ok
    if variant == "J1a":
        return X0[:, :4], ok
    if variant == "J1b":
        return np.column_stack([X0[:, :3], np.nan_to_num(jump_share_m(p), nan=0.0)]), ok
    raise ValueError(f"вариант {variant!r}")


def read_raw(scope: str) -> pd.DataFrame:
    """Сырые столбцы источника (до медианного заполнения панели) для проверки входа; строки позже отсечки scope не читаются (фильтр чтения)."""
    cut = data.CUT[scope]
    raw = pd.read_parquet(data.FEATURES_DISS, columns=RAW_COLS, filters=[("date", "<=", cut)])
    raw["date"] = pd.to_datetime(raw["date"])
    return raw[raw["date"] <= cut].reset_index(drop=True)


def input_counts(raw: pd.DataFrame, panel: pd.DataFrame | None = None) -> dict:
    """Показатели входа: тождество RS⁺ + RS⁻ = RV, NaN и RV ≤ 0, rkurt; при `panel` — число значений, изменённых медианным заполнением панели."""
    d = (raw["rsv_pos"] + raw["rsv_neg"] - raw["rv"]).abs() / raw["rv"].where(raw["rv"] > 0)
    row = {"n_rows": int(len(raw)), "n_tickers": int(raw["ticker"].nunique()), "last_date": str(raw["date"].max().date()),
           "max_rel_identity": float(d.max()), "n_rv_le0": int((raw["rv"] <= 0).sum()),
           "n_nan": int(raw[["rv", "rsv_pos", "rsv_neg", "rkurt"]].isna().sum().sum()), "n_rsv_neg_zero": int((raw["rsv_neg"] == 0).sum()),
           "rkurt_min": float(raw["rkurt"].min()), "rkurt_max": float(raw["rkurt"].max())}
    if panel is not None:  # заполнение медианой панели не должно действовать
        c = ["rsv_pos", "rsv_neg", "rkurt"]
        m = panel[["ticker", "date"] + c].merge(raw[["ticker", "date"] + c], on=["ticker", "date"], suffixes=("", "_raw"), validate="one_to_one")
        row["n_panel_changed"] = int(sum((m[x] != m[x + "_raw"]).sum() for x in c)) + (len(panel) - len(m))
    return row


def check_inputs(raw: pd.DataFrame, panel: pd.DataFrame | None = None) -> dict:
    """Проверка входа (G1, dev): тождество, отсутствие NaN и RV ≤ 0, rkurt ∈ (0, 1], медианное заполнение не действует. Нарушение — InputError; иначе строка `dev_inputs.csv`."""
    row = input_counts(raw, panel)
    bad = (row["max_rel_identity"] > TOL_ID or row["n_rv_le0"] or row["n_nan"] or not row["rkurt_min"] > 0 or row["rkurt_max"] > 1.0 + 1e-9 or row.get("n_panel_changed"))
    if bad:
        raise InputError(f"вход не прошёл проверку: {row}")
    return row
