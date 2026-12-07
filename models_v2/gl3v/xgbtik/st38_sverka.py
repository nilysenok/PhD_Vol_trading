"""Лист ИТ-Л2: самопроверки рядов версии (чистые функции над готовыми таблицами; чтения файлов — в `st38_ryady`).

  vs_vybor(losses_full, losses_t19, sel)  М17 по файлам потерь (А, Б, 2019) против чисел `VYBOR_K11.csv` до 6 знаков;
  vs_k14(series, k14_series, losses, k14_losses)  ключи (бумага, дата) и rv против рядов HAR-J K14, ряд d_t и его сумма против М17(K14) − М17(версии) на общих строках.
Ряды K14 — только чтение (`st26_metrika.K14_DIR`); столбец `rv` обоих рядов — цель строки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st38_ryad as R

DECIMALS = 6
RTOL_RV = 1e-12
ATOL_D = 1e-12


def vs_vybor(losses_full: pd.DataFrame, losses_t19: pd.DataFrame, sel: dict) -> dict:
    """{'A','B','T19': (по файлам, по VYBOR, совпало до 6 знаков)}; sel — {'A','B','T19'} из `VYBOR_K11.csv` (M17_full_A, M17_full_B, M17_2019)."""
    got = {"A": R.m17(losses_full, "A"), "B": R.m17(losses_full, "B"), "T19": R.m17(losses_t19, "A")}
    return {k: (got[k], sel[k], round(got[k], DECIMALS) == round(sel[k], DECIMALS)) for k in got}


def key_diff(a: pd.DataFrame, b: pd.DataFrame) -> tuple:
    """(только в a, только в b) по ключу (ticker, date); дубли ключа — ValueError."""
    for x in (a, b):
        if x.duplicated(R.KEY).any():
            raise ValueError("дубли ключа (ticker, date)")
    m = a[R.KEY].merge(b[R.KEY], on=R.KEY, how="outer", indicator=True)["_merge"]
    return int((m == "left_only").sum()), int((m == "right_only").sum())


def rv_rel(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Максимум |rv_a / rv_b − 1| по общим ключам; обе цели пусты — расхождения нет; пусто только с одной стороны — inf."""
    m = a[R.KEY + ["rv"]].merge(b[R.KEY + ["rv"]], on=R.KEY, suffixes=("_a", "_b"))
    x, y = m["rv_a"].to_numpy(dtype=float), m["rv_b"].to_numpy(dtype=float)
    both_nan = np.isnan(x) & np.isnan(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(both_nan, 0.0, np.where(y == 0, np.where(x == 0, 0.0, np.inf), np.abs(x / y - 1.0)))
    rel = np.where(np.isnan(rel), np.inf, rel)
    return float(rel.max()) if len(rel) else 0.0


def vs_k14(series: pd.DataFrame, k14_series: pd.DataFrame, losses: pd.DataFrame, k14_losses: pd.DataFrame) -> dict:
    """Сверка с K14: строк, ключи (только у версии / только у K14), макс. отн. расхождение rv, ряд d_t (K14 — база `b`: плюс — версия лучше), его сумма и М17 обеих на общих строках."""
    only_v, only_k = key_diff(series, k14_series)
    d = R.d_series(losses, k14_losses)
    ma, mb = R.m17_common(losses, k14_losses)
    return {"n": len(series), "n_k14": len(k14_series), "only_version": only_v, "only_k14": only_k, "rv_rel": rv_rel(series, k14_series),
            "n_dt": int(len(d)), "sum_dt": float(d.sum()), "m17_version": ma, "m17_k14": mb, "diff_ok": bool(abs(float(d.sum()) - (mb - ma)) <= ATOL_D)}


def problems(sel_res: dict, k14_res: dict, n_expect: int = 39492) -> list:
    """Список нарушений гейтов по результатам `vs_vybor` и `vs_k14` одного горизонта (пустой — всё в порядке)."""
    out = [f"М17 {k}: файлы {g:.8f}, VYBOR {v:.8f}" for k, (g, v, ok) in sel_res.items() if not ok]
    if k14_res["n"] != n_expect or k14_res["n_k14"] != n_expect:
        out.append(f"строк {k14_res['n']} (K14 {k14_res['n_k14']}), ожидалось {n_expect}")
    if k14_res["only_version"] or k14_res["only_k14"]:
        out.append(f"ключи: только у версии {k14_res['only_version']}, только у K14 {k14_res['only_k14']}")
    if not k14_res["rv_rel"] <= RTOL_RV:
        out.append(f"rv не совпал с K14: {k14_res['rv_rel']:.3e}")
    if not k14_res["diff_ok"]:
        out.append(f"сумма d_t {k14_res['sum_dt']:.12f} ≠ М17(K14) − М17(версии) {k14_res['m17_k14'] - k14_res['m17_version']:.12f}")
    return out
