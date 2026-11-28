"""Сверка простоты XGBoost h1/h5/h22 (без пересчёта выбора): решения `STAT/NI_FIX.csv` и числа отчётов U / T2 против пересчёта М17 dev из рядов."""
from __future__ import annotations

import re

import pandas as pd

from ..common.data import ROOT
from . import inputs as I

R = ROOT / "docs/otchety/gl3v"
NI_COLS = ("h", "exact_id", "exact_kl", "exact_inputs", "simple_id", "simple_kl", "simple_inputs", "loss_pct", "upper90_pct", "accepted", "verdict")


def ni_rows() -> pd.DataFrame:
    """Строки XGBoost в NI_FIX.csv (решение (42): принята простая или остаётся точная)."""
    d = pd.read_csv(I.NI_COPY)  # копия входа из снимка (Р5-FIXV2), не живой NI_FIX
    return d[(d["model"].str.startswith("XGBoost")) & d["exact_id"].notna()][list(NI_COLS) + ["m17_exact", "m17_simple"]].reset_index(drop=True)


def _nums(line: str) -> list:
    return [float(x.replace(",", ".")) for x in re.findall(r"(?<![\w.,])-?\d+[.,]\d+(?![\w])", line)]


def _line(path, needle: str) -> str:
    got = [ln for ln in path.read_text(encoding="utf-8").splitlines() if needle in ln]
    if not got:
        raise ValueError(f"{path.name}: нет строки «{needle}»")
    return got[0]


def doc_refs() -> list:
    """Числа из отчётов, которые сверяются: (h, окно, источник, значение отчёта)."""
    h1 = _nums(_line(R / "T2/FIX/SIMP_H1.md", "с КЛ2 у обеих сторон"))  # цель, full точная, full простая, …, dev точная (инд. 6), dev простая (7)
    s5 = _nums(_line(R / "U/S/S_DEV.md", "| T2U.Kv.r2 |"))  # первое число — М17 dev
    u22 = _nums(_line(R / "U/U_REPORT.md", "| рекомендованная — простая | `T2U.Kv` |"))  # М17 full, +%, D1 full, М17 dev (индексы 0, 3)
    return [(1, "full", "T2/FIX/SIMP_H1.md (точная T2-FULL+КЛ2)", h1[1]), (1, "dev", "T2/FIX/SIMP_H1.md (точная T2-FULL+КЛ2)", h1[6]),
            (5, "dev", "U/S/S_DEV.md (T2U.Kv.r2)", s5[0]), (22, "full", "U/U_REPORT.md (T2U.Kv)", u22[0]), (22, "dev", "U/U_REPORT.md (T2U.Kv)", u22[3])]


def check_rows(T: pd.DataFrame) -> pd.DataFrame:
    """Число отчёта против пересчёта рекомендованной версии (допуск — округление отчёта, 6e-5)."""
    rows = []
    for h, w, src, doc in doc_refs():
        g = T[(T["h"] == h) & (T["model"] == "xgb") & (T["window"] == w)]
        calc = float(g["q"].mean())
        rows.append({"h": h, "window": w, "source": src, "doc": doc, "calc": calc, "diff": doc - calc, "ok": bool(abs(doc - calc) <= 6e-5)})
    return pd.DataFrame(rows)


def decision_rows(T: pd.DataFrame) -> pd.DataFrame:
    """Решение (42) из NI_FIX и пересчёт dev выбранной версии (принята простая — М17 простой; иначе точной) против M17 в NI_FIX."""
    ni = ni_rows()
    out = []
    for _, r in ni.iterrows():
        g = T[(T["h"] == r["h"]) & (T["model"] == "xgb") & (T["window"] == "dev")]
        chosen = r["m17_simple"] if r["accepted"] == "да" else r["m17_exact"]
        out.append(r[list(NI_COLS)].to_dict() | {"m17_dev_ni_chosen": chosen, "m17_dev_calc": float(g["q"].mean()), "diff": float(g["q"].mean()) - chosen})
    return pd.DataFrame(out)
