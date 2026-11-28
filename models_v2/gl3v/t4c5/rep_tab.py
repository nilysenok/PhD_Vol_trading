"""Р5-T4C5R: таблицы отчётов цикла 5 — лестница R1, слои Λ, таблица 2×2 «B0 / Λ(B0) / F / Λ(F)», N на день регистрации. Только чтение сохранённых единиц `T4C5H<h>.unit_h<h>_O.pkl`.

Вклады (карточки, разд. 4): калибровка — Λ(B0) против B0; архитектура — F против B0 и Λ(F) против Λ(B0); собственная ценность гибрида (п. 7.4) — только Λ(F) против Λ(B0).
Λ0 (слой не выбран) — ячейка Λ равна своему ряду без слоя. N программы — на день регистрации (последняя строка `T4C5*` реестра), не из живого реестра (классы № 178/215).
"""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c5 import ladder as LD, run

ROW_COLS = ["h", "slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better", "year_worst", "tickers_better", "p_dm", "a", "b", "c", "d", "e42", "f_ctl", "pass", "accepted", "reason"]
LAM_COLS = ["h", "base", "layer", "role", "m17_base", "m17_alt", "adv", "years_better", "tickers_better", "p_dm", "rule24", "rel_pct", "years24", "p24", "ctl_ok", "selected"]


def dev_unit(h: int) -> dict:
    with open(run.unit_path(h), "rb") as f:
        return pickle.load(f)


def sha_of(h: int) -> str:
    return hashlib.sha256(run.unit_path(h).read_bytes()).hexdigest()[:12]


def _flat(r: dict) -> dict:
    return {k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))}


def ladder_table(h: int, u: dict) -> pd.DataFrame:
    return pd.DataFrame([_flat(r) for r in u["rows"]]).reindex(columns=ROW_COLS)


def lam_table(h: int, u: dict) -> pd.DataFrame:
    rows = [{**_flat(r), "base": side} for side in ("B0", "F") for r in u["lam_rows"][side]]
    return pd.DataFrame(rows).assign(h=h).reindex(columns=LAM_COLS)


def grid_2x2(sc: dict, lam: dict) -> pd.DataFrame:
    """sc: имя ряда -> {m17, d1}; ячейки B0, Λ(B0), F, Λ(F); Δ к B0, вклады."""
    names = {"B0": "B0", "Λ(B0)": f"{lam['B0']}.B0" if lam.get("B0") else "B0", "F": "F", "Λ(F)": f"{lam['F']}.F" if lam.get("F") else "F"}
    b0 = sc["B0"]["m17"]
    t = pd.DataFrame([dict(cell=c, series=s, m17=sc[s]["m17"], d1=sc[s]["d1"], vs_B0_pct=100 * (sc[s]["m17"] / b0 - 1)) for c, s in names.items()])
    m = t.set_index("cell")["m17"]
    t.attrs["contrib"] = {"калибровка: Λ(B0) против B0": 100 * (m["Λ(B0)"] / m["B0"] - 1), "архитектура: F против B0": 100 * (m["F"] / m["B0"] - 1),
                          "собственная ценность гибрида = архитектура над одним Λ: Λ(F) против Λ(B0)": 100 * (m["Λ(F)"] / m["Λ(B0)"] - 1)}
    return t


def n_registered() -> int:
    """Пары (id, h) реестра до последней строки `T4C5*` включительно + прежние раунды."""
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    own = {i for i, _ in LD.all_registered()}
    last = max(k for k, r in enumerate(rows) if r["id"] in own)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def md(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False) if len(d) else "—"
