"""Р5-T4C6R: таблицы отчётов цикла 6 — лестница R1, таблица 2×2 «B0 / Λ(B0) / F / Λ(F)», N на день регистрации. Только чтение сохранённых единиц `T4C6H<h>.unit_h<h>_O.pkl`.

Λ = КЛ0 объявлен до счёта (карточки разд. 6): Λ(B0) ≡ B0, Λ(F) ≡ F, вклад калибровки 0 по объявлению; вклад архитектуры — F против B0 (`t4c5.rep_tab.grid_2x2` при пустом `lam`).
N программы — на день регистрации (последняя строка `T4C6*` реестра), не из живого реестра (классы № 178/215).
"""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c5 import rep_tab as T5
from models_v2.gl3v.t4c6 import ladder as LD, run

grid_2x2, md = T5.grid_2x2, T5.md
ROW_COLS = ["h", "slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better", "year_worst", "tickers_better", "p_dm", "a", "b", "c", "d", "e42", "f_ctl", "pass", "accepted", "reason"]


def dev_unit(h: int) -> dict:
    with open(run.unit_path(h), "rb") as f:
        return pickle.load(f)


def sha_of(h: int) -> str:
    return hashlib.sha256(run.unit_path(h).read_bytes()).hexdigest()[:12]


def _flat(r: dict) -> dict:
    return {k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))}


def ladder_table(h: int, u: dict) -> pd.DataFrame:
    return pd.DataFrame([_flat(r) for r in u["rows"]]).reindex(columns=ROW_COLS)


def n_registered() -> int:
    """Пары (id, h) реестра до последней строки `T4C6*` включительно + прежние раунды."""
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    own = {i for i, _ in LD.all_registered()}
    last = max(k for k, r in enumerate(rows) if r["id"] in own)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def md_ctl(u: dict) -> str:
    out = []
    for r in u["rows"]:
        if r["role"] in ("cand", "simple"):
            c = "; ".join(f"{k}: М17 {v['m17']:.4f}, p {v['p']:.3f}, {'не хуже и p < 0,10' if v['ok'] else 'не выполнено'}" for k, v in r["ctl"].items())
            out.append(f"- {r['name']} ({'ступень' if r['role'] == 'cand' else 'простая версия'}): к базе слота {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.3f}; контроли — {c}"
                       + (f"; контроль совпал со ступенью {r['ctl_identical']}" if r["ctl_identical"] else "") + (f"; не прошла: {r['reason']}" if not r["pass"] else "; прошла R1"))
    return "\n".join(out)
