"""Р5-C7R, K7-12: таблицы отчётов цикла 7 — лестница R1, 2×2, диагностика `RFit`, N на день регистрации. Только чтение сохранённых единиц `T4C7H<h>.unit_h<h>_O.pkl` и `full_h<h>_O.pkl`.

Λ = КЛ0 объявлен до счёта (карточки): вклад калибровки 0; 2×2 — ячейки `run_unit.grid` (B = F_K с КЛ0, Λ(B) = F⁰ = c_K·F_K, F_raw = F_K·A, F = c_K·F_K·A) по принятой ступени, даже если ворота не пройдены.
N программы — на день регистрации dev (число пар dev `T4C7*` до первой строки результата), не из живого реестра (классы № 178/215)."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c7 import ladder as LD, run, run_full as RF

ROW_COLS = ["h", "slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better", "year_worst", "tickers_better", "p_dm", "a", "b", "c", "d", "e42", "f_ctl", "pass", "accepted", "reason"]


def dev_unit(h: int) -> dict:
    with open(run.unit_path(h), "rb") as f:
        return pickle.load(f)


def full_unit(h: int):
    if not RF.full_path(h).exists():
        return None
    with open(RF.full_path(h), "rb") as f:
        return pickle.load(f)


def sha_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _flat(r: dict) -> dict:
    return {k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))}


def ladder_table(h: int, u: dict) -> pd.DataFrame:
    return pd.DataFrame([_flat(r) for r in u["rows"]]).reindex(columns=ROW_COLS)


def n_registered() -> int:
    """Пары (id, h) реестра до последней регистрации dev `T4C7*` включительно + прежние раунды (как C6; не зависит от последующих записей)."""
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    last = max(k for k, r in enumerate(rows) if r["id"].startswith("T4C7") and r["scope"] == "dev")
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def grid_table(cells: list) -> pd.DataFrame:
    g = pd.DataFrame(cells)
    return g[["cell", "m17", "d1"]] if len(g) else pd.DataFrame(columns=["cell", "m17", "d1"])


def contrib(cells: list) -> dict:
    """Вклады (%) М17: архитектура F против Λ(B) = F⁰; калибровка — 0 по объявлению (Λ = КЛ0)."""
    if not cells:
        return {}
    m = {c["cell"].split(" ")[0]: c["m17"] for c in cells}
    return {"ступень к F⁰ (F против Λ(B))": 100 * (m["F"] / m["Λ(B)"] - 1), "F_raw против B": 100 * (m["F_raw"] / m["B"] - 1)}


def rfit_table(u: dict) -> pd.DataFrame:
    """По виду прохода: месяцев, активных (пул ≥ 252 дат), доля активных с θ = 0 (`point = null`), побед деревьев (`won`), медианный уровень ⟨ln A⟩ на dev."""
    out = []
    for k, d in u["rfit"].items():
        a = d[d["active"].astype(bool)]
        out.append(dict(run=k, months=len(d), active=len(a), theta0_share=float((a["point"] == "null").mean()) if len(a) else float("nan"),
                        mean_won=float(a["won"].mean()) if len(a) else float("nan"), level_dev_mean=float(a["level_dev"].mean()) if len(a) else float("nan")))
    return pd.DataFrame(out)


def md(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False)


def md_ctl(u: dict) -> str:
    out = []
    for r in u["rows"]:
        c = "; ".join(f"{k}: М17 {v['m17']:.4f}, p {v['p']:.3f}, {'не хуже и p < 0,10' if v['ok'] else 'не выполнено'}" for k, v in r["ctl"].items())
        out.append(f"- {r['name']} ({'ступень' if r['role'] == 'step' else 'контроль'}): к F⁰ {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.3f}" + (f"; контроли — {c}" if c else "")
                   + (f"; контроль совпал со ступенью {r['ctl_identical']}" if r["ctl_identical"] else "") + ("; прошла R1" if r["pass"] else f"; не прошла: {r['reason']}"))
    return "\n".join(out)
