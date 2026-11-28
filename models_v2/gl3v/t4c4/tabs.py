"""Р4-T4C4b: таблицы отчётов цикла 4 (шкала О) — М17 рядов по окну, по годам и бумагам, без 2022, сравнения F с тремя моделями (DM Ньюи–Уэст и бутстрап по (45)) и N программы.

Только чтение сохранённых рядов; единое определение М17 — `common.m17`, DM и бутстрап — `stat.core`, `stat.boot` (не дублируются). Холм и статусы — `stat.family` (в `frep.py`, семейство из 9 сравнений).
Сравнение «F против модели b»: пара на тех же ключах, a = F, b = модель; тот же ряд (побитно) — вырожденная пара, p = 1 (F ≡ B0 = эта модель, «резерв» по (47)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, reestr
from models_v2.gl3v.common.m17_table import TOL_EQ, WINDOWS
from models_v2.gl3v.stat import boot, core
from models_v2.gl3v.t4 import c1_data as D
from models_v2.gl3v.t4c4 import reg

GOAL, MODELS = {1: 0.300, 5: 0.600, 22: 0.700}, ["H", "X", "L"]


def model_name(h: int, role: str) -> str:
    """Название модели роли на горизонте: H — HAR-C на h5, HAR-J на h1 и h22 (каналы цикла 4)."""
    return {"H": "HAR-C" if h == 5 else "HAR-J", "X": "XGBoost", "L": "LightGBM"}[role]


def tables(key: pd.DataFrame, ser: dict, window: str) -> dict:
    """М17 и D1 рядов `ser` (ln прогнозов на строках `key` = date, ticker, y) на окне; без 2022; по годам и бумагам; L — таблица потерь."""
    years = WINDOWS[window]
    L = evalq.align({k: D.series(key, v) for k, v in ser.items()})
    names = list(ser)
    T, T22 = M17.per_ticker(L, names, years), M17.per_ticker(L, names, [y for y in years if y != 2022])
    yr, _ = M17.m17_by_year(L, names, years)
    return dict(L=L, m17=M17.m17(T), m17_no2022=M17.m17(T22), d1=evalq.d1(L, names, years), years=yr[names].reset_index().rename(columns={"index": "year"}),
                tick=T[names].reset_index(), T=T, yr=yr, window=window, n=len(key))


def pair_table(L: pd.DataFrame, a: str, b: str, years) -> pd.DataFrame:
    """Таблица потерь пары в формате `stat.core` (date, ticker, rv, year, a, b) на годах окна."""
    out = L[["date", "ticker", "rv", "year"]].assign(a=L[a].to_numpy(float), b=L[b].to_numpy(float))
    return out[out["year"].isin(list(years))].reset_index(drop=True)


def compare(t: dict, h: int, a: str = "F", bases: list = MODELS, with_boot: bool = True) -> pd.DataFrame:
    """F против каждой модели: преимущество М17 %, бумаги и годы лучше, DM (HLN, одностор.) и p бутстрапа (B = 9999, seed 2811, блок max(22, 2h))."""
    L, years, m, rows = t["L"], WINDOWS[t["window"]], t["m17"], []
    top = min(MODELS, key=lambda k: m[k])
    for b in bases:
        same = bool(np.array_equal(L[a].to_numpy(), L[b].to_numpy()))
        d = t["T"][b] - t["T"][a]
        r = dict(base=b, strongest=b == top, same_series=same, m17_F=float(m[a]), m17_base=float(m[b]), adv_pct=100 * (1 - m[a] / m[b]), n_better=int((d > TOL_EQ).sum()),
                 n_worse=int((d < -TOL_EQ).sum()), years_better=int((t["yr"][a] < t["yr"][b]).sum()), n_years=len(years), T=int(L["date"].nunique()), dm_hln=0.0, p_nw=1.0, p_boot=1.0)
        if not same:
            P = pair_table(L, a, b, years)
            dm = core.dm_from_d(core.d_series(P).to_numpy(), h)
            r.update(dm_hln=dm["dm_hln"], p_nw=dm["p1"], p_boot=boot.boot_m17(P, h)["p_boot"] if with_boot else float("nan"))
        rows.append(r)
    return pd.DataFrame(rows)


def n_registered(h_ids: list | None = None) -> int:
    """N программы на день регистрации цикла 4: пары (id, h) реестра до последней строки `T4C4*` включительно (не живой реестр, класс № 178/215)."""
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    own = {i for h in reg.HS for i in reg.ids(h)} | set(reg.k_ids())
    last = max(i for i, r in enumerate(rows) if r["id"] in own)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def md(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False) if len(d) else "—"


def main_table(t: dict, h: int, names: list) -> pd.DataFrame:
    """Строка на ряд: М17, без 2022, D1, против цели (шкала О), против B0, против сильнейшей из трёх моделей."""
    m, top = t["m17"], min(MODELS, key=lambda k: t["m17"][k])
    return pd.DataFrame([dict(series=n, m17=m[n], m17_no2022=t["m17_no2022"][n], d1=t["d1"][n], vs_goal_pct=100 * (m[n] / GOAL[h] - 1), vs_B0_pct=100 * (m[n] / m["B0"] - 1),
                              vs_strongest_pct=100 * (m[n] / m[top] - 1), strongest=top) for n in names])
