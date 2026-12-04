"""HARJ-H1: выходы — `STUPENI.csv`, `RAZLOZHENIE.csv`, `GODA.csv`, `REPL.csv` (из рядов и записанных состояний DEV.json / WALK.json). Все числа — пересчёт из рядов функциями `metr`; `check` пересобирает таблицы и сверяет с файлами, ничего не пишет."""
from __future__ import annotations

import pandas as pd

from . import ctl, metr, spec as S

CHAIN = (("exact", "1v", "нет: fe → пул, k 1 → 2, 5 скачков → 1 (обратно ступеням 3, 5, 6)", True), ("1a", "1b", "да: форма λ = 1 → ½", False), ("1b", "1v", "да: форма λ = ½ → 0", False),
         ("1v", "2", "да: + σ̂²/2", True), ("2", "3", "да: α → α_i", True), ("3", "4", "да: σ̂²/2 → КЛ1", True), ("4", "5", "да: k = 2 → 1", True),
         ("5", "6", "да: 1 столбец скачков → 5", True), ("6", "K1E1", "нет: 5 изменений (K1E1 — общий наклон w + m, σ̂²/2, пул, k = 2)", True),
         ("K1E1", "R9", "да: k = 2 → 9 (не допускается)", True))
SRC = {"exact": "T1-FULL-FINAL без КЛ", "K1E1": "T1S5.h1.Z.K1E1.KL0", "R9": "UPR11.HJ1.R9", "6": "T1-FULL-FINAL + КЛ1"}


def frame_of(n: str, window: str) -> pd.DataFrame:
    """Кадр ступени: свой ряд (файл `LS.h1.<n>.<окно>`) или готовый ряд проекта."""
    if n in ("1a", "1b", "3", "4", "5", "1v", "2") and S.series_path(n, window).exists():
        return metr.clip(pd.read_parquet(S.series_path(n, window)), window)
    return ctl.saved(n, window)


def stupeni(dev: dict, walk: dict, window_q: dict) -> pd.DataFrame:
    """Таблица ступеней. dev — DEV.json, walk — WALK.json, window_q = {"dev": {n: q}, "full": {n: q}} пересчитанные из рядов."""
    rows, chosen = [], walk.get("chosen")
    for s in S.STEPS:
        qf, qd = window_q["full"][s.n], window_q["dev"][s.n]
        lo, hi = S.CORRIDOR
        rows.append({"n": s.n, "name": s.name, "id": s.id, "formula": s.formula, "params": s.param, "estimates_dev": s.estimates[0], "estimates_full": s.estimates[1], "k": s.k,
                     "calibration": s.kal, "admitted": dev["steps"][s.n]["admission"]["admitted"], "m17_dev": qd, "m17_full": qf, "reserve_pct": 100.0 * (S.GOAL - qf) / S.GOAL,
                     "in_corridor": bool(lo <= qf <= hi), "chosen": s.n == chosen, "full_role": walk["role"][s.n], "expectation": s.ozhid, "hit_expectation": S.expectation_hit(s, qf),
                     "source": "расчёт этого кода" if s.mine else ("готовый ряд проекта; контроль воспроизведения кодом" if s.n in ("1v", "2") else "готовый ряд проекта (не пересчитывался)")})
    return pd.DataFrame(rows)


def razlozhenie(window: str) -> pd.DataFrame:
    """Вклад каждого шага на общих строках (пересечение ключей всех рядов окна). Δ — после − до; Δ % — от «до»; доля — от Δ всего пути exact → R9; сумма шагов цепи сверяется с Δ пути."""
    names = ["exact", "1a", "1b", "1v", "2", "3", "4", "5", "6", "K1E1", "R9"]
    fr = metr.common_keys({n: frame_of(n, window) for n in names})
    q = {n: metr.m17_of(fr[n], window) for n in names}
    total = q["R9"] - q["exact"]
    rows = []
    for a, b, one, in_chain in CHAIN:
        d = metr.path_delta(q[a], q[b], total)
        rows.append({"h": S.H, "window": window + (" (справочно)" if window == "full" else ""), "transition": f"{a} → {b}", "one_change": one, "before": q[a], "after": q[b], "delta": d["delta"],
                     "delta_pct": d["delta_pct"], "share_of_path_pct": d["share_pct"] if in_chain else float("nan"), "in_chain": in_chain, "rows": len(fr["exact"]),
                     "source": f"{SRC.get(a, 'LS ' + a)} → {SRC.get(b, 'LS ' + b)}"})
    out = pd.DataFrame(rows)
    chain_sum = float(out.loc[out["in_chain"], "delta"].sum())
    out["chain_sum_minus_path"] = chain_sum - total
    return out


def goda(chosen: str) -> pd.DataFrame:
    """QLIKE по годам для выбранной и точной версии в двух усреднениях (full, 2017–2025) + итоги и 2019."""
    rows = []
    for n in dict.fromkeys([chosen, "6"]):
        t = metr.by_year_tables(frame_of(n, "full"), "full")
        for y in S.FULL_YEARS:
            rows.append({"version": S.BY_N[n].name, "averaging": "по бумагам (М17 года)", "year": y, "value": float(t["M17_year"].loc[y]), "n_tickers": int(t["n_tickers"].loc[y])})
            rows.append({"version": S.BY_N[n].name, "averaging": "по годам (таблица 3.2: пул строк года)", "year": y, "value": float(t["pooled_year"].loc[y]), "n_tickers": 17})
        for lab, v in (("по бумагам: итог М17 full (проект)", t["M17_window"]), ("по бумагам: среднее девяти годовых М17 (справочно)", t["M17_mean_of_years"]),
                       ("по годам: итог D1 (среднее девяти годовых)", t["D1"])):
            rows.append({"version": S.BY_N[n].name, "averaging": lab, "year": 0, "value": float(v), "n_tickers": 17})
    return pd.DataFrame(rows)


def repl_table() -> pd.DataFrame:
    """Доля заменённых прогнозов фильтром 1а/1б по году и бумаге (окна dev и full)."""
    rows = []
    for n in ("1a", "1b"):
        for w in ("dev", "full"):
            d = metr.clip(pd.read_parquet(S.series_path(n, w)), w)
            g = d.assign(year=d["date"].dt.year).groupby(["year", "ticker"])["repl"].agg(["sum", "size"]).reset_index()
            for r in g.itertuples():
                rows.append({"step": S.BY_N[n].name, "window": w, "year": r.year, "ticker": r.ticker, "n_replaced": int(r.sum), "n_forecasts": int(r.size)})
    return pd.DataFrame(rows)
