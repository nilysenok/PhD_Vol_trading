"""T1 цикл 12: таблицы dev — вложение, ряды A1 / A2 с калибровкой по (24)/(37) на собственном ряде, контроли, правило, коэффициент возврата (карточка, разд. 3–6). Чистые функции от панели и кадров."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c8.c8_tables import _tabs
from models_v2.gl3v.t1c10 import c10_simp as P10, c10_spec as S10

from . import crit12 as R, eng as E, ret0, spec as S


def _gap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if len(a) != len(b) or not (a[["date", "ticker"]].to_numpy() == b[["date", "ticker"]].to_numpy()).all():
        return float("inf")
    return float(np.abs(np.log(a["f"].to_numpy()) - np.log(b["f"].to_numpy())).max())


def nest_checks(p: pd.DataFrame, scope: str) -> dict:
    """Вложение: J1b движка листа = сохранённый ряд `T1c10.J1b.KL0` (КЛ0) побитно; A1 при ln ŷ5 ≡ 0 = J1b побитно."""
    base = E.j1b(p, scope)
    saved = pd.read_parquet(S10.series_path("J1b", "KL0", scope, S.H22))
    saved["date"] = pd.to_datetime(saved["date"])
    return {"J1b_vs_saved": _gap(base, saved.reset_index(drop=True)), "A1_g0_vs_J1b": _gap(E.series(p, "A1", scope, zero_g5=True), base)}


def aligned_ln(frame: pd.DataFrame, key: pd.DataFrame) -> np.ndarray:
    return np.log(key[["date", "ticker"]].merge(frame[["date", "ticker", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")["f"].to_numpy(float))


def return_rows(frames: dict, key: pd.DataFrame) -> list:
    """Коэффициент возврата рядов `frames` ({имя: кадр}) на ключе `key` (dev): `ret0.rows_for`."""
    return ret0.rows_for({n: aligned_ln(f, key) for n, f in frames.items()}, key)


def step_b_runs(d0: pd.DataFrame) -> tuple:
    """Правило ступени (б): считается, только если коэффициент возврата J1b ниже факта больше чем на `FACT_COEF_GAP`. Возвращает (считается, коэффициент J1b, факт)."""
    c = float(d0.loc[d0["series"] == "HAR-J J1b КЛ0", "return_coef"].iloc[0])
    fact = float(d0.loc[d0["series"] == "факт ln y22", "return_coef"].iloc[0])
    return bool(fact - c > S.FACT_COEF_GAP), c, fact


def select22(p: pd.DataFrame, base: pd.DataFrame) -> tuple:
    """(таблицы, ряды КЛ0, итоговые ряды, выбранные КЛ, результаты пар реестра). Варианты — КЛ по (24)/(37) на собственном ряде (только dev), правило и контроли против J1b."""
    kl0, fin, krows, picks, res = {}, {}, [], {}, {}
    for v in S.VARIANTS:
        s = E.series(p, v, "dev")
        E.assert_dev(s)
        pick, rows, sel = P10.pick_kl(s, S.H22, S.KLS)
        kl0[v], fin[v], picks[v] = s, sel, pick
        krows += [{"cand": v} | {k: x for k, x in r.items() if k != "window"} for r in rows]
        res |= {f"{S.PFX}{v}.KL0": rows[0]["M17_KL0"]} | {f"{S.PFX}{v}.{r['variant']}": r["M17"] for r in rows}
    alts = dict(fin) | R.controls(base, fin)
    rows, yrs, tick = _tabs(base, alts, "dev")
    dr = R.draws(int(p["date"].nunique()), base, fin)
    rows = R.decide_rows(rows, dr)
    for r in rows:
        r["selected_kl"] = picks.get(r["variant"], "")
    res |= {S.PFX + r["variant"]: r["M17"] for r in rows if r["variant"] in ("CL",) + tuple(f"CM-{v}" for v in S.VARIANTS)}
    res |= {f"{S.PFX}CU-{n}": float(g["M17"].mean()) for n, g in dr.groupby("variant")}
    coef = pd.DataFrame([{"variant": v} | c for v, s in kl0.items() for c in s.attrs["coef"]])
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs), "dev_tick.csv": pd.DataFrame(tick), "dev_coef.csv": coef, "dev_kl.csv": pd.DataFrame(krows)}
    return T, kl0, fin, picks, res
