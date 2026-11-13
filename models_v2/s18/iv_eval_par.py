"""S-IV-EVAL (`S_IV_SPEC.md`, разд. 7.5, 7.6): параметры, guard, min u, выбор λ по месяцам, связь Δ по месяцам с π. Читает СОХРАНЁННЫЕ ряды `IV/*.parquet` (формат `iv_walk.walk`: d, t_plus, lnr, u_min, guard, active, lam, w_*, G_*, a, theta_1…theta_K, n_train, refit); ничего не обучает и не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Параметры — без интерпретации (разд. 6 (б)).
Публичное API:
- `DAYCOLS` — колонки по дням (не месяца); `months(df)`: первая строка каждого месяца переоценки среди активных дней.
- `params(frames, ls, d, pi, act) -> long(variant, kind, item, key, value)`: месяцы (активных, θ = 0, доля θ ≠ 0), число месяцев по λ*, a и θ (квантили месяцев θ ≠ 0), guard (дни), min u, n_train; для S-IV — связь Δ(S-IV − S-RCK) по месяцам с π (Пирсон по календарным месяцам активного окна).
- `sel(frames) -> DataFrame`: по месяцам: variant + все колонки месяца кроме дневных.
- `diag(frames) -> dict`: строки «показ» DEC: доля месяцев с θ ≠ 0 (S-IV), распределение λ* (S-IV), дни guard, min u."""
from __future__ import annotations

import numpy as np
import pandas as pd

VARS = ("S-IV", "S-IVC", "S-IVL", "S-IVP", "S-IVF")
DAYCOLS = ("d", "t_plus", "lnr", "u_min", "guard")
QS = (0.05, 0.5, 0.95)


def months(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["active"].astype(bool)].groupby("refit", sort=True).first().reset_index()


def _row(v, kind, item, key, value) -> dict:
    return dict(variant=v, kind=kind, item=item, key=key, value=value)


def _thetas(m: pd.DataFrame) -> list:
    return [c for c in m.columns if c.startswith("theta_")]


def _corr_pi(ls: dict, d, pi, act) -> float:
    per = pd.DatetimeIndex(d).to_period("M")
    df = pd.DataFrame(dict(m=per[act], x=(ls["S-IV"] - ls["S-RCK"])[act], p=np.asarray(pi)[act])).groupby("m").mean()
    return float(np.corrcoef(df["x"], df["p"])[0, 1]) if len(df) > 2 else float("nan")


def params(frames: dict, ls: dict, d, pi, act) -> pd.DataFrame:
    out = []
    for v in VARS:
        df = frames[v]
        m = months(df)
        lam = m["lam"].fillna(0.0)
        nz = m[lam > 0]
        out += [_row(v, "months", "active", "", len(m)), _row(v, "months", "theta_zero", "", int((lam == 0.0).sum())), _row(v, "months", "share_theta_nonzero", "", len(nz) / len(m) if len(m) else float("nan"))]
        out += [_row(v, "lam", "%g" % x, "", int((lam == x).sum())) for x in sorted(lam.unique())]
        g, ac = df["guard"].astype(float), df["active"].astype(bool)
        out += [_row(v, "guard", "days", "", int(g[ac].sum())), _row(v, "u", "min_u", "", float(df.loc[ac, "u_min"].min())), _row(v, "n_train", "median", "", float(np.median(m["n_train"])))]
        if len(nz):
            for c in ["a"] + _thetas(m):
                out += [_row(v, "param_q", c, "q%02d" % round(100 * q), float(np.quantile(nz[c], q))) for q in QS]
    out.append(_row("S-IV", "corr", "month_delta_vs_pi", "", _corr_pi(ls, d, pi, act)))
    return pd.DataFrame(out)


def sel(frames: dict) -> pd.DataFrame:
    out = []
    for v in VARS:
        t = months(frames[v])
        t.insert(0, "variant", v)
        out.append(t.drop(columns=[c for c in DAYCOLS if c in t.columns]))
    return pd.concat(out, ignore_index=True)


def diag(frames: dict) -> dict:
    df = frames["S-IV"]
    m = months(df)
    lam, ac = m["lam"].fillna(0.0), df["active"].astype(bool)
    return {"доля месяцев с θ ≠ 0 (S-IV)": float((lam > 0).mean()), "распределение λ* (S-IV), месяцев": "; ".join("%g: %d" % (x, int((lam == x).sum())) for x in sorted(lam.unique())),
            "guard, дней (S-IV)": int(df["guard"].astype(float)[ac].sum()), "min u (S-IV)": float(df.loc[ac, "u_min"].min())}
