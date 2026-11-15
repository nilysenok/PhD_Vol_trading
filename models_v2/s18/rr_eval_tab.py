"""S-RR-EVAL (`S_RR_SPEC.md` разд. 5.1–5.4): таблицы сравнения и статистики — чистые функции по массивам; ничего не пишут. Обвязка — `a_eval_stat`, `a_eval_spa`, `a_eval_tab._row`, `ac_eval_tab.verdict` без правок.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE окна = среднее дневных потерь на общих датах D_M, без обрезки (не среднее годовых, № 160). Оценка — ВСЕГДА по обычной RV (`inp["rv"]`), не по цели обучения (М2).
Публичное API:
- `RRK`, `RRD`, `HYP` (H-RR1…H-RR4 -> (ряд, база)), `ROWS` — 10 строк семейства Холма (S-RRK против 9 баз + S-RRD против S-RCD), `SPA_BLOCKS` (а–в: S-RRK к S-RRKl, S-RRKp, S-RCK; г: S-RRD к S-RCD), `LABEL`.
- `losses`; `table(rv, tp, F, ls)`: QLIKE 11 рядов + 2 слоя X1_R, даты, n, Δ к 9 базам (с 90 % интервалами); `spa_blocks`, `spa_table`; `stats(rv, tp, ls, spa, N, N_wide, act)`: main (10 строк, Холм m = 10 / N / N_wide), window (h1, h2), active, reference.
- `better(st, h, b)`: Δ < 0, p Холма N < 0,05 и p SPA своей строки < 0,05. `power_table`, `mcs`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_spa as SP
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import ac_eval_tab as ACT
from models_v2.s18 import rr_eval_cfg as C

RRK, RRD = "S-RRK", "S-RRD"
HYP = {"H-RR1": (RRK, "S-RRKl"), "H-RR2": (RRK, "S-RRKp"), "H-RR3": (RRK, "S-RCK"), "H-RR4": (RRD, "S-RCD")}
ROWS = tuple((RRK, b) for b in C.FAM) + (HYP["H-RR4"],)
SPA_BLOCKS = {"a": ("S-RRKl", (RRK,)), "b": ("S-RRKp", (RRK,)), "c": ("S-RCK", (RRK,)), "d": ("S-RCD", (RRD,))}
SPA_OF = {v: k for k, v in zip("abcd", HYP.values())}
LABEL = {v: k for k, v in HYP.items()}
REF = (("S-RRKl", "S-RCK"), ("S-RRKp", "S-RCK"))
PCOLS = ("p_spa_c", "p_spa_block", "p_stepm", "spa_t", "p_holm_m", "p_holm_N", "p_holm_Nwide")
TABLE_ORDER = C.SHOWN + C.LAYERS
losses = AT.losses
verdict = ACT.verdict


def table(rv, tp, F: dict, ls: dict) -> pd.DataFrame:
    tp, rows, idx = pd.DatetimeIndex(tp), [], S.idx_for(len(tp))
    q = {k: float(ls[k].mean()) for k in F}
    for k in TABLE_ORDER:
        r = dict(role="main" if k in C.SHOWN else "layer X1_R", series=k, n=len(tp), first_tplus=str(tp.min().date()), last_tplus=str(tp.max().date()), qlike=q[k])
        for b in C.FAM:
            ci = S.boot_ci(ls[k], ls[b], idx) if k != b else dict(delta_pct=0.0, lo90=np.nan, hi90=np.nan)
            r["d_%s_pct" % b], r["lo90_%s" % b], r["hi90_%s" % b] = 100.0 * (q[k] - q[b]) / q[b], ci["lo90"], ci["hi90"]
        rows.append(r)
    return pd.DataFrame(rows)


def spa_blocks(ls: dict) -> dict:
    idx = S.idx_for(len(next(iter(ls.values()))))
    return {k: SP.spa_stepm(ls[b], np.column_stack([ls[c] for c in cs]), idx) for k, (b, cs) in SPA_BLOCKS.items()}


def spa_table(spa: dict) -> pd.DataFrame:
    rows = []
    for k, (b, cs) in SPA_BLOCKS.items():
        r = spa[k]
        rows.append(dict(kind="family", block=k, benchmark=b, candidates="|".join(cs), T=r["T"], p_l=r["p_l"], p_c=r["p_c"], p_u=r["p_u"], B=S.B, mean_block=S.MEAN_BLOCK, note="основной p SPA — p_c (Hansen consistent); бенчмарк = база"))
        rows += [dict(kind="candidate", block=k, benchmark=b, candidates=c, t_stat=float(r["t"][i]), dbar=float(r["dbar"][i]), omega=float(r["omega"][i]), p_stepm=float(r["p_step"][i]), stepm_reject=bool(r["reject"][i])) for i, c in enumerate(cs)]
    return pd.DataFrame(rows)


def _fam_rows(tp, ls, spa) -> list:
    y, allm, rows, idx = tp.year.to_numpy(), np.ones(len(tp), bool), [], S.idx_for(len(tp))
    for h, b in ROWS:
        r = AT._row("main", "M", "%s|%s" % (h, b), h, b, ls, tp, allm)
        k = SPA_OF.get((h, b))
        s = spa[k] if k else SP.spa_stepm(ls[b], ls[h][:, None], idx)
        r.update(p_spa_c=s["p_c"], p_spa_block=k or "одиночный", p_stepm=float(s["p_step"][0]), spa_t=float(s["t"][0]), label=LABEL.get((h, b), "справочная база"))
        rows.append(r)
        rows += [AT._row("window", w, "%s|%s" % (h, b), h, b, ls, tp, m) for w, m in (("h1_2018-2021", y <= 2021), ("h2_2022-2026", y >= 2022))]
    return rows


def stats(rv, tp, ls, spa, N: int, N_wide: int, act) -> pd.DataFrame:
    tp, act = pd.DatetimeIndex(tp), np.asarray(act, bool)
    allm = np.ones(len(tp), bool)
    rows = _fam_rows(tp, ls, spa) + [AT._row("active", "d>=" + C.ACTIVE_FROM, "%s|%s" % (h, b), h, b, ls, tp, act) for h, b in ROWS]
    t = pd.DataFrame(rows + [AT._row("reference", "M", "%s|%s" % (h, b), h, b, ls, tp, allm) for h, b in REF])
    for k in PCOLS + ("label",):
        t[k] = t[k] if k in t else np.nan
    m = (t["kind"] == "main").to_numpy()
    p = t.loc[m, "p_dm"].to_numpy()
    t.loc[m, "p_holm_m"], t.loc[m, "p_holm_N"], t.loc[m, "p_holm_Nwide"] = S.holm_n(p, C.M_FAMILY), S.holm_n(p, N), S.holm_n(p, N_wide)
    t["m_family"] = np.where(m, C.M_FAMILY, np.nan)
    t["n_holm"], t["n_holm_wide"], t["B"] = N, N_wide, S.B
    note = {"reference": "справочно, критериев не получает; p сырой", "window": "справочно (половина периода)", "active": "справочно (общее активное окно)"}
    t["verdict"] = [verdict(d, ph, ps, b) if k == "main" else note[k] for d, ph, ps, b, k in zip(t["delta_pct"], t["p_holm_N"], t["p_spa_c"], t["base"], t["kind"])]
    return t


def _r(st: pd.DataFrame, h: str, b: str):
    return st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (h, b))].iloc[0]


def better(st: pd.DataFrame, h: str, b: str) -> bool:
    r = _r(st, h, b)
    return bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and r["p_spa_c"] < S.ALPHA)


def power_table(tp, ls: dict) -> pd.DataFrame:
    y, rows = pd.DatetimeIndex(tp).year.to_numpy(), []
    for h, b in tuple(HYP.values()) + (("S-RRKl", "S-RCK"),):
        for w, m in (("D_M", np.ones(len(y), bool)), ("без 2022", y != 2022)):
            lag = S.nw_lag(int(m.sum()))
            rows.append(dict(series=h, base=b, window=w, n=int(m.sum()), lag=lag, status="разработочный результат (оценка мощности)", **S.power(ls[h][m] - ls[b][m], float(ls[b][m].mean()), lag)))
    return pd.DataFrame(rows)


def mcs(rv, F: dict) -> pd.DataFrame:
    return S.mcs(rv, {k: F[k] for k in C.SHOWN})
