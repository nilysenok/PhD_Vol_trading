"""S-AC-EVAL (`S_AC_SPEC.md` разд. 8.2–8.3; `S_AC_SPEC_ADD.md` разд. 4): таблицы сравнения и статистики — чистые функции по массивам; ничего не пишут. Обвязка — `a_eval_stat`, `a_eval_spa`, `a_eval_tab._row` без правок.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на изученной истории, не независимое подтверждение. QLIKE окна = среднее дневных потерь на общих датах D_M, без обрезки (не среднее годовых, № 160).
Публичное API:
- `AC`, `HYP` (H-AC1, H-AC2, H-AC4 → базы S-ACT, S-ACP, S-RCK), `SPA_BLOCKS` — (а) S-ACT, (б) S-ACP, (в) S-RCK, `SPA_OF`, `ROWS` — 13 строк семейства Холма (S-AC против 10 баз, I, (i) S-ACT к S-RCK, (iii-о) S-ACO к S-RCK), `LABEL`.
- `need_spa(series, base)`: «подтверждено» требует p SPA своей строки у H-AC1, H-AC2, H-AC4 и справочных баз; для (i), (ii), (iii-о) и I — только p Холма (ADD разд. 4, 8.2).
- `losses`, `table(rv, tp, F, ls)`: QLIKE 11 рядов + 2 слоя X1_R + DX-LVL (диагностика), даты, n, Δ к 10 базам (с 90 % интервалами).
- `spa_blocks(ls)`, `spa_table(spa)`; `i_loss(ls)` = ℓ_ACT + ℓ_ACO − ℓ_RCK (база взаимодействия I); строка I — в % Q(S-ACT) (соглашение AL), ряд d_t = ℓ_AC − ℓ_ACT − ℓ_ACO + ℓ_RCK.
- `stats(rv, tp, ls, spa, N, N_wide, act)`: main (13 строк, Холм m = 13 / N / N_wide), window (h1, h2), active, reference.
- `verdict(delta, p_holm, p_spa, base)`: формулировки разд. 8.3; p_spa = None — только Холм. `power_table`, `mcs`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_spa as SP
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import ac_eval_cfg as C

AC, I = "S-AC", "I"
HYP = {"H-AC1": "S-ACT", "H-AC2": "S-ACP", "H-AC4": "S-RCK"}
SPA_BLOCKS = {"a": ("S-ACT", (AC,)), "b": ("S-ACP", (AC,)), "c": ("S-RCK", (AC,))}
SPA_OF = {"S-ACT": "a", "S-ACP": "b", "S-RCK": "c"}
ROWS = tuple((AC, b) for b in C.FAM) + ((AC, I), ("S-ACT", "S-RCK"), ("S-ACO", "S-RCK"))
LABEL = {(AC, "S-ACT"): "H-AC1 = (iii-н)", (AC, "S-ACP"): "H-AC2", (AC, I): "H-AC3", (AC, "S-RCK"): "H-AC4", (AC, "S-ACO"): "(ii)", ("S-ACT", "S-RCK"): "(i)", ("S-ACO", "S-RCK"): "(iii-о)"}
HOLM_ONLY = {(AC, "S-ACO"), (AC, I), ("S-ACT", "S-RCK"), ("S-ACO", "S-RCK")}
REF = (("S-ACP", "S-RCK"), (AC, C.LVL))
PCOLS = ("p_spa_c", "p_spa_block", "p_stepm", "spa_t", "p_holm_m", "p_holm_N", "p_holm_Nwide")
TABLE_ORDER = C.SHOWN + C.LAYERS + (C.LVL,)
losses = AT.losses


def need_spa(series: str, base: str) -> bool:
    return (series, base) not in HOLM_ONLY


def verdict(delta: float, p_holm: float, p_spa, base: str) -> str:
    if not delta < 0:
        return "численно не лучше %s; не подтверждено" % base
    if p_holm < S.ALPHA and (p_spa is None or p_spa < S.ALPHA):
        return "лучше %s; подтверждено (p Холма N < 0,05%s)" % (base, "" if p_spa is None else " и p SPA < 0,05")
    return "численно лучше %s; не подтверждено (p Холма N ≥ 0,05%s)" % (base, "" if p_spa is None else " или p SPA ≥ 0,05")


def table(rv, tp, F: dict, ls: dict) -> pd.DataFrame:
    tp, rows, idx = pd.DatetimeIndex(tp), [], S.idx_for(len(tp))
    q = {k: float(ls[k].mean()) for k in F}
    for k in TABLE_ORDER:
        role = "main" if k in C.SHOWN else "layer X1_R" if k in C.LAYERS else "diagnostic DX-LVL (не прогноз)"
        r = dict(role=role, series=k, n=len(tp), first_tplus=str(tp.min().date()), last_tplus=str(tp.max().date()), qlike=q[k])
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


def i_loss(ls: dict) -> np.ndarray:
    return ls["S-ACT"] + ls["S-ACO"] - ls["S-RCK"]


def _pair(ls, tp, m, h, b, kind, win) -> dict:
    """Строка по паре (ряд, база); база I — составной ряд ℓ_ACT + ℓ_ACO − ℓ_RCK, проценты — от Q(S-ACT)."""
    if b != I:
        return AT._row(kind, win, "%s|%s" % (h, b), h, b, ls, tp, m)
    q = dict(ls, **{"I-base": i_loss(ls)})
    r = AT._row(kind, win, "%s|%s" % (h, I), h, "I-base", q, tp, m)
    k = float(q["I-base"][m].mean() / ls["S-ACT"][m].mean())
    r.update(base=I, qlike_b=float(ls["S-ACT"][m].mean()), delta_pct=r["delta_pct"] * k, lo90=r["lo90"] * k, hi90=r["hi90"] * k)
    return r


def _fam_rows(tp, ls, spa) -> list:
    y, allm, rows, idx = tp.year.to_numpy(), np.ones(len(tp), bool), [], S.idx_for(len(tp))
    for h, b in ROWS:
        r = _pair(ls, tp, allm, h, b, "main", "M")
        k = SPA_OF.get(b) if h == AC else None
        s = spa[k] if k else SP.spa_stepm(ls[b] if b != I else i_loss(ls), ls[h][:, None], idx)
        r.update(p_spa_c=s["p_c"], p_spa_block=k or "одиночный", p_stepm=float(s["p_step"][0]), spa_t=float(s["t"][0]), label=LABEL.get((h, b), "справочная база"), need_spa=need_spa(h, b))
        rows.append(r)
        rows += [_pair(ls, tp, m, h, b, "window", w) for w, m in (("h1_2018-2021", y <= 2021), ("h2_2022-2026", y >= 2022))]
    return rows


def stats(rv, tp, ls, spa, N: int, N_wide: int, act) -> pd.DataFrame:
    tp, allm = pd.DatetimeIndex(tp), np.ones(len(pd.DatetimeIndex(tp)), bool)
    act = np.asarray(act, bool)
    rows = _fam_rows(tp, ls, spa) + [_pair(ls, tp, act, h, b, "active", "d>=" + C.ACTIVE_FROM) for h, b in ROWS]
    t = pd.DataFrame(rows + [_pair(ls, tp, allm, h, b, "reference", "M") for h, b in REF])
    for k in PCOLS + ("label",):
        t[k] = t[k] if k in t else np.nan
    m = (t["kind"] == "main").to_numpy()
    p = t.loc[m, "p_dm"].to_numpy()
    t.loc[m, "p_holm_m"], t.loc[m, "p_holm_N"], t.loc[m, "p_holm_Nwide"] = S.holm_n(p, C.M_FAMILY), S.holm_n(p, N), S.holm_n(p, N_wide)
    t["m_family"] = np.where(m, C.M_FAMILY, np.nan)
    t["n_holm"], t["n_holm_wide"], t["B"] = N, N_wide, S.B
    note = {"reference": "справочно, критериев не получает; p сырой", "window": "справочно (половина периода)", "active": "справочно (общее активное окно)"}
    sp = [None if not bool(n) else s for n, s in zip(t["need_spa"].fillna(True), t["p_spa_c"])]
    t["verdict"] = [verdict(d, ph, ps, b) if k == "main" else note[k] for d, ph, ps, b, k in zip(t["delta_pct"], t["p_holm_N"], sp, t["base"], t["kind"])]
    return t


def power_table(tp, ls: dict) -> pd.DataFrame:
    y, rows = pd.DatetimeIndex(tp).year.to_numpy(), []
    for h, b in ((AC, "S-ACT"), (AC, "S-ACP"), (AC, "S-RCK"), (AC, "S-ACO"), ("S-ACT", "S-RCK"), ("S-ACO", "S-RCK"), (AC, C.LVL)):
        for w, m in (("D_M", np.ones(len(y), bool)), ("без 2022", y != 2022)):
            lag = S.nw_lag(int(m.sum()))
            rows.append(dict(series=h, base=b, window=w, n=int(m.sum()), lag=lag, status="разработочный результат", **S.power(ls[h][m] - ls[b][m], float(ls[b][m].mean()), lag)))
    return pd.DataFrame(rows)


def mcs(rv, F: dict) -> pd.DataFrame:
    return S.mcs(rv, {k: F[k] for k in C.SHOWN})
