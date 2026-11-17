"""W9-DX (Ж-289 п. 3): таблицы 1 (годы, вклад 24.02.2022), 2 (нормировка по месяцам), 4 (обрезка) и общие функции PIT-групп. Чистые функции по массивам: ничего не пишут, ничего не обучают.
Статус: DEVELOPMENT / разведка, после аудита W9. Δ = 100·(Q_h − Q_b)/Q_b, минус — W9-U1n лучше; вклад c = 100·Σ(l_h − l_b)/(n·Q_b). Срезы — разведка после просмотра ошибок, не правило переключения.
PIT-группы: `pit_group` берёт квантили только по значениям x_s, s ≤ t (расширяющееся окно); `retro_group` — по всей выборке (только в отдельных колонках «ретроспективно»)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s16 import x1_w5_eval_t as T5
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import a_eval_yr as AY

U, U1, S2, RCK = "W9-U1n", "W8-U1", "W8-S2n", "S-RCK"
BASES = (U1, S2, RCK, "K2", "K3")
DAY = pd.Timestamp("2022-02-24")
NOTE = "разведка после просмотра ошибок; не правило переключения"
MINH_D, MINH_M, TOL = 60, 12, 1e-10      # минимальная история PIT-порогов: 60 наблюдений (дни) / 12 месяцев; допуск тождеств


def pit_group(x, k: int = 3, minh: int = MINH_D) -> np.ndarray:
    """Группа 1…k по квантилям x_s, s ≤ t (текущее значение известно на дату t); 0 — значения нет или история < minh. Группа = 1 + число порогов строго ниже x_t."""
    x, q = np.asarray(x, float), np.arange(1, k) / k
    g = np.zeros(len(x), int)
    for t in range(len(x)):
        if np.isfinite(x[t]):
            h = x[: t + 1][np.isfinite(x[: t + 1])]
            g[t] = 1 + int(np.sum(x[t] > np.quantile(h, q))) if len(h) >= minh else 0
    return g


def retro_group(x, k: int = 3) -> np.ndarray:
    """Те же группы по квантилям всей выборки (ретроспективно, разведка); нет значения — 0."""
    x, g = np.asarray(x, float), np.zeros(len(x), int)
    f = np.isfinite(x)
    g[f] = 1 + (x[f][:, None] > np.quantile(x[f], np.arange(1, k) / k)[None, :]).sum(1)
    return g


def nw_se(r, sel, lag: int) -> float:
    """SE среднего r по группе sel: Newey–West (Бартлетт) для g_t = 1[sel]·(r_t − r̄) по полной длине ряда, деление на n_g."""
    sel, r = np.asarray(sel, bool), np.asarray(r, float)
    ng = int(sel.sum())
    if ng < 2:
        return float("nan")
    g = np.where(sel, r - r[sel].mean(), 0.0)
    v = float(g @ g) + 2.0 * sum((1.0 - k / (lag + 1.0)) * float(g[k:] @ g[:-k]) for k in range(1, lag + 1))
    return float(np.sqrt(max(v, 0.0)) / ng)


def contrib_gap(lh, lb, masks: dict) -> float:
    """|Σ c_p − Δ| по набору непересекающихся периодов (тождество вкладов; мутация «выброшенная дата» его ломает)."""
    return abs(sum(SS.contrib(lh, lb, masks).values()) - 100.0 * float(lh.mean() - lb.mean()) / float(lb.mean()))


def _chk(gap: float, what: str) -> None:
    if not gap <= TOL:
        raise SystemExit("тождество вкладов %s ≠ Δ (%.3g) — отказ" % (what, gap))


def t_table(ls: dict, tp) -> pd.DataFrame:
    allm, day, rows = np.ones(len(tp), bool), np.asarray(tp == DAY), []
    for b in BASES:
        r, w = AT._row("full", "M", "", U, b, ls, tp, allm), AT._row("wo", "M-0224", "", U, b, ls, tp, ~day)
        d, qb = ls[U] - ls[b], float(ls[b].mean())
        rows.append(dict(series=U, base=b, n=r["n"], qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_abs=r["qlike_h"] - r["qlike_b"], delta_pct=r["delta_pct"], lo90=r["lo90"], hi90=r["hi90"],
                         p_dm=r["p_dm"], p_boot=r["p_boot"], day_pp=100 * float(d[day].sum()) / len(d) / qb, n_wo=w["n"], lag_wo=w["lag"], qlike_h_wo=w["qlike_h"], qlike_b_wo=w["qlike_b"],
                         delta_wo_pct=w["delta_pct"], p_dm_wo=w["p_dm"], win_share=float(np.mean(d < 0))))
    return pd.DataFrame(rows)


def years(tp, ls: dict) -> pd.DataFrame:
    mk, n = T5.masks(tp), len(tp)
    y = AY.years(tp, ls, comps=[(U, b) for b in BASES])
    y = y[y["base"] != "-"].copy()
    y["p_dm_period"] = [S.dm_nw(ls[r.base][mk[r.period]], ls[r.series][mk[r.period]], S.nw_lag(int(mk[r.period].sum())))["p_one"] for r in y.itertuples()]
    y["delta_abs"] = y["q_series"] - y["q_base"]
    _chk(AY.identity_gap(y), "лет и половин (AY)")
    yr, ex = pd.DatetimeIndex(tp).year.to_numpy(), []
    for b in BASES:
        m, lh, lb = yr == 2026, ls[U], ls[b]
        ex.append(dict(series=U, base=b, kind="year_2026", period="2026", n=int(m.sum()), q_series=float(lh[m].mean()), q_base=float(lb[m].mean()), delta_pct=100.0 * float(lh[m].mean() / lb[m].mean() - 1.0),
                       contrib_pct=100.0 * float((lh[m] - lb[m]).sum()) / (n * float(lb.mean())), delta_total_pct=100.0 * float(lh.mean() - lb.mean()) / float(lb.mean()),
                       p_dm_period=S.dm_nw(lb[m], lh[m], S.nw_lag(int(m.sum())))["p_one"], delta_abs=float(lh[m].mean() - lb[m].mean())))
    y = pd.concat([y, pd.DataFrame(ex)], ignore_index=True)
    return y.rename(columns={"contrib_pct": "contrib_pp"}).reset_index(drop=True)


def month_table(L: dict) -> pd.DataFrame:
    """Нормировка по месяцам: δ_M = ln F_U1n − ln F_U1 (постоянна в месяце), Σ_t d_t, вклад в Δ против U1; воспроизведение d_t из одной δ_M."""
    ls, act, n = L["ls"], L["act"], len(L["d"])
    mk = pd.DatetimeIndex(L["d"]).to_period("M").astype(str).to_numpy()
    dl, qb, rv = ls[U] - ls[U1], float(ls[U1].mean()), L["rv"]
    dlt, ku = np.log(L["F"][U]) - np.log(L["F"][U1]), (L["un"]["k"] - L["un"]["k_U"]).to_numpy(float)
    rows = []
    for m in pd.unique(mk):
        sel = mk == m
        a = sel & act
        r = dict(month=m, n_days=int(sel.sum()), n_rows=int(a.sum()), active=bool(a.any()), delta_M=np.nan, ptp_delta=np.nan, k_minus_kU=np.nan, d_recon_gap=np.nan,
                 sum_d=float(dl[sel].sum()), contrib_pp=100.0 * float(dl[sel].sum()) / (n * qb), n_hclip=int(L["hflag"][a].sum()))
        if a.any():
            rec = AT.Q.ql(rv[a], L["F"][U1][a] * np.exp(float(dlt[a].mean()))) - AT.Q.ql(rv[a], L["F"][U1][a])
            r.update(delta_M=float(dlt[a].mean()), ptp_delta=float(np.ptp(dlt[a])), k_minus_kU=float(ku[a].mean()), d_recon_gap=float(np.max(np.abs(rec - dl[a]))))
        rows.append(r)
    t = pd.DataFrame(rows)
    a = t["active"].to_numpy(bool)
    bad = (t["ptp_delta"] > 1e-12) | ((t["delta_M"] - t["k_minus_kU"]).abs() > 1e-12) | (t["d_recon_gap"] > 1e-12)
    if bad[a].any():
        raise SystemExit("нормировка: δ_M не постоянна в месяце, ≠ k − k_U или d_t не воспроизводится — отказ (%s)" % list(t.loc[bad & a, "month"]))
    _chk(abs(t["contrib_pp"].sum() - 100.0 * float(ls[U].mean() - ls[U1].mean()) / qb), "месяцев нормировки")
    return t


def norm_ter(m: pd.DataFrame, dtot: float) -> pd.DataFrame:
    """Месяцы по терцилям |δ_M| (весь набор активных месяцев, ретроспективно) и по знаку δ_M: сколько выигрыша на каких месяцах."""
    a = m["active"].to_numpy(bool)
    g = np.zeros(len(m), int)
    g[a] = retro_group(m.loc[a, "delta_M"].abs().to_numpy())
    sg = np.where(~a, 0, np.where(m["delta_M"].fillna(0) < 0, 1, 2))
    rows = []
    for by, gg, names in (("терциль |δ_M| по месяцам (ретроспективно)", g, ("неактивные месяцы", "1 малый", "2 средний", "3 крупный")),
                          ("знак δ_M", sg, ("неактивные месяцы", "δ_M < 0 (U1n ниже U1)", "δ_M > 0 (U1n выше U1)"))):
        for i, nm in enumerate(names):
            s = gg == i
            if s.any():
                nr, sd = int(m["n_rows"][s].sum()), float(m["sum_d"][s].sum())
                rows.append(dict(by=by, group=nm, n_months=int(s.sum()), n_rows=nr, mean_abs_delta=float(m["delta_M"][s].abs().mean()), mean_delta=float(m["delta_M"][s].mean()), sum_d=sd,
                                 contrib_pp=float(m["contrib_pp"][s].sum()), share_of_total=float(m["contrib_pp"][s].sum()) / dtot, mean_d_row=sd / nr if nr else np.nan))
    t = pd.DataFrame(rows)
    for by, h in t.groupby("by"):
        _chk(abs(h["contrib_pp"].sum() - dtot), by)
    return t


def clip_freq(L: dict) -> pd.DataFrame:
    act, tp, d = L["act"], pd.DatetimeIndex(L["tp"]), pd.DatetimeIndex(L["d"])
    rows = []
    for kind, key in (("all", np.array(["all"] * len(tp))), ("year", tp.year.astype(str).to_numpy()), ("month", d.to_period("M").astype(str).to_numpy())):
        for k in pd.unique(key):
            a = (key == k) & act
            nr = int(a.sum())
            nh, nzr, nze = int(L["hflag"][a].sum()), int((L["nz"][a] > 0).sum()), int(L["nz"][a].sum())
            rows.append(dict(kind=kind, key=k, n_rows=nr, n_hclip=nh, freq_h=nh / nr if nr else np.nan, n_zclip_rows=nzr, freq_z_rows=nzr / nr if nr else np.nan, n_zclip_elems=nze, freq_z_elems=nze / (3 * nr) if nr else np.nan))
    return pd.DataFrame(rows)


def clip_q(L: dict) -> pd.DataFrame:
    """QLIKE и Δ против U1 на строках с обрезкой и без (внутри активных строк) + «вне активных» (F = F_A у обеих, d_t = 0)."""
    ls, act, n = L["ls"], L["act"], len(L["d"])
    dl, qb, rows = ls[U] - ls[U1], float(ls[U1].mean()), []
    for sp, fl in (("обрезка h", L["hflag"]), ("обрезка z̃ (любой из трёх)", L["nz"] > 0), ("обрезка h или z̃", L["hflag"] | (L["nz"] > 0))):
        for gn, s in (("с обрезкой", act & fl), ("без обрезки", act & ~fl), ("вне активных строк", ~act)):
            k = int(s.sum())
            rows.append(dict(split=sp, group=gn, n=k, q_u1n=float(ls[U][s].mean()) if k else np.nan, q_u1=float(ls[U1][s].mean()) if k else np.nan,
                             delta_abs=float(dl[s].mean()) if k else np.nan, delta_pct=100.0 * float(dl[s].mean()) / float(ls[U1][s].mean()) if k else np.nan, contrib_pp=100.0 * float(dl[s].sum()) / (n * qb)))
    t = pd.DataFrame(rows)
    for sp, h in t.groupby("split"):
        _chk(abs(h["contrib_pp"].sum() - 100.0 * float(ls[U].mean() - ls[U1].mean()) / qb), sp)
    return t
