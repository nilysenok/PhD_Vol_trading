"""UE (Ж-307; `docs/otchety/harj_struct/DRE/UE/STAT_PLAN.md` разд. 2–8, 11): таблицы оценки пилота UE по массивам дневных потерь — чистые функции, ничего не читают и не пишут.
Статус: разведочный пилот на изученной истории; гипотеза возникла после просмотра 22 дат Ж-306, RG выбран после просмотра Ж-304; не подтверждение. Путь выпуска (`due_rule`) — только константы (`IDS`, `ZCLIP`).
Формулы не копируются: `w15_eval.row / bound_rows / years_rows`, `w15_bound.boot_adds`, `a_eval_stat` (DM, бутстрап, Холм), `dre_hist_t._sub` (интервалы подвыборок).
Публичное API (ls — потери рядов, F — прогнозы, tp — t⁺, N — из ключа `S.UE.registered`):
- `main_rows(ls, tp, N)`: R1–R10 (Δ = Q_h − Q_b, минус — h лучше); `p_holm10` (семейство а), `p_N` (семейство б), `verdict_ue` (только R1; α 0,05 / 0,10 / 0,01); совпадающие ряды — NaN «ряды совпадают», в Холме p = 1.
- `bound_rows(ls, F, tp, N)`: добавка к преимуществу W9 над K2, K3 (UE-x, UE-c, UE-k, RG-e), добавка сверх RG A^ue_b из потерь, «до +3 п.п.».
- `act(ls, F, src, lab, tp, or_days)`: Q рядов, срабатывания, удачные / ложные, выходы выше обоих, 22 даты Ж-306 (src — dict: «UE-x», «UE-c», «UE-k» и «x»); `z1_link(x, z1)`: связь входа с z1.
- `coef(parts)`: помесячно β̂ (z и x), ĉ, m_T, s_T, cap_T, нижняя граница; parts = dict(fx, fc — ряды UE-x, UE-c как DataFrame).
- `years(ls, F, tp)`; `answers(main, bound, act, coef)` — три прямых ответа по правилу STAT_PLAN разд. 5."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import due_rule as UR
from models_v2.s18 import w15_bound as B
from models_v2.s18 import w15_eval as E

UX, UC, UK = UR.IDS
RGE, DRE, W9 = "RG-e", "W15-DRe", B.W9
SERIES = (UX, UC, UK, RGE, DRE, W9, "K1", "K2", "K3")
ROWS = (("R1", "H-UE:RG", UX, RGE, "6а", "главная"), ("R2", "UE-x:UE-c", UX, UC, "6б", "контроль"), ("R3", "UE-x:UE-k", UX, UK, "6б", "контроль"), ("R4", "UE-x:DRe", UX, DRE, "6б", "справочная"),
        ("R5", "UE-x:W9", UX, W9, "6б", "справочная"), ("R6", "UE-x:K1", UX, "K1", "6б", "справочная"), ("R7", "UE-x:K2", UX, "K2", "6б", "справочная"), ("R8", "UE-x:K3", UX, "K3", "6б", "справочная"),
        ("R9", "UE-c:RG", UC, RGE, "6б", "контроль"), ("R10", "UE-k:RG", UK, RGE, "6б", "контроль"))
PHRASE = "гипотеза возникла после просмотра 22 дат Ж-306; разведочно на изученной истории, не подтверждение"
FAM_A = "Холм внутри 10 строк пилота UE (строка с совпадающими рядами получает p = 1)"
FAM_B = "N программы из ключа S.UE.registered (n = %d), min(1, N·p)"
METH = {"6а": "Холм N (однострочный) = min(1, N·p)", "6б": "Бонферрони N = min(1, N·p)"}
ALPHA, ALPHAS, GOAL_PP, TOL_ID, TOL_YR = 0.05, ((0.05, ""), (0.10, "_10"), (0.01, "_01")), 3.0, 1e-12, 1e-10
DROP = ("verdict", "confirmed_05", "confirmed_10", "confirmed_01")
GROUPS, NAN = ("верх", "не верх", "прочие"), float("nan")
SAME = "ряды совпадают"


def fnum(x, d: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


def fp(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.4f" % x).replace(".", ",")


def _one(df: pd.DataFrame, **kw) -> pd.Series:
    """Ровно одна строка (дефект D1 RG, № 208): ноль или две — отказ, не Series из двух."""
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    if int(m.sum()) != 1:
        raise SystemExit("таблица: выбор %s даёт %d строк вместо одной" % (kw, int(m.sum())))
    return df[m].iloc[0]


def verdict_r1(delta: float, p_dm: float, p_n: float, p_spa: float, alpha: float, N: int) -> str:
    """Словарь R1 (STAT_PLAN разд. 5); слов «подтверждено» нет; каждый вердикт заканчивается фразой о просмотре."""
    if not delta < 0:
        v = "повышение по вчерашней недооценке пользы не показало"
    elif not p_dm < alpha:
        v = "численно лучше RG-e, номинально не значимо"
    elif not (p_n < alpha and p_spa < alpha):
        v = "номинально значимо, после поправки на поиск (N %d) не значимо" % N
    else:
        v = "значимо и после поправки на поиск (N %d)" % N
    return "%s; %s" % (v, PHRASE)


def _same_row(blk: str, plc: str, hid: str, h: str, b: str, ls: dict, tp, N: int) -> dict:
    n, q = len(tp), float(np.mean(ls[h]))
    o = dict(team="UE", block=blk, table="пилот UE, " + plc, hypothesis=hid, series=h, base=b, n=n, first=str(pd.Timestamp(tp.min()).date()), last=str(pd.Timestamp(tp.max()).date()), lag=S.nw_lag(n),
             qlike_h=q, qlike_b=q, delta_abs=0.0, delta_pct=0.0)
    for lv in ("90", "95", "99"):
        o.update({"lo%s_abs" % lv: 0.0, "hi%s_abs" % lv: 0.0, "lo%s_pct" % lv: 0.0, "hi%s_pct" % lv: 0.0})
    o.update(ci_status="индивидуальный (поточечный)", p_dm=NAN, p_dm_lag5=NAN, p_boot=NAN, p_boot_note=SAME, n_holm=N, p_adj=NAN, p_adj_method=METH[blk])
    if blk == "6а":
        o["p_spa_c"] = NAN
    return o


def main_rows(ls: dict, tp, N: int) -> pd.DataFrame:
    tp, rows = pd.DatetimeIndex(tp), []
    for rid, hid, h, b, blk, plc in ROWS:
        same = bool(np.array_equal(ls[h], ls[b]))
        o = _same_row(blk, plc, hid, h, b, ls, tp, N) if same else E.row("UE", blk, "пилот UE, " + plc, hid, h, b, ls, tp, N, spa=(blk == "6а"))
        o["rid"], o["coincide"] = rid, same
        rows.append(o)
    df = pd.DataFrame(rows)
    p = df["p_dm"].to_numpy(float)
    df = df.drop(columns=[c for c in df.columns if c in DROP or c.startswith("nominal_")])
    if not np.array_equal(df["p_adj"].to_numpy(float), np.minimum(1.0, N * p), equal_nan=True):
        raise SystemExit("p по N программы ≠ min(1, N·p) — запись отказана")
    df = df.rename(columns={"p_adj": "p_N", "p_adj_method": "method_N"})
    df["p_holm10"] = S.holm_n(np.where(np.isfinite(p), p, 1.0), len(p))
    df["family_a"], df["family_b"] = FAM_A, FAM_B % N
    r1 = df.iloc[0]
    for a, s in ALPHAS:
        df["verdict_ue" + s] = ""
        df.loc[0, "verdict_ue" + s] = verdict_r1(r1["delta_pct"], r1["p_dm"], r1["p_N"], r1["p_spa_c"], a, N)
    return df[["rid"] + [c for c in df.columns if c != "rid"]]


def _pcts(a: np.ndarray) -> tuple:
    return float(np.percentile(a, 5)), float(np.percentile(a, 95))


def _ue_cols(ls: dict, keep, m: str, suf: str) -> dict:
    """90 % интервалы A*_b и добавка сверх RG A^ue_b = 100·(Q_RG − Q_m)/Q_b прямо из потерь, один и тот же `idx_for`."""
    idx = S.idx_for(int(keep.sum()))
    sub = {k: np.asarray(ls[k], float)[keep] for k in {W9, m, RGE, "K2", "K3"}}
    ab, o = B.boot_adds(sub, m, idx), {}
    for j, b in enumerate(B.BENCH):
        o["A_%s_lo90%s" % (b, suf)], o["A_%s_hi90%s" % (b, suf)] = _pcts(ab[:, j])
    for b in B.BENCH:
        pt, lo, hi = NAN, NAN, NAN
        if m != RGE:
            pt = 100.0 * (sub[RGE].mean() - sub[m].mean()) / sub[b].mean()
            bm = {k: sub[k][idx].mean(axis=1) for k in (RGE, m, b)}
            lo, hi = _pcts(100.0 * (bm[RGE] - bm[m]) / bm[b])
        o["Aue_%s%s" % (b, suf)], o["Aue_%s_lo90%s" % (b, suf)], o["Aue_%s_hi90%s" % (b, suf)] = float(pt), lo, hi
    return o


def bound_rows(ls: dict, F: dict, tp, N: int) -> pd.DataFrame:
    """STAT_PLAN разд. 6; `*_2197` — без 24.02.2022 (диагностика). У RG-e A^ue не определена (опора)."""
    tp, rows = pd.DatetimeIndex(tp), []
    keep = np.asarray(tp != E.DAY)
    for m in (UX, UC, UK, RGE):
        o = E.bound_rows("UE", dict(ls=ls, tp=tp, N=N, main=m, F=F))
        o.update(_ue_cols(ls, np.ones(len(tp), bool), m, ""))
        o.update(_ue_cols(ls, keep, m, "_2197"))
        o["to3_pp"], o["to3_pp_2197"] = GOAL_PP - o["A_min"], GOAL_PP - o["A_min_2197"]
        o["note_ue"] = "A^ue_b = 100·(Q_RG − Q_ряда)/Q_b, п.п., прямо из потерь; 90 %% перцентильный интервал тем же бутстрапом (индивидуальный)" if m != RGE else "RG-e — опора, добавки сверх себя нет"
        rows.append(o)
    return pd.DataFrame(rows)


def _ci_rows(ls: dict, F: dict, tp) -> list:
    n, day, rows = len(tp), np.asarray(tp == E.DAY), []
    trg = np.asarray(F[UX]) != np.asarray(F[RGE])
    for rid, b in (("R1", RGE), ("R2", UC), ("R3", UK)):
        lh, lb = ls[UX], ls[b]
        top = np.zeros(n, bool)
        top[np.argsort(-(lb - lh), kind="stable")[:H.TOPK]] = True        # СВОИ лучшие даты UE-x: наибольшее l_b − l_UE-x
        differ = np.asarray(F[UX]) != np.asarray(F[b])
        for item, key, keep, note in (("ci_all", str(n), np.ones(n, bool), "все даты D_M"), ("ci_no_day", "2022-02-24", ~day, "без 24.02.2022"),
                                       ("ci_no_top%d" % H.TOPK, str(n - H.TOPK), ~top, "без %d лучших для UE-x дат; описание после ранжирования, не тест" % H.TOPK)):
            r = H._sub(lh, lb, keep, trg)
            rows.append(dict(team="UE", series=UX, base=b, rid=rid, item=item, key=key, n=r["n"], delta_pct=r["delta_pct"], contrib_pct=NAN, value=NAN, p_dm=r["p_dm"], lo90_pct=r["lo90_pct"], hi90_pct=r["hi90_pct"],
                             n_trig=int(trg[keep].sum()), n_differ=int(differ[keep].sum()), note=note + ("; " + SAME if not differ[keep].any() else "")))
    return rows


def years(ls: dict, F: dict, tp) -> pd.DataFrame:
    tp = pd.DatetimeIndex(tp)
    base = pd.DataFrame(E.years_rows("UE", dict(ls=ls, tp=tp, F=F, main=UX, ctl=RGE)))
    return pd.concat([base, pd.DataFrame(_ci_rows(ls, F, tp))], ignore_index=True)


def _add(rows: list, item: str, series: str, key, n: int, value, pp=NAN, note: str = "") -> None:
    rows.append(dict(item=item, series=series, key=str(key), n=int(n), value=float(value), pp=float(pp), note=note))


def _good_false(rows: list, ls: dict, F: dict, s: str, n: int, qr: float) -> None:
    lr, dl = ls[RGE], ls[RGE] - ls[s]                                   # dl > 0 — удачное: потеря ряда меньше потери RG
    t = np.asarray(F[s]) != np.asarray(F[RGE])
    good, bad, tie = t & (dl > 0), t & (dl < 0), t & (dl == 0)
    gp, lm = float(dl[good].sum()) / n, float(-dl[bad].sum()) / n
    gap = qr - float(ls[s].mean())
    if abs(gp - lm - gap) > TOL_ID:
        raise SystemExit("%s: G⁺ − L⁻ ≠ Q_RG − Q_ряда (%.3g) — таблица отказана" % (s, gp - lm - gap))
    for k, v in (("n_good", good.sum()), ("n_false", bad.sum()), ("n_tie", tie.sum())):
        _add(rows, "good_false", s, k, n, v)
    for k, v in (("G+", gp), ("L-", lm), ("G+ - L-", gp - lm), ("Q_RG - Q_s", gap)):
        _add(rows, "good_false", s, k, n, v, 100.0 * v / qr, "в QLIKE и в п.п. Q_RG")


def _exceed(rows: list, ls: dict, F: dict, n: int, qr: float) -> int:
    exc = np.asarray(F[UX]) > np.maximum(np.asarray(F[W9]), np.asarray(F[DRE]))
    dk, dr = (ls[UX] - ls[UK]), (ls[UX] - ls[RGE])
    s_k, gap = float(dk[exc].sum()) / n, float(ls[UX].mean() - ls[UK].mean())
    if abs(s_k - gap) > TOL_ID:
        raise SystemExit("выходы выше обоих: Σ (l_x − l_k)/n ≠ Q_UE-x − Q_UE-k (%.3g) — таблица отказана" % (s_k - gap))
    good, bad = exc & (dk < 0), exc & (dk > 0)
    _add(rows, "exceed", UX, "n", n, exc.sum(), note="даты F^UE-x > max(W9, DRe)")
    for k, v in (("sum_vs_RG", float(dr[exc].sum()) / n), ("sum_vs_UEk", s_k), ("Q_x - Q_k", gap), ("gain_good", float(-dk[good].sum()) / n), ("loss_false", float(dk[bad].sum()) / n)):
        _add(rows, "exceed", UX, k, n, v, 100.0 * v / qr, "в QLIKE и в п.п. Q_RG")
    _add(rows, "exceed", UX, "n_good", n, good.sum(), note="l_UE-x < l_UE-k")
    _add(rows, "exceed", UX, "n_false", n, bad.sum(), note="l_UE-x > l_UE-k")
    return int(exc.sum())


def act(ls: dict, F: dict, src: dict, lab, tp, or_days) -> pd.DataFrame:
    tp, lab, rows = pd.DatetimeIndex(tp), np.asarray(lab, object), []
    n, qr = len(tp), float(ls[RGE].mean())
    for k in SERIES:
        _add(rows, "qlike", k, "", n, ls[k].mean())
    for h, b in ((UX, RGE), (UC, RGE), (UK, RGE), (UX, UK)):
        _add(rows, "n_differ", h, b, n, np.sum(np.asarray(F[h]) != np.asarray(F[b])))
    x = np.asarray(src["x"], float)
    with np.errstate(invalid="ignore"):
        _add(rows, "signal", "x", "x>0", n, np.sum(x > 0), note="конечных x: %d" % int(np.isfinite(x).sum()))
    trg = {s: np.asarray(F[s]) != np.asarray(F[RGE]) for s in (UX, UC, UK)}
    for s in trg:
        _add(rows, "trigger", s, "F≠RG", n, trg[s].sum())
    g = np.where(lab == "верх", "верх", np.where(lab == "не верх", "не верх", "прочие"))
    for grp in GROUPS:
        _add(rows, "trigger_lab", UX, grp, (g == grp).sum(), (trg[UX] & (g == grp)).sum(), note="метка RG")
    for s in trg:
        _good_false(rows, ls, F, s, n, qr)
    _exceed(rows, ls, F, n, qr)
    m =np.asarray(tp.isin(pd.DatetimeIndex(or_days)))
    if int(m.sum()) != len(pd.DatetimeIndex(or_days).unique()):
        raise SystemExit("22 даты Ж-306: не все t⁺ есть в D_M — таблица отказана")
    d_or = float(((ls[UX] - ls[RGE])[m]).sum()) / n
    gap = qr - float(ls[UX].mean())
    cap = "даты выбраны задним числом в Ж-306, только для объяснения"
    _add(rows, "or22", UX, "n_dates", n, m.sum(), note=cap)
    _add(rows, "or22", UX, "n_trig", n, (trg[UX] & m).sum(), note=cap)
    _add(rows, "or22", UX, "sum_l_UE_minus_l_RG", n, d_or, 100.0 * d_or / qr, cap)
    _add(rows, "or22", UX, "share_of_Q_RG_minus_Q_UE", n, -d_or / gap if abs(gap) > TOL_ID else NAN, note=cap)
    return pd.DataFrame(rows)


def _corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else NAN


def z1_link(x, z1) -> pd.DataFrame:
    """Описание, без p: связь входа x_d с z1 = ln(RV_d/K1_{d|d−1}) склада K; только входы, цель t⁺ не участвует."""
    x, z1 = np.asarray(x, float), np.asarray(z1, float)
    ok = np.isfinite(x) & np.isfinite(z1)
    a, z = x[ok], z1[ok]
    zp = np.maximum(0.0, z)
    rk = lambda v: pd.Series(v).rank(method="average").to_numpy()
    rows = []
    for nm, v in (("z1", z), ("max(0,z1)", zp)):
        _add(rows, "z1_link", "x", "pearson x~" + nm, len(a), _corr(a, v), note="описание, без p")
        _add(rows, "z1_link", "x", "spearman x~" + nm, len(a), _corr(rk(a), rk(v)), note="описание, без p")
    _add(rows, "z1_link", "x", "share x>0 | z1>0", int((z > 0).sum()), np.mean(a[z > 0] > 0) if (z > 0).any() else NAN, note="описание, без p")
    _add(rows, "z1_link", "x", "share z1>0 | x>0", int((a > 0).sum()), np.mean(z[a > 0] > 0) if (a > 0).any() else NAN, note="описание, без p")
    return pd.DataFrame(rows)


def coef(parts: dict) -> pd.DataFrame:
    """По активным месяцам: β̂ в единицах z и в единицах x (β̂/s_T), ĉ, m_T, s_T, cap_T, «нижняя граница была бы действующей», срабатывания. Пул — пересчёт независимо (t⁺ ≤ D, конечный x) = n_train."""
    fx, fc = parts["fx"], parts["fc"]
    tp, x = pd.DatetimeIndex(fx["t_plus"]), fx["x"].to_numpy(float)
    a, rows = fx[fx["active"].to_numpy(bool)], []
    for D, g in a.groupby("refit", sort=True):
        T = x[(tp <= pd.Timestamp(D)) & np.isfinite(x)]
        s_T, cap_T, row = float(g["s_T"].iloc[0]), float(g["cap_T"].iloc[0]), g.index
        if len(T) != int(g["n_train"].iloc[0]):
            raise SystemExit("месяц %s: пул пересчитан %d ≠ n_train %d — таблица отказана" % (pd.Timestamp(D).date(), len(T), int(g["n_train"].iloc[0])))
        m_T, low = NAN, False
        if len(T) >= 2 and np.isfinite(s_T) and s_T > 0:
            m_T, s2 = float(T.mean()), float(T.std(ddof=1))
            if abs(s2 - s_T) > TOL_ID * max(1.0, s_T) or abs(m_T + UR.ZCLIP * s2 - cap_T) > TOL_ID * max(1.0, abs(cap_T)):
                raise SystemExit("месяц %s: s_T / cap_T ≠ пересчёту по пулу — таблица отказана" % pd.Timestamp(D).date())
            low = bool(m_T - UR.ZCLIP * s2 > 0 or (np.minimum(T, cap_T) / s2).min() > 0)
        beta = float(g["coef"].iloc[0])
        rows.append(dict(refit=pd.Timestamp(D).date(), n_rows=len(g), n_pool=int(g["n_pool"].iloc[0]), n_train=len(T), m_T=m_T, s_T=s_T, cap_T=cap_T, z_max=float(g["z_max"].iloc[0]), beta_z=beta,
                         beta_x=beta / s_T if np.isfinite(s_T) and s_T > 0 else NAN, c_hat=float(fc.loc[row, "coef"].iloc[0]), low_would_bind=low, n_trig=int((g["F"] != g["RG"]).sum())))
    return pd.DataFrame(rows)


def _c(df: pd.DataFrame, item: str, series: str, key: str) -> float:
    return float(_one(df, item=item, series=series, key=key)["value"])


def answers(main: pd.DataFrame, bound: pd.DataFrame, act: pd.DataFrame, coef: pd.DataFrame) -> pd.DataFrame:
    """Три прямых ответа (STAT_PLAN разд. 5): правило объявлено до счёта; каждый ответ — ветка, числа и фраза о просмотре."""
    r1, r2, r3 = (_one(main, rid=i) for i in ("R1", "R2", "R3"))
    N = int(r1["n_holm"])
    bpos = int((coef["beta_z"] > 0).sum())
    rows = []
    # 1. помогает ли вчерашняя ошибка принять лучшее решение сегодня
    d1, d2, a = float(r1["delta_pct"]), float(r2["delta_pct"]), ALPHA
    p1, p2, pn, ps, h1, h2 = (float(v) for v in (r1["p_dm"], r2["p_dm"], r1["p_N"], r1["p_spa_c"], r1["p_holm10"], r2["p_holm10"]))
    if bpos == 0:
        br, tx = "1а", "нет: оценка β по закрытым парам ни в одном месяце не положительна, выпуск совпадает с RG"
    elif not d1 < 0:
        br, tx = "1б", "нет: UE-x не лучше RG-e"
    elif not d2 < 0:
        br, tx = "1в", "нет: UE-x лучше RG-e, но не лучше постоянного повышения UE-c — выигрыш даёт уровень, а не выбор дней"
    elif not (p1 < a and p2 < a):
        br, tx = "1г", "численно да, номинально не значимо"
    elif not (pn < a and ps < a and h1 < a and h2 < a):
        br, tx = "1д", "номинально да, после поправок не значимо"
    else:
        br, tx = "1е", "да, значимо и после поправок (N %d, Холм 10)" % N
    nm = dict(months=len(coef), months_beta_pos=bpos, delta_R1=d1, p_R1=p1, p_N_R1=pn, p_spa_R1=ps, p_holm10_R1=h1, delta_R2=d2, p_R2=p2, p_holm10_R2=h2)
    tx += " (R1: Δ %s %%, p DM %s, p по N %s, p SPA %s, p Холма-10 %s; R2: Δ %s %%, p DM %s, p Холма-10 %s; месяцев с β̂ > 0: %d из %d)" % (
        fnum(d1), fp(p1), fp(pn), fp(ps), fp(h1), fnum(d2), fp(p2), fp(h2), bpos, len(coef))
    rows.append(dict(q=1, question="Помогает ли вчерашняя ошибка принять лучшее решение сегодня?", branch=br, text=tx, numbers=json.dumps(nm, ensure_ascii=False, sort_keys=True)))
    # 2. окупаются ли выходы выше W9 и DRe
    n_exc = int(_c(act, "exceed", UX, "n"))
    d3, p3, h3 = float(r3["delta_pct"]), float(r3["p_dm"]), float(r3["p_holm10"])
    sk = _c(act, "exceed", UX, "sum_vs_UEk")
    pp = float(_one(act, item="exceed", series=UX, key="sum_vs_UEk")["pp"])
    if n_exc == 0:
        br, tx = "2а", "выходов выше обоих не было (UE-x = UE-k)"
    elif not d3 < 0:
        br, tx = "2б", "нет: выходы выше обоих не окупились; их суммарный вклад %s QLIKE (%s п.п. Q_RG)" % (fnum(sk, 6), fnum(pp, 4))
    elif not p3 < a:
        br, tx = "2в", "численно да, номинально не значимо"
    else:
        br, tx = "2г", "да, номинально; p Холма-10 R3 %s" % fp(h3)
    tx += " (дат выше обоих: %d; R3: Δ %s %%, p DM %s)" % (n_exc, fnum(d3), fp(p3))
    nm = dict(n_exceed=n_exc, delta_R3=d3, p_R3=p3, p_holm10_R3=h3, sum_vs_UEk=sk, sum_vs_UEk_pp=pp)
    rows.append(dict(q=2, question="Окупаются ли выходы выше W9 и DRe?", branch=br, text=tx, numbers=json.dumps(nm, ensure_ascii=False, sort_keys=True)))
    # 3. сколько это добавляет сверх уже достигнутого RG
    bx = _one(bound, series=UX)
    parts, nm = [], dict(A_min=float(bx["A_min"]), to3_pp=float(bx["to3_pp"]), A_K2=float(bx["A_K2"]), A_K3=float(bx["A_K3"]))
    for b in B.BENCH:
        v, lo, hi = (float(bx[k % b]) for k in ("Aue_%s", "Aue_%s_lo90", "Aue_%s_hi90"))
        nm.update({"Aue_" + b: v, "Aue_%s_lo90" % b: lo, "Aue_%s_hi90" % b: hi})
        parts.append(("добавляет %s п.п. к %s" % (fnum(v), b) if v >= 0 else "уменьшает на %s п.п. (%s)" % (fnum(-v), b)) + " [%s; %s]" % (fnum(lo), fnum(hi)))
    tx = "%s; итог A_min %s п.п.; до +3 п.п. осталось %s п.п." % (" и ".join(parts), fnum(nm["A_min"]), fnum(nm["to3_pp"]))
    rows.append(dict(q=3, question="Сколько это добавляет сверх уже достигнутого RG?", branch="3", text=tx, numbers=json.dumps(nm, ensure_ascii=False, sort_keys=True)))
    df = pd.DataFrame(rows)
    df["text"] = df["text"] + "; " + PHRASE
    return df
