"""DRe (Ж-301 п. 1; `docs/zadaniya/2026-11-20_dre_paket.md`, раздел H): таблицы T1–T3 по сохранённым рядам дневных потерь — чистые функции, ничего не пишут и не обучают.
Статус: посчитано по сохранённым рядам, исследовательское, на изученной истории. Формулы не копируются: `w15_eval.row` (интервалы, p DM, p бутстрапа, N), `w15_bound.adds/boot_adds` (добавки к бустингам), `a_eval_yr.years` (годы), `a_eval_stat` (бутстрап, DM, Холм).
Публичное API:
- `t1(ls, tp, N)`: DRe против W9-U1n, W15-DRr, K1, K2, K3; Холм внутри 5 сравнений (семейство а) и N программы из ключа `S.W15.DR.registered` (семейство б, min(1, N·p) как в W15_MAIN); A_b для K2, K3.
- `t2(ls, tp, active)`: DRe против W9 и против DRr — годы, вклад 24.02.2022, без этой даты, без 22 лучших для DRe дней; `active` — даты с ln A ≠ 0 у DRe (F_DRe ≠ F_W9).
- `t3(ls, tp)`: точность парных разностей — sd, HAC-ошибка среднего, ρ1, n_eff, число закрытых пар для полуширины 90 % интервала Δ % 0,25 / 0,5 / 0,885 / 3,12 (справочно, не критерий)."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w5_eval_t as T5
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import w15_bound as B
from models_v2.s18 import w15_eval as E

DRE, DRR, W9, DAY, TOPK = "W15-DRe", "W15-DRr", B.W9, E.DAY, 22
BASES, PAIRS = (W9, DRR, "K1", "K2", "K3"), (W9, DRR)
TARGETS, Z90 = (0.25, 0.5, 0.885, 3.12), NormalDist().inv_cdf(0.95)
FAM_A = "Холм внутри 5 сравнений этой таблицы (одно семейство на таблицу)"
FAM_B = "N программы из ключа S.W15.DR.registered (n = %d), min(1, N·p) — как в W15_MAIN"
KEYS = ("first", "last", "lag", "qlike_h", "qlike_b", "delta_abs", "delta_pct", "lo90_abs", "hi90_abs", "lo90_pct", "hi90_pct", "p_dm", "p_dm_lag5", "p_boot")


def t1(ls: dict, tp, N: int) -> pd.DataFrame:
    rows = [E.row("DR", "6б", "DRe", "DRe|%s" % b, DRE, b, ls, tp, N) for b in BASES]
    holm5 = S.holm_n([r["p_dm"] for r in rows], len(rows))
    a, ab = B.adds(ls, DRE), B.boot_adds(ls, DRE, S.idx_for(len(tp)))
    out = []
    for r, h in zip(rows, holm5):
        o = dict(base=r["base"], n=r["n"], **{k: r[k] for k in KEYS})
        o.update(qlike_dre=o.pop("qlike_h"), qlike_base=o.pop("qlike_b"), p_holm5=float(h), p_N=r["p_adj"], N=N, A_pp=np.nan, A_lo90=np.nan, A_hi90=np.nan)
        if r["base"] in B.BENCH:
            j = B.BENCH.index(r["base"])
            o.update(A_pp=a["A_" + r["base"]], A_lo90=float(np.percentile(ab[:, j], 5)), A_hi90=float(np.percentile(ab[:, j], 95)))
        o.update(family_a=FAM_A, family_b=FAM_B % N)
        out.append(o)
    return pd.DataFrame(out)


def _sub(lh, lb, keep, act) -> dict:
    n, a, b = int(keep.sum()), lh[keep], lb[keep]
    ci = S.boot_ci(a, b, S.idx_for(n))
    return dict(n=n, active_n=int(act[keep].sum()), qlike_dre=float(a.mean()), qlike_base=float(b.mean()), delta_pct=ci["delta_pct"], lo90_pct=ci["lo90"], hi90_pct=ci["hi90"],
                p_dm=S.dm_nw(b, a, S.nw_lag(n))["p_one"], contrib_abs=np.nan, contrib_pp=np.nan)


def _years(tp, ls, b, act, rows) -> None:
    yrs = AY.years(tp, {DRE: ls[DRE], b: ls[b]}, [(DRE, b)])
    yrs = yrs[(yrs["base"] == b) & (yrs["series"] == DRE)]
    if AY.identity_gap(yrs) > 1e-10:
        raise SystemExit("DRe против %s: Σ вкладов периодов ≠ Δ (>1e-10)" % b)
    mk, n = T5.masks(tp), len(tp)
    for r in yrs.itertuples():
        m = np.asarray(mk[r.period], bool)
        rows.append(dict(base=b, item=r.kind, key=r.period, n=r.n, active_n=int(act[m].sum()), qlike_dre=r.q_series, qlike_base=r.q_base, delta_pct=r.delta_pct, lo90_pct=np.nan, hi90_pct=np.nan,
                         p_dm=np.nan, contrib_abs=float((ls[DRE] - ls[b])[m].sum()) / n, contrib_pp=r.contrib_pct, note="Σ вкладов лет = Δ"))


def t2(ls: dict, tp, active) -> pd.DataFrame:
    tp, n, act = pd.DatetimeIndex(tp), len(tp), np.asarray(active, bool)
    rows = []
    for b in PAIRS:
        lh, lb = np.asarray(ls[DRE], float), np.asarray(ls[b], float)
        day, d = np.asarray(tp == DAY), lh - lb
        if day.sum() != 1:
            raise SystemExit("дата 24.02.2022 не одна в t⁺ (%d)" % int(day.sum()))
        qb = float(lb.mean())
        rows.append(dict(base=b, item="all", key=str(n), note="все даты D_M", **_sub(lh, lb, np.ones(n, bool), act)))
        _years(tp, ls, b, act, rows)
        c_abs = float(d[day].sum()) / n
        rows.append(dict(base=b, item="day", key="2022-02-24", n=n, active_n=int(act[day].sum()), qlike_dre=float(lh[day][0]), qlike_base=float(lb[day][0]), delta_pct=np.nan, lo90_pct=np.nan, hi90_pct=np.nan,
                         p_dm=np.nan, contrib_abs=c_abs, contrib_pp=100.0 * c_abs / qb, note="вклад d_t/n (единицы QLIKE) и в п.п. Δ %; qlike_* в строке — потеря самого дня"))
        rows.append(dict(base=b, item="no_day", key=str(n - 1), note="без 24.02.2022", **_sub(lh, lb, ~day, act)))
        order = np.argsort(-(lb - lh), kind="stable")[:TOPK]
        top = np.zeros(n, bool)
        top[order] = True
        note = "без %d дат с наибольшим выигрышем DRe (−d_t); описание после ранжирования, не тест; 24.02.2022 среди них: %s; даты: %s" % (TOPK, "да" if top[day][0] else "нет", " ".join(sorted(str(t.date()) for t in tp[top])))
        rows.append(dict(base=b, item="no_top%d" % TOPK, key=str(n - TOPK), note=note, **_sub(lh, lb, ~top, act)))
    return pd.DataFrame(rows)


def _pair3(lh, lb, tp_keep: np.ndarray, pair: str, sample: str) -> dict:
    a, b = lh[tp_keep], lb[tp_keep]
    d, n = a - b, int(tp_keep.sum())
    lag = S.nw_lag(n)
    sig, qb = S.sigma_lr(d, lag), float(b.mean())
    o = dict(pair=pair, sample=sample, n=n, lag=lag, qlike_base=qb, delta_pct_obs=100.0 * float(d.mean()) / qb, sd_d=float(d.std(ddof=1)), sigma_lr=sig, se_hac=sig / np.sqrt(n),
             rho1=float(np.corrcoef(d[:-1], d[1:])[0, 1]), n_eff=float(n * d.var(ddof=1) / sig ** 2), halfwidth90_pct=100.0 * Z90 * sig / np.sqrt(n) / qb)
    for h in TARGETS:
        o["n_req_%g" % h] = int(np.ceil((100.0 * Z90 * sig / (h * qb)) ** 2))
    return o


def t3(ls: dict, tp) -> pd.DataFrame:
    tp = pd.DatetimeIndex(tp)
    day, rows = np.asarray(tp == DAY), []
    for b in PAIRS:
        lh, lb = np.asarray(ls[DRE], float), np.asarray(ls[b], float)
        rows += [_pair3(lh, lb, np.ones(len(tp), bool), "DRe−%s" % b, "%d дат" % len(tp)), _pair3(lh, lb, ~day, "DRe−%s" % b, "без 24.02.2022 (%d)" % (len(tp) - 1))]
    return pd.DataFrame(rows)
