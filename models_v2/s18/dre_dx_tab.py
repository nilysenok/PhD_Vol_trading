"""DRe, раздел DX (Ж-304): таблицы T1–T5 разведочного разбора — чистые функции на массивах дневных потерь, ничего не читают и не пишут.
Статус: разведочный разбор, на изученной истории, выбор после просмотра.
Обозначения: a = ln F_DRe − ln F_W9, b = ln F_DRr − ln F_W9; d_t = L(W9) − L(DRe) (плюс — DRe помогает), e_t = L(W9) − L(DRr);
вклад группы g в Δ % = 100·Σ_{t∈g}(L_DRe − L_W9)/(n·Q_W9), n — все 2198 дат, Q_W9 — средняя потеря W9 по всем датам; Σ вкладов по группам = Δ % всего (тождество).
Величина поправки в %: 100·|e^a − 1| (относительное изменение прогноза).
Публичное API: `ctx(ls, tp, F, fe) -> dict`; `t1(c)`, `t2(c)`, `t3(c)`, `t4(c, lab)`, `t5(c, t4rows, lab)`; `identity(c, tabs) -> dict(имя -> max |Σ − Δ|)`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import dre_dx_feat as FE

SPLIT = pd.Timestamp("2022-01-01")
DIRS = (("up", "повышение (a>0)"), ("down", "снижение (a<0)"), ("zero", "неактивно (a=0)"))


def ctx(L0, Le, Lr, rv, F0, Fe, Fr, tp) -> dict:
    n, tp = len(L0), pd.DatetimeIndex(tp)
    a, b = np.log(Fe / F0), np.log(Fr / F0)
    sg = np.sign(Fe - F0).astype(int)
    return dict(n=n, q0=float(np.mean(L0)), L0=L0, Le=Le, Lr=Lr, rv=rv, F0=F0, a=a, b=b, sg=sg, tp=tp, year=np.asarray(tp.year), late=np.asarray(tp >= SPLIT),
                absa=100.0 * np.abs(np.exp(a) - 1.0), d=L0 - Le, e=L0 - Lr, dpct=100.0 * float(np.mean(Le - L0)) / float(np.mean(L0)))


def pp(c: dict, m, which: str = "e") -> float:
    """Вклад дат m в Δ % к W9: DRe (`e`) или DRr (`r`)."""
    L = c["Le"] if which == "e" else c["Lr"]
    return 100.0 * float(np.sum((L - c["L0"])[m])) / (c["n"] * c["q0"])


def _grp(c: dict, m, **kw) -> dict:
    k = int(m.sum())
    nan = float("nan")
    act = m & (c["sg"] != 0)
    return dict(**kw, n=k, n_active=int(act.sum()), mean_abs_pct=float(c["absa"][act].mean()) if act.any() else nan, med_abs_pct=float(np.median(c["absa"][act])) if act.any() else nan,
                share_d_pos=float((c["d"][m] > 0).mean()) if k else nan, share_d_pos_active=float((c["d"][act] > 0).mean()) if act.any() else nan,
                share_e_pos=float((c["e"][m] > 0).mean()) if k else nan, q_w9=float(c["L0"][m].mean()) if k else nan, q_dre=float(c["Le"][m].mean()) if k else nan,
                q_drr=float(c["Lr"][m].mean()) if k else nan, contrib_dre=pp(c, m, "e"), contrib_drr=pp(c, m, "r"))


def _dmask(c: dict, key: str):
    return {"up": c["sg"] > 0, "down": c["sg"] < 0, "zero": c["sg"] == 0}[key]


def t1(c: dict) -> pd.DataFrame:
    rows = []
    for per in ["all"] + sorted(set(int(y) for y in c["year"])):
        pm = np.ones(c["n"], bool) if per == "all" else c["year"] == per
        for key, name in DIRS + (("all", "все"),):
            rows.append(_grp(c, pm & (np.ones(c["n"], bool) if key == "all" else _dmask(c, key)), period=str(per), group=name))
    return pd.DataFrame(rows)


def t2(c: dict) -> pd.DataFrame:
    act = c["sg"] != 0
    ed = np.quantile(c["absa"][act], [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(ed, c["absa"], side="left") + 1                      # 1…5 по границам |a| среди активных дат
    lo, hi = np.r_[c["absa"][act].min(), ed], np.r_[ed, c["absa"][act].max()]
    rows = []
    for k in range(1, 6):
        for key, name in DIRS[:2]:
            rows.append(_grp(c, act & (q == k) & _dmask(c, key), quintile=k, direction=name, lo_abs_pct=float(lo[k - 1]), hi_abs_pct=float(hi[k - 1])))
    return pd.DataFrame(rows)


def t3(c: dict) -> pd.DataFrame:
    if (c["rv"] == c["F0"]).any():
        raise SystemExit("T3: RV_t⁺ = W9 на некоторой дате — знак исхода не определён")
    hi = c["rv"] > c["F0"]
    return pd.DataFrame([_grp(c, _dmask(c, key) & (hi if o else ~hi), direction=name, outcome="RV выше W9" if o else "RV ниже W9")
                         for key, name in DIRS[:2] for o in (True, False)])


def t4(c: dict, lab: dict) -> pd.DataFrame:
    rows = []
    for f in FE.FEATURES:
        for v in FE.LABELS[f]:
            m = lab[f] == v
            if m.any():
                g = _grp(c, m, feature=f, value=v)
                rows.append({k: g[k] for k in ("feature", "value", "n", "n_active", "share_d_pos", "share_d_pos_active", "q_w9", "q_dre", "q_drr", "contrib_dre", "contrib_drr")})
        if sum(int((lab[f] == v).sum()) for v in FE.LABELS[f]) != c["n"]:
            raise SystemExit("T4: значения признака %s не покрывают все даты" % f)
    return pd.DataFrame(rows)


def t5(c: dict, lab: dict) -> pd.DataFrame:
    """Потолок разведки: DRe выключена (F = W9 либо F = DRr) в группах признака, где вклад в Δ % положителен (DRe увеличивает ошибку). Выбор групп — после просмотра (на всей истории).
    Честная половина: группы выбраны только по датам t⁺ < 2022-01-01, эффект — на t⁺ ≥ 2022 (вклад выключенных групп с обратным знаком, п.п. полного Δ %)."""
    rows = []
    for f in FE.FEATURES:
        gs = [(v, lab[f] == v) for v in FE.LABELS[f] if (lab[f] == v).any()]
        full = [v for v, m in gs if pp(c, m) > 0]
        half = [v for v, m in gs if pp(c, m & ~c["late"]) > 0]
        mf, mh = np.isin(lab[f], full), np.isin(lab[f], half)
        rows.append(dict(feature=f, disabled_all="; ".join(full), n_disabled=int(mf.sum()), delta_pct_dre=c["dpct"], delta_pct_off_to_w9=c["dpct"] - pp(c, mf),
                         delta_pct_off_to_drr=c["dpct"] - pp(c, mf) + pp(c, mf, "r"), disabled_half="; ".join(half), n_disabled_half=int(mh.sum()),
                         oos_contrib_dre_2022plus=pp(c, c["late"]), oos_dDelta_off_to_w9=0.0 - pp(c, mh & c["late"]), oos_dDelta_off_to_drr=0.0 - pp(c, mh & c["late"]) + pp(c, mh & c["late"], "r"),
                         status="потолок: группы выбраны после просмотра на изученной истории; не тест, не кандидат; honest-half — колонки oos_*"))
    return pd.DataFrame(rows)


def identity(c: dict, tabs: dict) -> dict:
    """max |Σ вкладов − Δ %| по таблицам (DRe и DRr), годам и признакам."""
    tot_e, tot_r = c["dpct"], 100.0 * float(np.mean(c["Lr"] - c["L0"])) / c["q0"]
    out = {}
    t1_ = tabs["t1"]
    for per, g in t1_[t1_["group"] != "все"].groupby("period"):
        ref = t1_[(t1_["period"] == per) & (t1_["group"] == "все")].iloc[0]
        out["T1 %s" % per] = max(abs(g["contrib_dre"].sum() - ref["contrib_dre"]), abs(g["contrib_drr"].sum() - ref["contrib_drr"]))
    ally = t1_[(t1_["period"] != "all") & (t1_["group"] == "все")]
    out["T1 годы"] = max(abs(ally["contrib_dre"].sum() - tot_e), abs(ally["contrib_drr"].sum() - tot_r))
    for k in ("t2", "t3"):
        out[k.upper()] = max(abs(tabs[k]["contrib_dre"].sum() - tot_e), abs(tabs[k]["contrib_drr"].sum() - tot_r))
    for f, g in tabs["t4"].groupby("feature"):
        out["T4 %s" % f] = max(abs(g["contrib_dre"].sum() - tot_e), abs(g["contrib_drr"].sum() - tot_r))
    out["T1 all"] = max(abs(t1_[(t1_["period"] == "all") & (t1_["group"] == "все")].iloc[0]["contrib_dre"] - tot_e), 0.0)
    return out
