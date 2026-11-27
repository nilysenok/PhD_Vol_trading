"""T1 цикл 4 (h = 22): таблицы dev из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C4/). Правило — `t1.rules` (карточка C4_CARD разд. 3, без изменений);
условие 6 — по распределению реализаций контроля. Сборка только читает ряды; пишет только write_dev()."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats
from models_v2.gl3v.t1 import engine, rules
from models_v2.gl3v.t1c4 import c4_walk, c4_feat, c4_spec as S, c4_resid

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C4"
DEV = tuple(range(2017, 2022))
COND = ("c1_size", "c2_years", "c3_tickers", "c4_dm", "c5_plateau", "c6_control")
REFS = {"B0": "T1-C2-B0", "K6x0": "T1-C2-K6x0", "HARC": "T1-C3B-HARC"}
SIMPLE = ("H2", "H3", "H1")  # порядок простоты (карточка разд. 3)
TARGET = 0.900  # цель М17 full HAR-J h = 22 (Ж-313 п. 6)


def ev(id: str, draw: int | None = None) -> pd.DataFrame:
    stem = f"{id}_h{S.H}" if draw is None else f"{id}_d{draw:02d}_h{S.H}"
    return engine.for_eval(pd.read_parquet(engine.OUT / f"{stem}.parquet"))


def frames_dev() -> dict:
    fr = {k: ev(v) for k, v in REFS.items()}
    fr.update({s: ev(S.PFX + s) for s in ("H1", "H2", "H3", "C2")})
    fr.update({f"{s}_{j:02d}": ev(S.PFX + s, j) for s in S.SHIFTED for j in range(S.K_DRAWS)})
    return fr


def ctrl_summary(deltas, d_h: float) -> dict:
    d = np.asarray(deltas, dtype=float)
    return {"ctrl_mean": float(d.mean()), "ctrl_median": float(np.median(d)), "ctrl_q90": float(np.quantile(d, 0.9)), "ctrl_min": float(d.min()), "ctrl_max": float(d.max()),
            "n_draws": len(d), "n_ge_half": int((d >= S.CTRL_SHARE * d_h).sum()), "p_perm": float((1 + (d >= d_h).sum()) / (1 + len(d)))}


def ctrl_deltas(L: pd.DataFrame, c: str) -> list:
    q0 = float(evalq.d1(L, ["B0"]).iloc[0])
    names = [f"{c}_{j:02d}" for j in range(S.K_DRAWS)] if c in S.SHIFTED else [c]
    return [evalq.rel_adv(float(evalq.d1(L, [n]).iloc[0]), q0) for n in names]


def pick(rows: pd.DataFrame):
    """Из принятых — самая простая в пределах 0,5 п.п. Δ от лучшей (порядок SIMPLE); None — ни одна не принята."""
    ok = rows[rows["accepted"]]
    if ok.empty:
        return None
    cand = set(ok[ok["delta"] >= ok["delta"].max() - 0.5]["hyp"])
    return next(v for v in SIMPLE if v in cand)


def stage_rows(L: pd.DataFrame) -> tuple:
    """Строки гипотез против B0 (метрики, Холм по m = 3, контроль), решение."""
    hs = list(S.HYP)
    ms = {s: rules.metrics(L, "B0", s, S.H) for s in hs}
    ph = stats.holm(np.array([ms[s]["p1"] for s in hs]))
    rows = []
    for s, pa in zip(hs, ph):
        cd = ctrl_deltas(L, S.CTRL[s])
        cs = ctrl_summary(cd, ms[s]["delta"])
        c = rules.conditions(ms[s], float(pa), cs["ctrl_mean"], None)
        rows.append({"hyp": s, "h": S.H, "base": "B0", **{k: v for k, v in ms[s].items() if k not in ("year_delta", "t_nw", "p1_rev")}, "p_holm": float(pa), "ctrl": S.CTRL[s], **cs,
                     "ctrl_share_pct": 100 * cs["ctrl_mean"] / ms[s]["delta"] if ms[s]["delta"] else float("nan"),
                     **{k: c[k] for k in COND}, "path": c["path"], "accepted": bool(c["accepted"]), "failed": ";".join(k for k in COND if not c[k])})
    return pd.DataFrame(rows), ms


def years_table(L: pd.DataFrame, ms: dict) -> pd.DataFrame:
    return pd.DataFrame([{"hyp": s, **{str(y): v for y, v in ms[s]["year_delta"].items()}} for s in ms])


def neigh_table(L: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in ("K6x0", "HARC", "H1", "H2", "H3", "C2"):
        m = rules.metrics(L, "B0", a, S.H)
        rows.append({"base": "B0", "alt": a, **{k: m[k] for k in ("Qa", "Qb", "delta", "better_years", "worst_pct", "ticker_better", "p1")}})
    return pd.DataFrame(rows)


def m17_rows(L: pd.DataFrame, names: list) -> pd.DataFrame:
    T = m17.per_ticker(L, names, DEV)
    M, D = m17.m17(T), evalq.d1(L, names, DEV)
    return pd.DataFrame({"series": names, "M17": [M[n] for n in names], "D1": [D[n] for n in names]})


def full_ref() -> pd.DataFrame:
    """Справка (в выборе не участвует): М17 и D1 full 2017–2025 FINAL h = 22 — число, с которого цель 0,900 отсчитывается."""
    L = evalq.align({"FINAL": engine.for_eval(pd.read_parquet(engine.OUT / f"{S.FULL_REF}_h{S.H}.parquet"))})
    years = tuple(range(2017, 2026))
    M, D = m17.m17(m17.per_ticker(L, ["FINAL"], years)), evalq.d1(L, ["FINAL"], years)
    return pd.DataFrame({"series": ["FINAL"], "M17_full": [M["FINAL"]], "D1_full": [D["FINAL"]], "target_M17": [TARGET]})


def build_dev() -> dict:
    """Все CSV dev, decision.json и meta.json как {файл: текст}; только читает ряды и панель."""
    L = evalq.align(frames_dev())
    st, ms = stage_rows(L)
    q0 = float(evalq.d1(L, ["B0"]).iloc[0])
    draws = pd.DataFrame([{"ctrl": c, "draw": j, "delta_vs_B0": d} for c in S.CTRL.values() for j, d in enumerate(ctrl_deltas(L, c))])
    p = engine.panel("dev")
    _, ok = c4_feat.base(p)
    kap = c4_walk.kappa_steps(p, S.H, "dev", S.B0, ok)
    sel = pick(st)
    dec = {"selected": sel, "h": S.H, "hyp": {r.hyp: {"accepted": bool(r.accepted), "failed": r.failed, "delta": r.delta, "p_holm": r.p_holm, "ctrl_mean": r.ctrl_mean} for r in st.itertuples()}}
    meta = {"D1_B0": q0, "n_rows": len(L), "kappa": {str(k): v for k, v in kap.items()}}
    files = {"dev_stage.csv": st.to_csv(index=False), "dev_years.csv": years_table(L, ms).to_csv(index=False), "dev_neigh.csv": neigh_table(L).to_csv(index=False),
             "dev_draws.csv": draws.to_csv(index=False), "dev_m17.csv": m17_rows(L, ["B0", "K6x0", "HARC", "H1", "H2", "H3", "C2"]).to_csv(index=False),
             "full_ref.csv": full_ref().to_csv(index=False),
             "decision.json": json.dumps(dec, indent=1, ensure_ascii=False), "meta.json": json.dumps(meta, indent=1)}
    files.update(c4_resid.build())
    return files


def write_dev() -> None:
    for name, text in build_dev().items():
        (DOCS / name).write_text(text)
