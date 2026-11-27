"""T1 цикл 5 (h = 22): таблицы dev из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C5/). Правило — `t1.rules` (карточка C5_CARD разд. 3, без изменений; Холм m = 2);
условие 6 — по худшему из двух контролей (уровень L, сдвиг S). Сборка только читает ряды; пишет только write_dev()."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats
from models_v2.gl3v.t1 import engine, rules
from models_v2.gl3v.t1c5 import c5_spec as S

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C5"
DEV = tuple(range(2017, 2022))
COND = ("c1_size", "c2_years", "c3_tickers", "c4_dm", "c5_plateau", "c6_control")
REFS = {"B0": "T1-C2-B0", "K6x0": "T1-C2-K6x0", "HARC": "T1-C3B-HARC"}
TARGET = 0.900  # цель М17 full HAR-J h = 22 (Ж-313 п. 6)


def ev(id: str, draw: int | None = None) -> pd.DataFrame:
    stem = f"{id}_h{S.H}" if draw is None else f"{id}_d{draw:02d}_h{S.H}"
    return engine.for_eval(pd.read_parquet(engine.OUT / f"{stem}.parquet"))


def frames_dev() -> dict:
    fr = {k: ev(v) for k, v in REFS.items()}
    fr.update({s: ev(S.PFX + s) for s in ("H1", "H2", "L1", "L2")})
    fr.update({f"{s}_{j:02d}": ev(S.PFX + s, j) for s in S.SHIFTED for j in range(S.K_DRAWS)})
    return fr


def ctrl_deltas(L: pd.DataFrame, c: str) -> list:
    q0 = float(evalq.d1(L, ["B0"]).iloc[0])
    names = [f"{c}_{j:02d}" for j in range(S.K_DRAWS)] if c in S.SHIFTED else [c]
    return [evalq.rel_adv(float(evalq.d1(L, [n]).iloc[0]), q0) for n in names]


def ctrl_summary(deltas, d_h: float) -> dict:
    d = np.asarray(deltas, dtype=float)
    return {"mean": float(d.mean()), "median": float(np.median(d)), "q90": float(np.quantile(d, 0.9)), "min": float(d.min()), "max": float(d.max()), "n_draws": len(d),
            "n_ge_half": int((d >= S.CTRL_SHARE * d_h).sum()), "p_perm": float((1 + (d >= d_h).sum()) / (1 + len(d)))}


def pick(rows: pd.DataFrame):
    """Из принятых — самая простая в пределах 0,5 п.п. Δ от лучшей (порядок S.SIMPLE); None — ни одна не принята."""
    ok = rows[rows["accepted"]]
    if ok.empty:
        return None
    cand = set(ok[ok["delta"] >= ok["delta"].max() - 0.5]["hyp"])
    return next(v for v in S.SIMPLE if v in cand)


def stage_rows(L: pd.DataFrame) -> tuple:
    """Строки гипотез против B0 (метрики, Холм по m = 2, контроли L и S), решение; ctrl_* — по контролю, решает худший."""
    hs = list(S.HYP)
    ms = {s: rules.metrics(L, "B0", s, S.H) for s in hs}
    ph = stats.holm(np.array([ms[s]["p1"] for s in hs]))
    rows, ctl = [], []
    for s, pa in zip(hs, ph):
        cs = {c: ctrl_summary(ctrl_deltas(L, c), ms[s]["delta"]) for c in S.CTRL[s]}
        worst = max(cs.values(), key=lambda v: v["mean"])["mean"]
        c = rules.conditions(ms[s], float(pa), worst, None)
        rows.append({"hyp": s, "h": S.H, "base": "B0", **{k: v for k, v in ms[s].items() if k not in ("year_delta", "t_nw", "p1_rev")}, "p_holm": float(pa), "ctrl_worst": worst,
                     "ctrl_share_pct": 100 * worst / ms[s]["delta"] if ms[s]["delta"] else float("nan"), **{k: c[k] for k in COND}, "path": c["path"], "accepted": bool(c["accepted"]),
                     "failed": ";".join(k for k in COND if not c[k])})
        ctl += [{"hyp": s, "ctrl": k, **v} for k, v in cs.items()]
    return pd.DataFrame(rows), pd.DataFrame(ctl), ms


def years_table(ms: dict) -> pd.DataFrame:
    return pd.DataFrame([{"hyp": s, **{str(y): v for y, v in ms[s]["year_delta"].items()}} for s in ms])


def neigh_table(L: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in ("K6x0", "HARC", "H1", "H2", "L1", "L2"):
        m = rules.metrics(L, "B0", a, S.H)
        rows.append({"base": "B0", "alt": a, **{k: m[k] for k in ("Qa", "Qb", "delta", "better_years", "worst_pct", "ticker_better", "p1")}})
    return pd.DataFrame(rows)


def m17_rows(L: pd.DataFrame, names: list) -> pd.DataFrame:
    M, D = m17.m17(m17.per_ticker(L, names, DEV)), evalq.d1(L, names, DEV)
    return pd.DataFrame({"series": names, "M17": [M[n] for n in names], "D1": [D[n] for n in names]})


def slope_table() -> pd.DataFrame:
    """Анализ dev (до карточки): наклон ln y на ln f ряда B0, внутри бумаги и с общим свободным членом, по годам и по всему dev."""
    b = pd.read_parquet(engine.OUT / f"{S.REF}_h{S.H}.parquet")
    b = b[b["date"].dt.year >= 2017].assign(x=lambda d: np.log(d["f"]), z=lambda d: np.log(d["y"]))

    def sl(d: pd.DataFrame, within: bool) -> float:
        g = d.groupby("ticker") if within else None
        x = d["x"] - (g["x"].transform("mean") if within else d["x"].mean())
        z = d["z"] - (g["z"].transform("mean") if within else d["z"].mean())
        return float((x * z).sum() / (x * x).sum())
    rows = [{"period": str(y), "slope_within": sl(d, True), "slope_pooled": sl(d, False)} for y, d in b.groupby(b["date"].dt.year)]
    return pd.DataFrame(rows + [{"period": "dev", "slope_within": sl(b, True), "slope_pooled": sl(b, False)}])


def full_ref() -> pd.DataFrame:
    """Справка (в выборе не участвует): М17 и D1 full 2017–2025 FINAL h = 22."""
    L = evalq.align({"FINAL": engine.for_eval(pd.read_parquet(engine.OUT / f"{S.FULL_REF}_h{S.H}.parquet"))})
    years = tuple(range(2017, 2026))
    M, D = m17.m17(m17.per_ticker(L, ["FINAL"], years)), evalq.d1(L, ["FINAL"], years)
    return pd.DataFrame({"series": ["FINAL"], "M17_full": [M["FINAL"]], "D1_full": [D["FINAL"]], "target_M17": [TARGET]})


def build_dev() -> dict:
    """Все CSV dev, decision.json и meta.json как {файл: текст}; только читает ряды."""
    L = evalq.align(frames_dev())
    st, ct, ms = stage_rows(L)
    draws = pd.DataFrame([{"ctrl": c, "draw": j, "delta_vs_B0": d} for c in ("L1", "L2", "S1", "S2") for j, d in enumerate(ctrl_deltas(L, c))])
    dec = {"selected": pick(st), "h": S.H, "hyp": {r.hyp: {"accepted": bool(r.accepted), "failed": r.failed, "delta": r.delta, "p_holm": r.p_holm, "ctrl_worst": r.ctrl_worst} for r in st.itertuples()}}
    meta = {"D1_B0": float(evalq.d1(L, ["B0"]).iloc[0]), "n_rows": len(L)}
    return {"dev_stage.csv": st.to_csv(index=False), "dev_ctrl.csv": ct.to_csv(index=False), "dev_years.csv": years_table(ms).to_csv(index=False), "dev_neigh.csv": neigh_table(L).to_csv(index=False),
            "dev_draws.csv": draws.to_csv(index=False), "dev_m17.csv": m17_rows(L, ["B0", "K6x0", "HARC", "H1", "H2", "L1", "L2"]).to_csv(index=False), "dev_slope.csv": slope_table().to_csv(index=False),
            "full_ref.csv": full_ref().to_csv(index=False), "decision.json": json.dumps(dec, indent=1, ensure_ascii=False), "meta.json": json.dumps(meta, indent=1)}


def write_dev() -> None:
    for name, text in build_dev().items():
        (DOCS / name).write_text(text)
