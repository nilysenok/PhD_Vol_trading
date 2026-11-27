"""T1 цикл 3B: таблицы dev и full из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C3B/). Правило выбора — t1.rules (карточка цикла 3, без изменений);
единственное отличие — условие 6 считается по распределению 20 сдвигов блока C. Сборка только читает ряды; пишет только write_*."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats
from models_v2.gl3v.t1 import engine, rules
from models_v2.gl3v.t1c3 import c3_feat
from models_v2.gl3v.t1c3b import cb_engine, cb_spec as S

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C3B"
DEV = tuple(range(2017, 2022))
FULLY = tuple(range(2017, 2026))
COND = ("c1_size", "c2_years", "c3_tickers", "c4_dm", "c5_plateau", "c6_control")
DRAWS = [f"CB{j:02d}" for j in range(S.K_DRAWS)]


def ev(id: str, h: int, draw: int | None = None) -> pd.DataFrame:
    stem = f"{id}_h{h}" if draw is None else f"{id}_d{draw:02d}_h{h}"
    return engine.for_eval(pd.read_parquet(engine.OUT / f"{stem}.parquet"))


def frames_dev(h: int) -> dict:
    """Ряды dev одного h: опоры (чтение), прежние версии контроля (чтение), HAR-C цикла 3 (сверка), HAR-C и 20 реализаций контроля цикла 3B."""
    fr = {k: ev(v, h) for k, v in S.REFS.items()}
    fr.update({k: ev(v, h) for k, v in S.OLD.items()})
    fr["HARC_c3"] = ev(S.OLD_HARC, h)
    fr["HARC"] = ev(S.PFX + "HARC", h)
    fr.update({n: ev(S.PFX + "CB", h, j) for j, n in enumerate(DRAWS)})
    return fr


def ctrl_stat(deltas) -> float:
    """Оценка контроля по всему распределению реализаций (не по одной точке): среднее Δ. Объявлено в карточке до счёта."""
    return float(np.mean(deltas))


def perm_p(deltas, d_harc: float) -> float:
    """p по перестановкам (сдвигам): доля реализаций контроля с Δ не меньше Δ HAR-C, с поправкой +1 (включая сам HAR-C)."""
    d = np.asarray(deltas, dtype=float)
    return float((1 + (d >= d_harc).sum()) / (1 + len(d)))


def ctrl_summary(deltas, d_harc: float) -> dict:
    d = np.asarray(deltas, dtype=float)
    return {"ctrl_mean": ctrl_stat(d), "ctrl_median": float(np.median(d)), "ctrl_q90": float(np.quantile(d, 0.9)), "ctrl_min": float(d.min()),
            "ctrl_max": float(d.max()), "n_draws": len(d), "n_ge_half": int((d >= S.CTRL_SHARE * d_harc).sum()), "p_perm": perm_p(d, d_harc)}


def decide(m: dict, ctrl_delta: float) -> dict:
    c = rules.conditions(m, m["p1"], ctrl_delta, None)
    return {**c, "failed": [k for k in COND if not c[k]]}


def stage_row(L: pd.DataFrame, h: int) -> tuple:
    """Строка HAR-C против B0, решение при основном контроле (20 сдвигов) и при прежних версиях (C-HARC-sh, C-K6d-sh)."""
    m = rules.metrics(L, "B0", "HARC", h)
    q0 = float(evalq.d1(L, ["B0"]).iloc[0])
    deltas = [evalq.rel_adv(float(evalq.d1(L, [n]).iloc[0]), q0) for n in DRAWS]
    cs = ctrl_summary(deltas, m["delta"])
    old = {k: rules.metrics(L, "B0", k, h)["delta"] for k in S.OLD}
    d, d_old = decide(m, cs["ctrl_mean"]), {k: decide(m, v) for k, v in old.items()}
    share = lambda x: 100 * x / m["delta"] if m["delta"] else float("nan")
    row = {"h": h, "base": "B0", **{k: v for k, v in m.items() if k not in ("year_delta", "t_nw", "p1_rev")}, **cs,
           "ctrl_share_pct": share(cs["ctrl_mean"]), **{f"old_{k}_delta": v for k, v in old.items()},
           **{f"old_{k}_share_pct": share(v) for k, v in old.items()},
           **{k: d[k] for k in COND}, "path": d["path"], "accepted": d["accepted"], "failed": ";".join(d["failed"]),
           **{f"old_{k}_accepted": d_old[k]["accepted"] for k in old}}
    dec = {"accepted": bool(d["accepted"]), "failed": d["failed"], "delta": m["delta"], "p1": m["p1"], "ctrl_mean": cs["ctrl_mean"], "p_perm": cs["p_perm"],
           "old": {k: {"accepted": bool(d_old[k]["accepted"]), "failed": d_old[k]["failed"], "delta": old[k]} for k in old}}
    return row, dec, deltas


def neighbors(L: pd.DataFrame, h: int) -> pd.DataFrame:
    """Δ против базы: HAR-C и контроли против B0; HAR-C против K6x0 (вклад замены RV на C; база без проверяемого блока, п. 2 в)."""
    rows = []
    for b, a in [("B0", n) for n in ("K6x0", "C-K6d-sh", "C-HARC-sh", "HARC")] + [("K6x0", "HARC")]:
        m = rules.metrics(L, b, a, h)
        rows.append({"h": h, "base": b, "alt": a, **{k: m[k] for k in ("Qa", "Qb", "delta", "better_years", "worst_pct", "ticker_better", "p1")}})
    return pd.DataFrame(rows)


def m17_rows(L: pd.DataFrame, names: list, years, h: int) -> pd.DataFrame:
    T = m17.per_ticker(L, names, years)
    M, D = m17.m17(T), evalq.d1(L, names, years)
    return pd.DataFrame({"h": h, "series": names, "M17": [M[n] for n in names], "D1": [D[n] for n in names]})


def lags_table(scope: str = "dev") -> pd.DataFrame:
    p = engine.panel(scope)
    lags = cb_engine.lags_of(scope)
    n = {t: len(ix) for t, ix in p.groupby("ticker", sort=False).indices.items()}
    return pd.DataFrame([{"ticker": t, "draw": j, "lag": int(v[j])} for t, v in lags.items() for j in range(len(v))])


def build_dev() -> dict:
    """CSV dev по h = 5, 22, decision.json, meta.json как {файл: текст}; только читает ряды."""
    out = {k: [] for k in ("stage", "draws", "neigh", "m17")}
    dec, meta = {}, {}
    names = ["B0", "K0", "K6x0", "HARC", "C-HARC-sh", "C-K6d-sh"]
    for h in S.H2:
        L = evalq.align(frames_dev(h))
        row, dec[str(h)], deltas = stage_row(L, h)
        out["stage"].append(row)
        q0 = float(evalq.d1(L, ["B0"]).iloc[0])
        out["draws"].append(pd.DataFrame({"h": h, "draw": range(len(DRAWS)), "D1": [float(evalq.d1(L, [n]).iloc[0]) for n in DRAWS], "delta_vs_B0": deltas, "D1_B0": q0}))
        out["neigh"].append(neighbors(L, h))
        out["m17"].append(m17_rows(L, names, DEV, h))
        a, b, c0 = frames_dev(h)["HARC"], frames_dev(h)["HARC_c3"], frames_dev(h)
        meta[str(h)] = {"harc_equals_c3_harc_bitwise": bool(a.equals(b)),
                        "k6x0_equals_b0_bitwise": bool(c0["K6x0"].equals(c0["B0"])),
                        "max_abs_dlnf_k6x0_vs_b0": float(np.abs(np.log(c0["K6x0"]["f"].to_numpy()) - np.log(c0["B0"]["f"].to_numpy())).max())}
    p = engine.panel("dev")
    meta["n_c_nonpositive_dev_panel_rows"] = c3_feat.n_c_nonpositive(p)
    files = {f"dev_{k}.csv": (pd.DataFrame(v) if k == "stage" else pd.concat(v, ignore_index=True)).to_csv(index=False) for k, v in out.items()}
    files["dev_lags.csv"] = lags_table().to_csv(index=False)
    files["decision.json"] = json.dumps(dec, indent=1, ensure_ascii=False)
    files["meta.json"] = json.dumps(meta, indent=1)
    return files


def write_dev() -> None:
    for name, text in build_dev().items():
        (DOCS / name).write_text(text)


def build_full(hs: list) -> dict:
    """Full для принятых h: М17 и D1 против FINAL (T1-FULL-FINAL) и К0, DM NW; просмотр (потолок)."""
    rows, dm = [], []
    for h in hs:
        L = evalq.align({"FINAL": engine.for_eval(pd.read_parquet(engine.OUT / f"T1-FULL-FINAL_h{h}.parquet")), "K0": engine.for_eval(pd.read_parquet(engine.OUT / f"T1-FULL-K0_h{h}.parquet")),
                         "HARC-F": ev(S.PFX + S.FULL_ID, h)})
        L = L[L["year"].isin(FULLY)]
        rows.append(m17_rows(L, ["FINAL", "K0", "HARC-F"], FULLY, h))
        for base in ("FINAL", "K0"):
            d = stats.dm(L, base, "HARC-F", h)["nw"]
            dm.append({"h": h, "base": base, "delta_D1": evalq.rel_adv(evalq.d1(L, ["HARC-F"], FULLY).iloc[0], evalq.d1(L, [base], FULLY).iloc[0]), "t_nw": d["t"], "p1": d["p1"]})
    return {"full_m17.csv": pd.concat(rows, ignore_index=True).to_csv(index=False), "full_dm.csv": pd.DataFrame(dm).to_csv(index=False)}


def write_full(hs: list) -> None:
    for name, text in build_full(hs).items():
        (DOCS / name).write_text(text)
