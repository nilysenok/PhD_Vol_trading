"""T1 упрощение h = 5 (U5): таблицы из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C4/, префикс u5_). Правило (10) — карточка U5_CARD, разд. 2.
КЛ1 — `kal.pit.factor` (импорт одного самодостаточного модуля; вариант КЛ1 не меняется). Только читает; пишет write()."""
from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from models_v2.gl3v.common import data, evalq, m17, stats
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine, c2_feat, c2_spec
from models_v2.gl3v.t1c3 import c3_feat, c3_spec
from models_v2.gl3v.t1c4 import u5_engine as E

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C4"
KAL_FULL = engine.ROOT / "docs/otchety/gl3v/KAL/KAL_FULL.csv"
H = 5
GOAL = 0.740  # цель М17 HAR-J h = 5 (Ж-312/Ж-313)
P_DEV = 0.05  # правило (10): простая не хуже точной на dev при p «точная лучше» ≥ 0,05
MAX_WORSE = 1.02  # рекомендованная — простая, если её М17 full хуже точной не больше чем на 2 %
FULL_Y, DEV_Y = tuple(range(2017, 2026)), tuple(range(2017, 2022))
TOL_EQ = 1e-9


@dataclass(frozen=True)
class Var:
    key: str
    label: str
    dev: str
    full: str
    inputs: int  # число входных рядов (RV; RV и J)
    cfg: dict


VARS = (Var("FINAL", "HAR-J FINAL + КЛ1", "T1-C2-B0", "T1-FULL-FINAL", 2, c2_spec.B0),
        Var("K6x0", "K6x0 + КЛ1", "T1-C2-K6x0", E.PFX + "K6x0", 1, E.CFG),
        Var("HARC", "HAR-C + КЛ1", "T1-C3B-HARC", "T1-C3B-HARC-F", 2, c3_spec.HARC))
PRECISE = "HARC"  # наиболее точная — итог циклов, толкование (30)


def frame(id: str, cal: bool) -> pd.DataFrame:
    """Ряд в формате evalq с t⁺, годы ≥ 2017; cal — умножен на КЛ1 (закрытые пары t⁺ ≤ d по самому ряду, как в KAL)."""
    b = pd.read_parquet(engine.OUT / f"{id}_h{H}.parquet")
    fr = b[b["date"].dt.year >= 2017].rename(columns={"y": "rv", "t_plus": "tp"})[["date", "ticker", "rv", "f", "tp"]].reset_index(drop=True)
    return fr.assign(f=fr["f"].to_numpy() * pit.factor(fr, "KL1")) if cal else fr


def n_params(v: Var) -> int:
    """Столбцы признаков + 17 свободных членов бумаг (К5a); как в upr для HAR-J."""
    p = engine.panel("dev")
    X = c3_feat.build(p, c2_engine.cfg_full(v.cfg))[0] if v.cfg.get("jump") == "harc" else c2_feat.build(p, c2_engine.cfg_full(v.cfg))[0]
    return int(X.shape[1] + len(data.TICKERS))


def L_of(scope: str, cal: bool) -> pd.DataFrame:
    return evalq.align({v.key: frame(v.dev if scope == "dev" else v.full, cal)[["date", "ticker", "rv", "f"]] for v in VARS})


def m17_of(L: pd.DataFrame, years) -> dict:
    return m17.m17(m17.per_ticker(L, [v.key for v in VARS], years)).to_dict()


def dm_p1(L: pd.DataFrame, simple: str) -> float:
    """Односторонний p DM NW (лаг 4): «точная лучше простой» (stats.dm(base = простая, alt = точная))."""
    return float(stats.dm(L, simple, PRECISE, H)["nw"]["p1"])


def variants_table(par: dict) -> pd.DataFrame:
    Lf, Lfc, Ldc = L_of("full", False), L_of("full", True), L_of("dev", True)
    Mfr, Mfc, Mdc = m17_of(Lf, FULL_Y), m17_of(Lfc, FULL_Y), m17_of(Ldc, DEV_Y)
    D1f, D1c = evalq.d1(Lf, [v.key for v in VARS], FULL_Y), evalq.d1(Lfc, [v.key for v in VARS], FULL_Y)
    rows = []
    for v in VARS:
        rows.append({"key": v.key, "label": v.label, "params": par[v.key], "inputs": v.inputs, "M17_full_raw": Mfr[v.key], "M17_full_KL1": Mfc[v.key], "D1_full_raw": D1f[v.key], "D1_full_KL1": D1c[v.key],
                     "M17_dev_KL1": Mdc[v.key], "vs_precise_full_pct": evalq.rel_adv(Mfc[v.key], Mfc[PRECISE]),
                     "p1_dev_precise_better": None if v.key == PRECISE else dm_p1(Ldc[Ldc["year"].isin(DEV_Y)], v.key),
                     "p1_full_precise_better": None if v.key == PRECISE else dm_p1(Lfc[Lfc["year"].isin(FULL_Y)], v.key)})
    return pd.DataFrame(rows)


def decide(t: pd.DataFrame) -> dict:
    """Правило (10) карточки U5: кандидаты строго проще точной по (параметры, входные ряды); первый по этому порядку, прошедший цель и dev, — простая; иначе простая = точная."""
    t = t.set_index("key")
    order = sorted((k for k in t.index if (t.loc[k, "params"], t.loc[k, "inputs"]) < (t.loc[PRECISE, "params"], t.loc[PRECISE, "inputs"])), key=lambda k: (t.loc[k, "params"], t.loc[k, "inputs"]))
    checks = {k: {"ok_goal": bool(t.loc[k, "M17_full_KL1"] <= GOAL), "ok_dev": bool(t.loc[k, "p1_dev_precise_better"] >= P_DEV)} for k in order}
    simple = next((k for k in order if all(checks[k].values())), PRECISE)
    ratio = float(t.loc[simple, "M17_full_KL1"] / t.loc[PRECISE, "M17_full_KL1"])
    return {"precise": PRECISE, "simple": simple, "recommended": simple if ratio <= MAX_WORSE else PRECISE, "ratio": ratio, "candidates": order, "checks": checks, "goal": GOAL}


def robust_table() -> pd.DataFrame:
    L = L_of("full", True)
    r = m17.robust(L[L["year"].isin(FULL_Y)], [v.key for v in VARS], FULL_Y, base=PRECISE, tol=TOL_EQ)
    return pd.DataFrame([{"key": k, "m17": x["m17"], "median": x["median"], "max": x["max"], "max_ticker": x["max_ticker"], "loto_range": x["loto"]["range"],
                          **{f"crisis {lab}": v for lab, v in x["crisis"].items()}, "n_impr": x["n_impr"], "n_worse": x["n_worse"], "n_eq": x["n_eq"]} for k, x in r.items()])


def years_table() -> pd.DataFrame:
    L = L_of("full", True)
    yr, _ = m17.m17_by_year(L, [v.key for v in VARS], FULL_Y)
    return yr.reset_index().rename(columns={"index": "year"})


def gate_kal() -> dict:
    """Сверка воспроизведения: М17 full FINAL + КЛ1 и HAR-C + КЛ1 против `KAL_FULL.csv`; разность по модулю."""
    k = pd.read_csv(KAL_FULL)
    k = k[(k["h"] == H) & (k["variant"] == "KL1")].set_index("model")["M17"]
    M = m17_of(L_of("full", True), FULL_Y)
    return {"FINAL": abs(M["FINAL"] - float(k["HARJ"])), "HARC": abs(M["HARC"] - float(k["HARC"]))}


def build() -> dict:
    par = {v.key: n_params(v) for v in VARS}
    t = variants_table(par)
    dec = decide(t)
    return {"u5_variants.csv": t.to_csv(index=False), "u5_robust.csv": robust_table().to_csv(index=False), "u5_years.csv": years_table().to_csv(index=False),
            "u5_decision.json": json.dumps({**dec, "gate_kal_abs_diff": gate_kal()}, indent=1, ensure_ascii=False)}


def write() -> None:
    for name, text in build().items():
        (DOCS / name).write_text(text)
