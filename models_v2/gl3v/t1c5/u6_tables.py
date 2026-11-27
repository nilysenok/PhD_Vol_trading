"""T1 упрощение h = 1 (U6): таблицы из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C5/, префикс u6_). Правило (10) — карточка U6_CARD, разд. 2.
Кандидаты: HAR-J FINAL (точная) и K6x0 (HAR на RV без блока скачков); ряды уже посчитаны (`T1-FULL-FINAL`, `T1U.K6x0`, dev `T1-C2-*`), новых расчётов нет.
Калибровка — `kal.pit.factor` (импорт); вариант КЛ — выбор dev из `KAL_OSN.csv`, строка HARJ h = 1. Только читает; пишет write()."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data, evalq, m17, stats
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine, c2_feat, c2_spec

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C5"
KAL_OSN = engine.ROOT / "docs/otchety/gl3v/KAL/KAL_OSN.csv"
UDIR = engine.ROOT / "data/regen/gl3v/U"
H = 1
GOAL = 0.480  # цель М17 HAR-J h = 1 (Ж-312/Ж-313)
P_DEV = 0.05
MAX_WORSE = 1.02
FULL_Y, DEV_Y = tuple(range(2017, 2026)), tuple(range(2017, 2022))
PRECISE = "FINAL"


@dataclass(frozen=True)
class Var:
    key: str
    label: str
    dev: Path
    full: Path
    inputs: int
    cfg: dict


VARS = (Var("FINAL", "HAR-J FINAL", engine.OUT / "T1-C2-B0_h1.parquet", engine.OUT / "T1-FULL-FINAL_h1.parquet", 2, c2_spec.B0),
        Var("K6x0", "K6x0", engine.OUT / "T1-C2-K6x0_h1.parquet", UDIR / "T1U.K6x0_h1.parquet", 1, {**c2_spec.B0, "jump": "none"}))


def kl_variant() -> str:
    k = pd.read_csv(KAL_OSN)
    return str(k[(k["model"] == "HARJ") & (k["h"] == H)]["selected"].iloc[0])


def frame(path: Path, cal: bool) -> pd.DataFrame:
    b = pd.read_parquet(path)
    fr = b[b["date"].dt.year >= 2017].rename(columns={"y": "rv", "t_plus": "tp"})[["date", "ticker", "rv", "f", "tp"]].reset_index(drop=True)
    return fr.assign(f=fr["f"].to_numpy() * pit.factor(fr, kl_variant())) if cal else fr


def n_params(v: Var) -> int:
    """Столбцы признаков + 17 свободных членов бумаг (К5a); как в U5 и upr."""
    return int(c2_feat.build(engine.panel("dev"), c2_engine.cfg_full(v.cfg))[0].shape[1] + len(data.TICKERS))


def L_of(scope: str, cal: bool) -> pd.DataFrame:
    return evalq.align({v.key: frame(v.dev if scope == "dev" else v.full, cal)[["date", "ticker", "rv", "f"]] for v in VARS})


def m17_of(L: pd.DataFrame, years) -> dict:
    return m17.m17(m17.per_ticker(L, [v.key for v in VARS], years)).to_dict()


def variants_table(par: dict) -> pd.DataFrame:
    Lf, Lfc, Ldc = L_of("full", False), L_of("full", True), L_of("dev", True)
    Mfr, Mfc, Mdc = m17_of(Lf, FULL_Y), m17_of(Lfc, FULL_Y), m17_of(Ldc, DEV_Y)
    D1c = evalq.d1(Lfc, [v.key for v in VARS], FULL_Y)
    rows = []
    for v in VARS:
        p = lambda L, yrs: None if v.key == PRECISE else float(stats.dm(L[L["year"].isin(yrs)], v.key, PRECISE, H)["nw"]["p1"])  # «точная лучше простой»
        rows.append({"key": v.key, "label": v.label, "params": par[v.key], "inputs": v.inputs, "M17_full_raw": Mfr[v.key], "M17_full_KL": Mfc[v.key], "D1_full_KL": D1c[v.key], "M17_dev_KL": Mdc[v.key],
                     "vs_precise_full_pct": evalq.rel_adv(Mfc[v.key], Mfc[PRECISE]), "p1_dev_precise_better": p(Ldc, DEV_Y), "p1_full_precise_better": p(Lfc, FULL_Y)})
    return pd.DataFrame(rows)


def decide(t: pd.DataFrame) -> dict:
    """Правило (10) карточки U6: кандидаты строго проще точной по (параметры, входные ряды); первый, прошедший цель и dev, — простая; иначе простая = точная."""
    t = t.set_index("key")
    pk = (t.loc[PRECISE, "params"], t.loc[PRECISE, "inputs"])
    order = sorted((k for k in t.index if (t.loc[k, "params"], t.loc[k, "inputs"]) < pk), key=lambda k: (t.loc[k, "params"], t.loc[k, "inputs"]))
    checks = {k: {"ok_goal": bool(t.loc[k, "M17_full_KL"] <= GOAL), "ok_dev": bool(t.loc[k, "p1_dev_precise_better"] >= P_DEV)} for k in order}
    simple = next((k for k in order if all(checks[k].values())), PRECISE)
    ratio = float(t.loc[simple, "M17_full_KL"] / t.loc[PRECISE, "M17_full_KL"])
    return {"precise": PRECISE, "simple": simple, "recommended": simple if ratio <= MAX_WORSE else PRECISE, "ratio": ratio, "candidates": order, "checks": checks, "goal": GOAL, "kl": kl_variant()}


def robust_table() -> pd.DataFrame:
    L = L_of("full", True)
    r = m17.robust(L[L["year"].isin(FULL_Y)], [v.key for v in VARS], FULL_Y, base=PRECISE, tol=1e-9)
    return pd.DataFrame([{"key": k, "m17": x["m17"], "median": x["median"], "max": x["max"], "max_ticker": x["max_ticker"], "loto_range": x["loto"]["range"],
                          **{f"crisis {lab}": v for lab, v in x["crisis"].items()}, "n_impr": x["n_impr"], "n_worse": x["n_worse"], "n_eq": x["n_eq"]} for k, x in r.items()])


def gate_kal() -> dict:
    """Сверка воспроизведения: М17 full FINAL + КЛ против `KAL_FULL.csv` (строка HARJ h = 1, выбранный вариант)."""
    k = pd.read_csv(KAL_OSN)
    k = k[(k["model"] == "HARJ") & (k["h"] == H)].iloc[0]
    return {"FINAL": abs(m17_of(L_of("full", True), FULL_Y)["FINAL"] - float(k["M17_full"]))}


def build() -> dict:
    t = variants_table({v.key: n_params(v) for v in VARS})
    return {"u6_variants.csv": t.to_csv(index=False), "u6_robust.csv": robust_table().to_csv(index=False),
            "u6_decision.json": json.dumps({**decide(t), "gate_kal_abs_diff": gate_kal()}, indent=1, ensure_ascii=False)}


def write() -> None:
    for name, text in build().items():
        (DOCS / name).write_text(text)
