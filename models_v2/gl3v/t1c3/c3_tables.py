"""T1 цикл 3: таблицы dev и full из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C3/). Правило выбора — t1.rules (цикл 1/2, без изменений).
Сборка только читает ряды; пишет только --write (`write_dev`, `write_full`)."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats
from models_v2.gl3v.t1 import engine, rules
from models_v2.gl3v.t1c3 import c3_feat, c3_spec as S

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C3"
DEV = tuple(range(2017, 2022))
FULLY = tuple(range(2017, 2026))  # годы D1/М17 full (evalq.YEARS_D1); 2026 — отдельно, в М17 и D1 не входит
CTRL_ID, HARC_ID = "C-HARC-sh", "HARC"
S_LAG = S.SHIFT
COND = ("c1_size", "c2_years", "c3_tickers", "c4_dm", "c5_plateau", "c6_control")


def ev(id: str, h: int) -> pd.DataFrame:
    return engine.for_eval(pd.read_parquet(engine.OUT / f"{id}_h{h}.parquet"))


def frames_dev(h: int) -> dict:
    """Ряды dev одного h: опоры цикла 2 (чтение) и ряды цикла 3. Имена без префиксов."""
    fr = {k: ev(v, h) for k, v in S.REFS.items()}
    fr[HARC_ID], fr[CTRL_ID] = ev(S.PFX + HARC_ID, h), ev(S.PFX + CTRL_ID, h)
    return fr


def decide(m: dict, ctrl_delta: float) -> dict:
    """Условия 1–6 для одного варианта, один вариант — p без Холма; плато — таблица соседей (None)."""
    c = rules.conditions(m, m["p1"], ctrl_delta, None)
    return {**c, "failed": [k for k in COND if not c[k]]}


def stage_row(L: pd.DataFrame, h: int) -> tuple:
    """Строка ступени HAR-C против B0 + решение при основном контроле и при буквальном контроле листа (C-K6d-sh)."""
    m = rules.metrics(L, "B0", HARC_ID, h)
    cd, cl = rules.metrics(L, "B0", CTRL_ID, h)["delta"], rules.metrics(L, "B0", "C-K6d-sh", h)["delta"]
    d, dl = decide(m, cd), decide(m, cl)
    row = {"h": h, "base": "B0", **{k: v for k, v in m.items() if k not in ("year_delta", "t_nw", "p1_rev")}, "p1": m["p1"],
           "ctrl_delta": cd, "ctrl_share_pct": 100 * cd / m["delta"] if m["delta"] else float("nan"), "ctrl_literal_delta": cl,
           "ctrl_literal_share_pct": 100 * cl / m["delta"] if m["delta"] else float("nan"),
           **{k: d[k] for k in COND}, "path": d["path"], "accepted": d["accepted"], "failed": ";".join(d["failed"]),
           "accepted_literal": dl["accepted"], "failed_literal": ";".join(dl["failed"])}
    return row, {"accepted": bool(d["accepted"]), "failed": d["failed"], "accepted_literal": bool(dl["accepted"]), "failed_literal": dl["failed"],
                 "delta": m["delta"], "p1": m["p1"], "ctrl_delta": cd}


def neighbors(L: pd.DataFrame, h: int) -> pd.DataFrame:
    """Таблица соседей (условие 5): Δ против B0 у K6x0, K6d, C-K6d-sh, HAR-C, контроля; и HAR-C против K6x0 (вклад замены RV на C)."""
    rows = []
    for b, a in [("B0", n) for n in ("K6x0", "K6d", "C-K6d-sh", HARC_ID, CTRL_ID)] + [("K6x0", HARC_ID), ("K6x0", CTRL_ID)]:
        m = rules.metrics(L, b, a, h)
        rows.append({"h": h, "base": b, "alt": a, **{k: m[k] for k in ("Qa", "Qb", "delta", "better_years", "worst_pct", "ticker_better", "p1")}})
    return pd.DataFrame(rows)


def m17_rows(L: pd.DataFrame, names: list, years, h: int) -> tuple:
    """(М17 и D1 по рядам; устойчивость m17.robust против B0/FINAL — медиана, крайние бумаги, LOTO, кризисы, улучшено/ухудшено/равно)."""
    T = m17.per_ticker(L, names, years)
    M, D = m17.m17(T), evalq.d1(L, names, years)
    a = pd.DataFrame({"h": h, "series": names, "M17": [M[n] for n in names], "D1": [D[n] for n in names]})
    rb = m17.robust(L, names, years, base=names[0], tol=1e-12)
    b = pd.DataFrame([{"h": h, "series": n, "median": r["median"], "min": r["min"], "min_ticker": r["min_ticker"], "max": r["max"],
                       "max_ticker": r["max_ticker"], "std": r["std"], "loto_range": r["loto"]["range"], **{f"crisis {k}": v for k, v in r["crisis"].items()},
                       "n_impr": r["n_impr"], "n_worse": r["n_worse"], "n_eq": r["n_eq"]} for n, r in rb.items()])
    return a, b


def ctrl_autocorr(p: pd.DataFrame) -> dict:
    """Диагностика контроля: корреляция поправки D = ln C − ln RV (d, w, m) со своим значением 22 строки назад внутри бумаги
    (пригодные строки dev-панели). Большое значение — сдвиг на 22 строки не разрушает информацию D (контроль слабее, чем кажется)."""
    C, ok, _ = c3_feat.harc_block(p)
    D = pd.DataFrame(C - c3_feat.rv_cols(p), columns=["d", "w", "m"])[ok]
    lag = D.groupby(p["ticker"].to_numpy()[ok]).shift(S_LAG)
    return {c: float(D[c].corr(lag[c])) for c in D.columns}


def build_dev() -> dict:
    """CSV dev по h = 5, 22, decision.json, meta.json как {файл: текст}; только читает ряды."""
    out = {k: [] for k in ("stage", "neigh", "m17", "robust", "years", "tick")}
    dec = {}
    names = ["B0", "K0", "K6x0", "K6d", "C-K6d-sh", HARC_ID, CTRL_ID]
    for h in S.H2:
        L = evalq.align(frames_dev(h))
        row, dec[str(h)] = stage_row(L, h)
        out["stage"].append(row)
        out["neigh"].append(neighbors(L, h))
        a, b = m17_rows(L, names, DEV, h)
        out["m17"].append(a), out["robust"].append(b)
        by = evalq.by_year(L, names).loc[list(DEV)].T
        by.insert(0, "D1", evalq.d1(L, names, DEV)), by.insert(0, "h", h)
        out["years"].append(by.rename_axis("series").reset_index())
        out["tick"].append(evalq.by_ticker(L, ["B0", "K0", "K6x0", HARC_ID, CTRL_ID], DEV).assign(h=h).rename_axis("ticker").reset_index())
    files = {f"dev_{k}.csv": (pd.DataFrame(v) if k == "stage" else pd.concat(v, ignore_index=True)).to_csv(index=False) for k, v in out.items()}
    files["decision.json"] = json.dumps(dec, indent=1, ensure_ascii=False)
    files["meta.json"] = json.dumps({"n_c_nonpositive_dev_panel_rows": c3_feat.n_c_nonpositive(engine.panel("dev")),
                                     "ctrl_autocorr_lag22": ctrl_autocorr(engine.panel("dev"))}, indent=1)
    return files


def write_dev() -> None:
    for name, text in build_dev().items():
        (DOCS / name).write_text(text)


def write_full(hs: list) -> None:
    for name, text in build_full(hs).items():
        (DOCS / name).write_text(text)


def build_full(hs: list) -> dict:
    """Full для принятых h: М17 и D1 против FINAL (T1-FULL-FINAL) и К0, устойчивость, DM NW; просмотр (потолок). {файл: текст}."""
    rows, rob, dm = [], [], []
    for h in hs:
        fr = {"FINAL": ev("T1-FULL-FINAL", h), "K0": ev("T1-FULL-K0", h), "HARC-F": ev(S.PFX + S.FULL_ID, h)}
        L = evalq.align(fr)
        L = L[L["year"].isin(FULLY)]  # 2017–2025: окно М17 и D1 full; 2026 в оценку не входит
        names = ["FINAL", "K0", "HARC-F"]
        a, b = m17_rows(L, names, FULLY, h)
        rows.append(a), rob.append(b)
        for base in ("FINAL", "K0"):
            d = stats.dm(L, base, "HARC-F", h)["nw"]
            dm.append({"h": h, "base": base, "delta_D1": evalq.rel_adv(evalq.d1(L, ["HARC-F"], FULLY).iloc[0], evalq.d1(L, [base], FULLY).iloc[0]),
                       "t_nw": d["t"], "p1": d["p1"]})
    return {**{f"full_{k}.csv": pd.concat(v, ignore_index=True).to_csv(index=False) for k, v in (("m17", rows), ("robust", rob))},
            "full_dm.csv": pd.DataFrame(dm).to_csv(index=False)}
