"""Цикл 0 гибрида: ворота V1, варианты исправления шага 2017 (F0…F3), реестр.

CLI (из корня репозитория): python3 -m models_v2.gl3v.t4.v1_run register | gate | variants
  register — 12 строк реестра `T4-C0-V1-{R,F0,F1,F3}-h{1,5,22}` (scope dev) ДО любого расчёта;
  gate     — R-a и R-b над сохранёнными прогнозами (режим diss 2017–2025, только воспроизведение);
  variants — R, F0, F1, F3 на dev (шаги 2017–2021); нужны перезапуски `v1_retrain` (F0: шаг 2017; F3: все шаги).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq, reestr, stats
from models_v2.gl3v.t4 import v1_indep, v1_retrain, v1_rule as rule

ROOT = Path(__file__).resolve().parents[3]
SAVED = ROOT / "moex_volatility/results/final/data/predictions_walkforward"
A1_YEAR = ROOT / "docs/otchety/gl3v/audit/A1_qlike_by_year.csv"
OUT = ROOT / "docs/otchety/gl3v/T4/C0"
H = (1, 5, 22)
VARIANTS = ("R", "F0", "F1", "F3")
DEV_YEARS = tuple(range(2017, 2022))
PUBLISHED_D1 = {1: 0.379596, 5: 0.797938, 22: 0.887636}
PUBLISHED_D2 = {1: 0.382253, 5: 0.771730, 22: 0.860911}
CODE_FILES = ("v1_rule.py", "v1_retrain.py", "v1_run.py")


def code_sha() -> str:
    d = Path(__file__).parent
    return hashlib.sha256(b"".join((d / f).read_bytes() for f in CODE_FILES)).hexdigest()[:16]


def params_sha(variant: str, h: int) -> str:
    spec = {"variant": variant, "h": h, "grid": [0, 0.60, 0.01], "clip_w": [rule.W_LO, rule.W_HI],
            "w_default": rule.W_DEFAULT, "purge": variant != "R", "steps": list(DEV_YEARS),
            "val_2017": {"R": "test", "F0": "val2016_retrain", "F1": "none_mean_ml", "F3": "retrain_all"}[variant],
            "retrain": {"seed": v1_retrain.SEED, "es": v1_retrain.ES_ROUNDS, "n_jobs": 1}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def register_all() -> None:
    cs = code_sha()
    for v in VARIANTS:
        for h in H:
            reestr.register(f"T4-C0-V1-{v}-h{h}", "T4", "C0", "dev", cs, params_sha(v, h),
                            note=f"V1 {v}, карточка C0 п. 2", h=h)
            print("зарегистрировано", f"T4-C0-V1-{v}-h{h}")


def saved(model: str, h: int, name: str | None = None) -> pd.DataFrame:
    """Сохранённый годовой прогноз как в walk_forward_adaptive.py: только rv_actual > 1e-12."""
    df = pd.read_parquet(SAVED / f"{name or model}_h{h}_annual.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df[df["rv_actual"] > 1e-12].reset_index(drop=True)


def year_frames(fr: dict, years) -> dict:
    return {Y: rule.align3(*(fr[m][fr[m]["year"] == Y] for m in rule.MODELS)) for Y in years}


def gate_h(h: int) -> list:
    """Ворота R-a / R-b для одного горизонта (все годы файла, режим diss)."""
    fr = {m: saved(m, h) for m in rule.MODELS}
    years = sorted(fr["har"]["year"].unique())
    test = year_frames(fr, years)
    val = {Y: (test[Y - 1] if Y - 1 in test else None) for Y in years}
    ra, log = rule.run(test, val)
    rb = v1_indep.run(fr["har"], fr["xgboost"], fr["lightgbm"], years)
    hyb = evalq.from_saved(saved("hybrid_adaptive", h, "hybrid_adaptive"))
    L = evalq.align({"R-a": ra, "R-b": rb, "saved": hyb})
    names = ["R-a", "R-b", "saved"]
    d1, d2 = evalq.d1(L, names), evalq.d2(L, names)
    m = ra.merge(hyb, on=["date", "ticker"], suffixes=("_a", "_s"))
    rel = np.abs(m["f_a"] / m["f_s"] - 1)
    rel_as, rel_2026 = float(rel[m["date"].dt.year <= 2025].max()), float(rel[m["date"].dt.year == 2026].max())
    mb = ra.merge(rb, on=["date", "ticker"], suffixes=("_a", "_b"))
    rel_ab = float(np.max(np.abs(mb["f_a"] / mb["f_b"] - 1)))
    yr = evalq.by_year(L, names)
    a1 = pd.read_csv(A1_YEAR)
    a1 = a1[(a1["model"] == "Гибрид") & (a1["h"] == h)].set_index("year")["qlike"]
    dy = float(max(abs(yr.loc[y, "R-a"] - a1[y]) for y in a1.index if y in yr.index and y <= 2025))
    return [dict(h=h, rows_ra=len(ra), rows_saved=len(hyb), max_rel_ra_saved_2017_25=rel_as, max_rel_ra_saved_2026=rel_2026, max_rel_ra_rb=rel_ab,
                 D1_ra=d1["R-a"], D1_rb=d1["R-b"], D1_saved=d1["saved"], D1_pub=PUBLISHED_D1[h],
                 D2_ra=d2["R-a"], D2_pub=PUBLISHED_D2[h], max_dyear_vs_A1=dy,
                 D1_ra_minus_rb=abs(d1["R-a"] - d1["R-b"]), steps=";".join(
                     f"{r.year}:{r.ml}:{r.w:.4f}:{r.method}" for r in log.itertuples()))]


def gate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for h in H for r in gate_h(h)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "C0_V1_gate.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns="steps").to_string())


def dev_inputs(h: int):
    """Сохранённые прогнозы dev (только строки панели dev: t⁺ <= 2021-12-31) и Series t⁺."""
    pr = data.pairs(data.load("dev"), h)
    tp = pr.set_index(["date", "ticker"])["tp"]
    fr = {}
    for m in rule.MODELS:
        d = saved(m, h)
        d = d[pd.MultiIndex.from_frame(d[["date", "ticker"]]).isin(tp.index)]
        fr[m] = d[d["year"] <= 2021].reset_index(drop=True)
    return fr, tp


def retrained(h: int, year: int, part: str) -> dict:
    d = pd.read_parquet(v1_retrain.path(year, h))
    d = d[d["part"] == part]
    return {m: d[d["model"] == m][["date", "ticker", "rv_actual", "rv_pred"]].reset_index(drop=True)
            for m in rule.MODELS}


def build_variants(h: int):
    fr, tp = dev_inputs(h)
    test = year_frames(fr, DEV_YEARS)
    val = {Y: test[Y - 1] for Y in DEV_YEARS if Y > 2017}
    out, logs = {}, {}
    out["R"], logs["R"] = rule.run(test, {**val, 2017: None})
    v0 = {**val, 2017: rule.align3(*retrained(h, 2017, "val").values())}
    out["F0"], logs["F0"] = rule.run(test, v0, tp=tp)
    out["F1"], logs["F1"] = rule.run(test, {**val, 2017: None}, tp=tp, default="mean")
    if all(v1_retrain.path(Y, h).exists() for Y in DEV_YEARS):
        v3 = {Y: rule.align3(*retrained(h, Y, "val").values()) for Y in DEV_YEARS}
        out["F3"], logs["F3"] = rule.run(test, v3, tp=tp)
    return fr, out, logs


def restrict(df: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    return df.merge(keys[["date", "ticker"]], on=["date", "ticker"], how="inner")


def evaluate(h: int, fr: dict, out: dict):
    keys = out["R"]
    series = {"HAR-J": evalq.from_saved(restrict(fr["har"], keys)),
              "XGB": evalq.from_saved(restrict(fr["xgboost"], keys)),
              "LGB": evalq.from_saved(restrict(fr["lightgbm"], keys))}
    series.update({f"V1-{v}": df for v, df in out.items()})
    L = evalq.align(series)
    names = list(series)
    tab = pd.DataFrame({"D1_dev": evalq.d1(L, names, DEV_YEARS), "D2_dev": evalq.d2(L, names, DEV_YEARS),
                        "D1_F2_2018_21": evalq.d1(L, names, DEV_YEARS[1:]),
                        "D2_F2_2018_21": evalq.d2(L, names, DEV_YEARS[1:])})
    yr = evalq.by_year(L, names).T
    yr.columns = [f"Y{c}" for c in yr.columns]
    tab = tab.join(yr)
    tab["dD1_vs_R"] = tab["D1_dev"] - tab.loc["V1-R", "D1_dev"]
    tab["dQ2017_vs_R"] = tab["Y2017"] - tab.loc["V1-R", "Y2017"]
    tab.insert(0, "h", h)
    dms = []
    for a in [n for n in names if n.startswith("V1-")]:
        for b in ("HAR-J", "XGB", "LGB") + (("V1-R",) if a != "V1-R" else ()):
            r = stats.dm(L, b, a, h)
            dms.append(dict(h=h, alt=a, base=b, mean_diff=r["mean_diff"], t_simple=r["simple"]["t"],
                            t_nw=r["nw"]["t"], p_nw_one=r["nw"]["p1"], t_nw_auto=r["nw_auto"]["t"],
                            t_dk=r["dk"]["t"]))
    return L, tab, dms


def retrain_check() -> pd.DataFrame:
    rows = []
    for h in H:
        fr = {m: saved(m, h) for m in rule.MODELS}
        for Y in DEV_YEARS:
            if not v1_retrain.path(Y, h).exists():
                continue
            d = pd.read_parquet(v1_retrain.path(Y, h))
            d = d[d["part"] == "test"]
            for m in rule.MODELS:
                a = d[d["model"] == m].merge(fr[m][["date", "ticker", "rv_pred"]], on=["date", "ticker"],
                                              suffixes=("_new", "_old"))
                rel = np.abs(a["rv_pred_new"] / a["rv_pred_old"] - 1)
                rows.append(dict(h=h, year=Y, model=m, rows=len(a), max_rel=float(rel.max()),
                                 median_rel=float(rel.median())))
    return pd.DataFrame(rows)


def variants() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tabs, dms, steps = [], [], []
    for h in H:
        fr, out, logs = build_variants(h)
        L, tab, d = evaluate(h, fr, out)
        tabs.append(tab)
        dms += d
        for v, lg in logs.items():
            steps.append(lg.assign(h=h, variant=v))
    pd.concat(tabs).to_csv(OUT / "C0_V1_table.csv")
    pd.DataFrame(dms).to_csv(OUT / "C0_V1_dm.csv", index=False)
    pd.concat(steps).to_csv(OUT / "C0_V1_steps.csv", index=False)
    rc = retrain_check()
    rc.to_csv(OUT / "C0_V1_retrain_check.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.concat(tabs).round(6).to_string())
    print(rc.to_string())


if __name__ == "__main__":
    {"register": register_all, "gate": gate, "variants": variants}[sys.argv[1]]()
