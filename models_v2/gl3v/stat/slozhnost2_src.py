"""Р5-SLOZH: входы таблицы сложности V2 одним снимком (класс № 178): `collect()` читает живые файлы, `build` затем работает только по снимку.

Источники (все только чтение): манифесты FIX (`series.take_snapshot`), `NI_FIX.csv`, `M17_ALL.csv`, `M7_time.csv`, столбец `sec` рядов LSTM/GRU,
`T1/S2/{timing.json,decision.json,S2_SLOZHNOST.csv}`, таблицы сложности и dev упрощения `T2/S2/*.md`, `T3/S2/*.md`, `T4/C5/C5_2X2_DEV.csv`, `STAT/SLOZH2_TIME.json`.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from ..common.data import ROOT
from . import series as S

G = ROOT / "docs/otchety/gl3v"
M7 = ROOT / "data/regen/gl3v/M7"
FILES = ["STAT/NI_FIX.csv", "M17/M17_ALL.csv", "T1/S2/timing.json", "T1/S2/decision.json", "T1/S2/S2_SLOZHNOST.csv", "T2/S2/S2_FULL.md", "T2/S2/S2_DEV.md",
         "T3/S2/S2_FULL.md", "T3/S2/S2_DEV.md", "T4/C5/C5_2X2_DEV.csv", "STAT/SLOZH2_TIME.json"]


def cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def num(x: str):
    try:
        return float(x.replace("+", ""))
    except ValueError:
        return None


def full_tables(path: Path, header: str, id_col_ok) -> list:
    """Таблицы «Сложность»: строки после каждой шапки, начинающейся с `header`; список таблиц, каждая — {id: ячейки}."""
    out, cur = [], None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(header):
            cur = {}
            out.append(cur)
        elif cur is not None and ln.startswith("| ") and id_col_ok(cells(ln)):
            c = cells(ln)
            cur[c[0]] = c
    return out


def t2(path_full: Path, path_dev: Path) -> dict:
    ok = lambda c: len(c) >= 14 and c[1] in ("база", "принята", "не принята")  # noqa: E731
    tabs = full_tables(path_full, "| версия | статус | входы", ok)
    out = {"5": {}, "22": {}, "dev": {"5": {}, "22": {}}}
    for h, tab in zip(("5", "22"), tabs):
        for k, c in tab.items():
            out[h][k] = {"features": int(c[2]), "leaves": int(c[5].split()[0]), "fit_s": num(c[10]), "pred_ms": 1000 * num(c[11]), "dev": num(c[12])}
    h = None
    for ln in path_dev.read_text(encoding="utf-8").splitlines():
        h = "5" if ln.startswith("## XGBoost h5") else "22" if ln.startswith("## XGBoost h22") else h
        c = cells(ln) if ln.startswith("| T2") else []
        if h and len(c) >= 11 and c[3].startswith("KL") and not c[1].startswith("KL"):
            out["dev"][h][c[0]] = {"kl": c[3], "dev": num(c[4]), "loss": num(c[5]), "upper": num(c[6]), "verdict": c[-1]}
    return out


def t3(path_full: Path, path_dev: Path) -> dict:
    ok = lambda c: len(c) >= 12 and c[1].isdigit()  # noqa: E731
    (tab,) = full_tables(path_full, "| версия | признаков | деревья", ok)
    out = {k: {"features": int(c[1]), "leaves": int(c[5]), "fit_s": num(c[7]), "pred_ms": num(c[8]), "dev": num(c[9])} for k, c in tab.items()}
    dev = {}
    for ln in path_dev.read_text(encoding="utf-8").splitlines():
        c = cells(ln) if ln.startswith("| T3S2.R2 |") else []
        if len(c) >= 10:
            dev[c[0]] = {"kl": c[2], "dev": num(c[3]), "loss": num(c[5]), "upper": num(c[6]), "verdict": c[-1]}
    return {"series": out, "dev": dev}


def nets() -> dict:
    t = pd.read_csv(G / "M17/M17_ALL.csv")
    tm = pd.read_csv(ROOT / "data/regen/gl3v/M7/M7_time.csv")
    g = tm[tm["task"].str.startswith("GJR")]
    out = {"gjr": {"fit_s": float(g["sec_fit"].astype(float).median()), "pred_ms": 1000 * float(g["sec_filter"].astype(float).dropna().median()), "n": int(len(g))}}
    for h in (1, 5, 22):
        for m in ("gjrz", "lstm", "gru"):
            x = t[(t["model"] == m) & (t["h"] == h) & (t["window"] == "dev")]["M17"]
            out[f"{m}{h}"] = float(x.iloc[0]) if len(x) else None
        for m, key in (("lstm", "LSTM"), ("gru", "GRU")):
            d = pd.read_parquet(M7 / f"M7-{key}-full_h{h}.parquet", columns=["date", "sec"], filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
            out[f"sec_{m}{h}"] = float(d["sec"].median())
    return out


def collect() -> dict:
    rj = lambda p: json.loads((G / p).read_text(encoding="utf-8"))  # noqa: E731
    rc = lambda p: list(csv.DictReader((G / p).open(encoding="utf-8")))  # noqa: E731
    hyb = {r["h"]: float(r["m17"]) for r in rc("T4/C5/C5_2X2_DEV.csv") if r["cell"] == "B0"}
    s2 = {r["h"]: r for r in rc("T1/S2/S2_SLOZHNOST.csv") if r["version"].startswith("R1 ")}
    r1 = next(s for s in rj("T1/S2/decision.json")["h1"]["steps"] if s["cand"] == "R1")
    return {"fix": S.take_snapshot(), "files": {f: hashlib.sha256((G / f).read_bytes()).hexdigest() for f in FILES}, "ni": rc("STAT/NI_FIX.csv"),
            "t1": {"timing": rj("T1/S2/timing.json"), "time22": rj("STAT/SLOZH2_TIME.json")["rows"], "r1": s2, "r1_dec": {"loss": r1["loss_pct"], "upper": r1["upper90_pct"]}},
            "t2": t2(G / "T2/S2/S2_FULL.md", G / "T2/S2/S2_DEV.md"), "t3": t3(G / "T3/S2/S2_FULL.md", G / "T3/S2/S2_DEV.md"), "nets": nets(), "hyb": hyb}
