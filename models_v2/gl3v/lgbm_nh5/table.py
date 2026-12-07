"""Таблица видов `VIDY.csv` / `VIDY.md` (≤ 60 знаков в строке) и команда `dev`: известный ответ → три вида → ряды → таблица. Выбор вида лист не делает (правило Л-033 — у дирижёра).

Столбцы: М17 dev строгое (цель ≤ 31.12.2021), к действующей % (плюс — лучше), по годам 2017–2021, бумаг лучше из 17, по зёрнам, чтение А (`lgbm_nhc.m17`), М17 2019 года из dev-ряда (справка).
Строки: действующая `H5-7.SREZ` (сохранённый dev-ряд), новая HAR-J (опора как прогноз, из файла опоры), виды P, O, PO. Строка HAR-J — известный ответ 0,383401 (BYLO.md, чтение Б).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17 as _m17
from models_v2.gl3v.lgbm_h5a import score
from models_v2.gl3v.lgbm_nh5 import run, spec
from models_v2.gl3v.lgbm_nhc import chtenie

HARJ_DEV_B = 0.383401  # BYLO.md: новая HAR-J h5, dev, чтение Б
SEED_COLS = tuple(f"G_s{s}" for s in spec.SEEDS)


def frames_g(S: pd.DataFrame) -> list:
    return [S[["date", "ticker", "rv", "tp"]].assign(G=S[f"G_s{s}"].to_numpy(float)) for s in spec.SEEDS]


def frames_harj(S: pd.DataFrame, m: pd.DataFrame, pr: pd.DataFrame) -> list:
    """Один ряд f новой HAR-J на строках ряда S (ключи — по паре)."""
    f = pr[["date", "ticker"]].assign(f=m["f"].to_numpy(float))
    return [S[["date", "ticker", "rv", "tp"]].merge(f, on=["date", "ticker"], how="left", validate="one_to_one")]


def metrics(fr: list, col: str, ref_t: pd.Series | None) -> dict:
    """М17 dev, по годам, по зёрнам, справка 2019, бумаги по QLIKE (для сравнения с действующей)."""
    L = score.table(fr, col)
    T = _m17.per_ticker(L, ["a"], sorted(set(L["year"])))["a"]
    out = {"m17": score.m17_of(L), "tick": T}
    for y in spec.DEV_YEARS:
        out[f"y{y}"] = score.m17_of(L, [y])
    out["seeds"] = [score.m17_frames([f], col) for f in fr] if len(fr) > 1 else []
    return out


def row(name: str, S: pd.DataFrame | None, fr: list, col: str, ref: dict | None) -> dict:
    a = metrics(fr, col, None)
    r = {"vid": name, "m17_dev": a["m17"], **{f"y{y}": a[f"y{y}"] for y in spec.DEV_YEARS}, "y2019_ref": a["y2019"]}
    r["pct_vs_ref"] = 0.0 if ref is None else 100.0 * (ref["m17"] - a["m17"]) / ref["m17"]
    r["better_of_17"] = 0 if ref is None else int((a["tick"] < ref["tick"]).sum())
    for s, v in zip(spec.SEEDS, a["seeds"] + [float("nan")] * 3):
        r[f"s{s}"] = v
    r["read_A"] = chtenie.m17(S, "A", "dev", "tp", SEED_COLS)["m17"] if S is not None and col == "G" else float("nan")
    return {**r, "_a": a}


def build_rows(W: run.World, series: dict, ref_S: pd.DataFrame) -> list:
    base = row("действующая", ref_S, frames_g(ref_S), "G", None)
    rows = [base]
    harj = row("HAR-J нов.", None, frames_harj(ref_S, W.m, W.pr), "f", base["_a"])
    if abs(harj["m17_dev"] - HARJ_DEV_B) > 1e-6:
        raise RuntimeError(f"строка HAR-J {harj['m17_dev']:.6f} ≠ известному {HARJ_DEV_B}")
    rows.append(harj)
    for v in spec.VIEWS:
        rows.append(row(v, series[v], frames_g(series[v]), "G", base["_a"]))
    return rows


def fmt(x, nd=4) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def render(rows: list) -> str:
    """Три узкие таблицы (≤ 60 знаков): итог, по годам, по зёрнам и справка 2019."""
    t1 = ["| вид | М17 dev | к действ., % | лучше из 17 | чт. А |", "|---|---|---|---|---|"]
    t2 = ["| вид | 2017 | 2018 | 2019 | 2020 | 2021 |", "|---|---|---|---|---|---|"]
    t3 = ["| вид | s42 | s43 | s44 | 2019 (справка) |", "|---|---|---|---|---|"]
    for r in rows:
        t1.append(f"| {r['vid']} | {fmt(r['m17_dev'], 6)} | {fmt(r['pct_vs_ref'], 2)} | {r['better_of_17']} | {fmt(r['read_A'], 6)} |")
        t2.append(f"| {r['vid']} | " + " | ".join(fmt(r[f"y{y}"]) for y in spec.DEV_YEARS) + " |")
        t3.append(f"| {r['vid']} | " + " | ".join(fmt(r[f"s{s}"]) for s in spec.SEEDS) + f" | {fmt(r['y2019_ref'])} |")
    head = ("# VIDY: h5 на новой опоре, dev 2017–2021\n\nСтрогое окно: цель ≤ 31.12.2021. Плюс — лучше действующей.\nВыбор вида — дирижёр (Л-033); лист его не делает.\n"
            "«Чт. А» — справочно; на dev-ряде равно строгому\n(строк с целью после 2021 в ряду нет).\n\n")
    return head + "\n".join(t1) + "\n\n## По годам (М17 года)\n\n" + "\n".join(t2) + "\n\n## По зёрнам и справка 2019\n\n" + "\n".join(t3) + "\n"


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    W = run.load()
    S0, c, _, _ = run.known_answer(W)
    if not (c["keys_equal"] and c["max"] <= spec.DEV_TOL):
        print("отказ: известный ответ не воспроизведён, виды не считаются", c)
        return 1
    ref_S, series, metas, secs = pd.read_parquet(spec.REF_SERIES), {}, {}, {}
    spec.OUT.mkdir(parents=True, exist_ok=True)
    for v in spec.VIEWS:
        series[v], metas[v], secs[v] = run.run_view(W, v)
        series[v].to_parquet(spec.series_path(v), index=False)
        print(f"вид {v}: {len(series[v])} строк, {secs[v]} с, обучений {len(metas[v])}")
    rows = build_rows(W, series, ref_S)
    clean = [{k: v for k, v in r.items() if k != "_a"} for r in rows]
    pd.DataFrame(clean).to_csv(spec.DOC / "VIDY.csv", index=False)
    (spec.DOC / "VIDY.md").write_text(render(rows), encoding="utf-8")
    meta = {"equal": c, "meta": metas, "seconds": secs, "reads": W.log, "opora_sha256": sha(spec.OPORA), "ref_sha256": sha(spec.REF_SERIES)}
    (spec.OUT / "DEV_META.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print((spec.DOC / "VIDY.md").read_text(encoding="utf-8"))
    return 0
