"""Результат ворот версии: М17 full, по годам 2017–2025, по зёрнам; таблицы дат цели и гэпа K1 (`lgbm_h22m.results.by_year`); версии `.K` по годам — справочно. Запись csv / md и пересчёт для `--check`
из записанного ряда `date, ticker, rv, f, f_s<зерно>, tcal, tpan[, g2]` (сырых данных не читает, ничего не пишет). Одиночные реализации b сюда не входят и на full не считаются.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DF
from models_v2.gl3v.lgbm_h22bagf import window as W
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import results as RM

TOL = 1e-12
FIELDS = ("candidate", "h", "m17_full", "goal", "status", "m17_dev", "base_m17_full", "rows", "dates", "first_date", "last_date", "m17_by_year", "m17_by_seed", "series_sha256", "members_sha256",
          "mon_sha256", "calendar_sha256", "code_sha256", "models", "step2021_max_dln", "k_by_year", "target_by_year", "gap_rows_by_year", "seconds")
CHECKED = ("m17_full", "m17_dev", "rows", "dates", "first_date", "last_date", "series_sha256", "status", "m17_by_year", "m17_by_seed", "target_by_year", "gap_rows_by_year")


def dumps(d: dict) -> str:
    return json.dumps(d, sort_keys=True)


def collect(cand: W.Cand, D: pd.DataFrame, f, fs: dict, dev: np.ndarray, extra: dict, series_sha: str, tcal, tpan, g2) -> dict:
    """М17 full — годы даты 2017–2025; dev-часть — по ключам проверенного dev-ряда версии, годы 2017–2021; `extra` — поля, не пересчитываемые из ряда."""
    q = run.m17_of(D, f)
    t, g = RM.by_year(D["date"].to_numpy("datetime64[ns]"), tcal, tpan, g2)
    return {"candidate": cand.name, "h": 22, "m17_full": repr(q), "goal": W.GOAL, "status": "пройдены" if run.passed(q) else "не пройдены",
            "m17_dev": repr(run.m17_of(D[dev].reset_index(drop=True), np.asarray(f)[dev], run.YEARS_DEV)), "rows": len(D), "dates": int(D["date"].nunique()),
            "first_date": str(D["date"].min().date()), "last_date": str(D["date"].max().date()),
            "m17_by_year": dumps({str(y): run.m17_of(D, f, (y,)) for y in run.YEARS_FULL}), "m17_by_seed": dumps({str(s): run.m17_of(D, fs[s]) for s in DF.SEEDS}),
            "series_sha256": series_sha, "target_by_year": t, "gap_rows_by_year": g, **extra}


def line(r: dict) -> str:
    return f"ворота {r['candidate']}: {r['status']}; М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f}"


def render(r: dict) -> str:
    by, seeds = json.loads(r["m17_by_year"]), json.loads(r["m17_by_seed"])
    k = json.loads(r["k_by_year"])
    yrs = [str(y) for y in run.YEARS_FULL]
    rows = [f"| {r['candidate']} | " + " | ".join(f"{by[y]:.6f}" for y in yrs) + f" | {float(r['m17_full']):.6f} |"]
    rows += [f"| {n} (справочно) | " + " | ".join(f"{v[y]:.6f}" for y in yrs) + f" | {v['all']:.6f} |" for n, v in k.items()]
    return "\n".join([
        f"# VOROTA_REZULTAT — ворота (устойчивая версия h22), кандидат {r['candidate']} (h{r['h']})", "",
        f"**{r['status'].capitalize()}**: М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f} (QLIKE шкалы О, годы даты 2017–2025; «≤», ровно цель — пройдены).", "",
        f"- Строк {r['rows']}, дат {r['dates']}, {r['first_date']} … {r['last_date']}; данные с датой ≥ 2026-03-02 не читались (предикат при чтении).",
        f"- М17 dev (dev-часть полного прогона, равная проверенному dev-ряду версии, |Δ ln F| ≤ 1e-12): {float(r['m17_dev']):.6f}.",
        f"- База F3 full, прочитанная теми же функциями: {float(r['base_m17_full']):.6f} (известное 0,928004, допуск 5e-7).",
        f"- Обучено моделей ворот: {r['models']} (шаги 2021–2025 × F3, MON × 3 зерна × 16); шаг 2021 на строках dev равен dev-рядам, max |Δ ln f| = {r['step2021_max_dln']}.",
        "- По зёрнам (ансамбль зерна под слоями): " + ", ".join(f"{s}: {v:.6f}" for s, v in seeds.items()) + ".", "",
        "| ряд | " + " | ".join(yrs) + " | все годы |", "|---|" + "---|" * (len(yrs) + 1), *rows, "",
        f"- Дата цели по календарю на d по годам даты d (строк / без даты цели / плановая ≠ фактической по панели бумаги): {r['target_by_year']}.",
        f"- Строки гэпа K1 по годам даты d: {r['gap_rows_by_year']}.",
        f"- sha256 ряда `{r['candidate']}.full.h22.parquet` {r['series_sha256']}; sha256 файла членов full {r['members_sha256']}; sha256 файлов MON full (зерно:sha) {r['mon_sha256']}; "
        f"sha256 календаря {r['calendar_sha256']}; sha256 замыкания кода {r['code_sha256']}; время {r['seconds']} с.", "",
        "Статус: результат ворот цели; одно открытие на версию. Одиночные реализации b на full не открывались. BAG становится итоговой версией h22, только если ворота пройдены; иначе число записывается строкой рядом с оговоркой (Л-022 / Л-023).", ""])


def write_series(paths: W.Paths, D: pd.DataFrame, f, fs: dict, tcal, tpan, g2) -> str:
    df = D[["date", "ticker", "rv"]].assign(f=f, **{f"f_s{s}": fs[s] for s in DF.SEEDS}, tcal=tcal, tpan=tpan)
    if g2 is not None:
        df["g2"] = g2
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.series.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, paths.series)
    return hashlib.sha256(paths.series.read_bytes()).hexdigest()


def write(paths: W.Paths, r: dict) -> None:
    paths.doc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: r[k] for k in FIELDS}]).to_csv(paths.result_csv, index=False)
    paths.result_md.write_text(render(r), encoding="utf-8")


def recompute(paths: W.Paths) -> dict:
    """Результат по записанному ряду; поля, которых в ряду нет (база, время, sha входов, справочные .K), — из записанного csv."""
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    S = pd.read_parquet(paths.series)
    S["date"] = pd.to_datetime(S["date"])
    ref = pd.read_parquet(paths.dev_ref)
    dev = run.dev_rows(S, ref)
    g2 = S["g2"].to_numpy() if "g2" in S.columns else None
    extra = {k: old[k] for k in FIELDS if k in ("base_m17_full", "members_sha256", "mon_sha256", "calendar_sha256", "code_sha256", "models", "step2021_max_dln", "k_by_year", "seconds")}
    sha = hashlib.sha256(paths.series.read_bytes()).hexdigest()
    return collect(paths.cand, S, S["f"].to_numpy(), {s: S[f"f_s{s}"].to_numpy() for s in DF.SEEDS}, dev, extra, sha, S["tcal"].to_numpy("datetime64[ns]"), S["tpan"].to_numpy("datetime64[ns]"), g2)
