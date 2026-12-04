"""Результат ворот: сбор чисел из ряда, запись VOROTA_REZULTAT.csv / .md, пересчёт и сверка для `--check` (ничего не пишет, сырых данных не читает)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22g import window as W

TOL = 1e-12
FIELDS = ("candidate", "h", "m17_full", "goal", "status", "m17_dev", "base_m17_full", "rows", "dates", "first_date", "last_date", "series_sha256",
          "mon_sha256", "code_sha256", "seconds")
CHECKED = ("m17_full", "m17_dev", "rows", "dates", "first_date", "last_date", "series_sha256", "mon_sha256", "status")


def mon_sha(cand: W.Cand) -> str:
    return ";".join(f"{s}:{W.MON_FULL_SHA[s]}" for s in sorted(W.MON_FULL_SHA)) if cand.needs_mon else "-"


def collect(cand: W.Cand, D: pd.DataFrame, f: np.ndarray, dev: np.ndarray, sha: str, series_sha: str, seconds: float, base: str) -> dict:
    """М17 full — годы даты 2017–2025; М17 dev — те же формулы на dev-части (ключи проверенного ряда), годы 2017–2021."""
    q = run.m17_of(D, f)
    return {"candidate": cand.name, "h": 22, "m17_full": repr(q), "goal": W.GOAL, "status": "пройдены" if run.passed(q) else "не пройдены",
            "m17_dev": repr(run.m17_of(D[dev].reset_index(drop=True), f[dev], run.YEARS_DEV)), "base_m17_full": base, "rows": len(D),
            "dates": int(D["date"].nunique()), "first_date": str(D["date"].min().date()), "last_date": str(D["date"].max().date()),
            "series_sha256": series_sha, "mon_sha256": mon_sha(cand), "code_sha256": sha, "seconds": round(seconds, 1)}


def line(r: dict) -> str:
    return f"ворота {r['candidate']}: {r['status']}; М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f}"


def render(r: dict) -> str:
    return "\n".join([
        f"# VOROTA_REZULTAT — ворота № 3, кандидат {r['candidate']} (h{r['h']})", "",
        f"**{r['status'].capitalize()}**: М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f} (QLIKE шкалы О, годы даты 2017–2025; «≤», ровно цель — пройдены).", "",
        f"- Строк {r['rows']}, дат {r['dates']}, {r['first_date']} … {r['last_date']}; данные с датой ≥ 2026-03-02 не читались (предикат при чтении).",
        f"- М17 dev кандидата (dev-часть полного прогона, побитно равная проверенному ряду): {float(r['m17_dev']):.6f}.",
        f"- База F3 full, прочитанная теми же функциями: {float(r['base_m17_full']):.6f} (известное 0,928004, допуск 5e-7).",
        f"- sha256 ряда `{r['candidate']}.full.h22.parquet` {r['series_sha256']}; sha256 файлов MON full (зерно:sha) {r['mon_sha256']}; sha256 замыкания кода {r['code_sha256']}; время {r['seconds']} с.", "",
        "Статус: результат ворот цели. Таблицы по годам и версии — `lgbm_itog` после решения дирижёра. Кандидаты между собой по full не сравниваются (Л-004, Т14).", ""])


def write(paths: W.Paths, r: dict) -> None:
    paths.doc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: r[k] for k in FIELDS}]).to_csv(paths.result_csv, index=False)
    paths.result_md.write_text(render(r), encoding="utf-8")


def recompute(paths: W.Paths, sha: str) -> dict:
    """Результат по записанному ряду (rv, f): М17 full и dev-часть по ключам проверенного ряда; база и время — из записанного csv."""
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    S = pd.read_parquet(paths.series)
    S["date"] = pd.to_datetime(S["date"])
    dev = run.final_rows(paths, S)
    return collect(paths.cand, S, S["f"].to_numpy(), dev, sha, hashlib.sha256(paths.series.read_bytes()).hexdigest(), float(old["seconds"]), old["base_m17_full"])
