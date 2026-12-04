"""Результат ворот: сбор чисел из ряда (с g²), запись VOROTA_REZULTAT.csv / .md, пересчёт и сверка для `--check` (ничего не пишет, сырых данных не читает).

Сверх результата H22G: число строк гэпа всего и по годам (из столбца g² записанного ряда) и счётчики событий, не вошедших в расчёт (нет даты объявления / нет подтверждения вторым
источником / только агрегаторы) — их из ряда пересчитать нельзя, `--check` сверяет их между csv и md.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22k import window as W

TOL = 1e-12
FIELDS = ("candidate", "h", "m17_full", "goal", "status", "m17_dev", "base_m17_full", "base_series_max_dlnF", "rows", "dates", "first_date", "last_date",
          "gap_rows", "gap_rows_by_year", "events_dropped", "target_rows", "series_sha256", "mon_sha256", "code_sha256", "seconds")
CHECKED = ("m17_full", "m17_dev", "rows", "dates", "first_date", "last_date", "gap_rows", "gap_rows_by_year", "series_sha256", "mon_sha256", "status")


def mon_sha(cand: W.Cand) -> str:
    from models_v2.gl3v.lgbm_h22g import results as RG
    return RG.mon_sha(cand.base)


def passed(m17_full: float) -> bool:
    """Ворота цели: М17 full ≤ цели (ровно цель — пройдены)."""
    return bool(m17_full <= W.GOAL)


def collect(cand: W.Cand, D: pd.DataFrame, f: np.ndarray, g2: np.ndarray, dev: np.ndarray, sha: str, series_sha: str, seconds: float, base: str, base_dl: str, dropped: dict, tcount: dict) -> dict:
    q, gc = run.m17_of(D, f), layer.gap_counts(D["date"].to_numpy("datetime64[ns]"), g2)
    return {"candidate": cand.name, "h": 22, "m17_full": repr(q), "goal": W.GOAL, "status": "пройдены" if passed(q) else "не пройдены",
            "m17_dev": repr(run.m17_of(D[dev].reset_index(drop=True), f[dev], run.YEARS_DEV)), "base_m17_full": base, "base_series_max_dlnF": base_dl, "rows": len(D),
            "dates": int(D["date"].nunique()), "first_date": str(D["date"].min().date()), "last_date": str(D["date"].max().date()), "gap_rows": gc["rows"],
            "gap_rows_by_year": json.dumps(gc["by_year"], sort_keys=True), "events_dropped": json.dumps(dropped, ensure_ascii=False, sort_keys=True),
            "target_rows": json.dumps(tcount, sort_keys=True), "series_sha256": series_sha, "mon_sha256": mon_sha(cand), "code_sha256": sha, "seconds": round(seconds, 1)}


def line(r: dict) -> str:
    return f"ворота {r['candidate']}: {r['status']}; М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f}"


def render(r: dict) -> str:
    return "\n".join([
        f"# VOROTA_REZULTAT — ворота № 4, кандидат {r['candidate']} (h{r['h']})", "",
        f"**{r['status'].capitalize()}**: М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f} (QLIKE шкалы О, годы даты 2017–2025; «≤», ровно цель — пройдены).", "",
        f"- Строк {r['rows']}, дат {r['dates']}, {r['first_date']} … {r['last_date']}; данные с датой ≥ 2026-03-02 не читались (предикат при чтении).",
        f"- М17 dev кандидата (dev-часть полного прогона, побитно равная dev-ряду листа H22K): {float(r['m17_dev']):.6f}.",
        f"- База F3 full, прочитанная теми же функциями: {float(r['base_m17_full']):.6f} (известное 0,928004, допуск 5e-7); ряд базы без слоя K1 против сохранённого ряда H22G: max |Δ ln F| = {r['base_series_max_dlnF']}.",
        f"- Строк гэпа (слой K1 изменил прогноз): {r['gap_rows']}; по годам даты d: {r['gap_rows_by_year']}.",
        f"- События, не вошедшие в расчёт (по причинам): {r['events_dropped']}.",
        f"- Дата цели по календарю на d: строк всего / без даты (календарь не виден) / отличается от tp панели бумаги: {r['target_rows']}.",
        f"- sha256 ряда `{r['candidate']}.full.h22.parquet` {r['series_sha256']}; sha256 файлов MON full (зерно:sha) {r['mon_sha256']}; sha256 замыкания кода {r['code_sha256']}; время {r['seconds']} с.", "",
        "Статус: результат ворот цели. Таблицы по годам и версии — `lgbm_itog` после решения дирижёра. Кандидаты между собой по full не сравниваются (Л-004, Т14).", ""])


def write(paths: W.Paths, r: dict) -> None:
    paths.doc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: r[k] for k in FIELDS}]).to_csv(paths.result_csv, index=False)
    paths.result_md.write_text(render(r), encoding="utf-8")


def recompute(paths: W.Paths, sha: str) -> dict:
    """Результат по записанному ряду (rv, f, g2): М17 full, dev-часть по ключам проверенного ряда базы, строки гэпа; остальное — из записанного csv."""
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    S = pd.read_parquet(paths.series)
    S["date"] = pd.to_datetime(S["date"])
    dev = run.final_rows(paths, S)
    return collect(paths.cand, S, S["f"].to_numpy(), S["g2"].to_numpy(), dev, sha, hashlib.sha256(paths.series.read_bytes()).hexdigest(), float(old["seconds"]),
                   old["base_m17_full"], old["base_series_max_dlnF"], json.loads(old["events_dropped"]), json.loads(old["target_rows"]))
