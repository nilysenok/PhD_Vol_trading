"""Результат ворот версии `.K`: числа `lgbm_h22g.results` (М17 full, dev-часть, sha) плюс строки без даты цели по годам, строки, где плановая дата ≠ фактической, и строки гэпа по годам (K1).

Пересчёт для `--check` — из записанного ряда (`date, ticker, rv, f, tcal, tpan[, g2]`): сырых данных не читает, ничего не пишет.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22g import results as RG, run
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22m import window as W

TOL = RG.TOL
FIELDS = RG.FIELDS + ("calendar_sha256", "target_by_year", "gap_rows_by_year")
CHECKED = RG.CHECKED + ("target_by_year", "gap_rows_by_year")


def by_year(date, tcal, tpan, g2) -> tuple:
    """(строки / без даты цели / плановая ≠ фактической по годам даты d — json; строки гэпа по годам — json или «-»)."""
    yr, nat = pd.DatetimeIndex(date).year.to_numpy(), pd.isna(tcal)
    diff = ~nat & (np.asarray(tcal, "datetime64[ns]") != np.asarray(tpan, "datetime64[ns]"))
    t = {int(y): {"rows": int((yr == y).sum()), "no_date": int(nat[yr == y].sum()), "differs_from_panel": int(diff[yr == y].sum())} for y in np.unique(yr)}
    g = "-" if g2 is None else json.dumps(layer.gap_counts(np.asarray(date, "datetime64[ns]"), g2)["by_year"], sort_keys=True)
    return json.dumps(t, sort_keys=True), g


def collect(cand: W.Cand, D: pd.DataFrame, f: np.ndarray, dev: np.ndarray, sha: str, series_sha: str, seconds: float, base: str, tcal, tpan, g2, cal_sha: str) -> dict:
    r = RG.collect(cand, D, f, dev, sha, series_sha, seconds, base)
    r["target_by_year"], r["gap_rows_by_year"] = by_year(D["date"].to_numpy("datetime64[ns]"), tcal, tpan, g2)
    r["calendar_sha256"] = cal_sha
    return r


def line(r: dict) -> str:
    return RG.line(r)


def render(r: dict) -> str:
    return "\n".join([
        f"# VOROTA_REZULTAT — ворота (исправленный календарь), кандидат {r['candidate']} (h{r['h']})", "",
        f"**{r['status'].capitalize()}**: М17 full {float(r['m17_full']):.6f} при цели ≤ {float(r['goal']):.3f} (QLIKE шкалы О, годы даты 2017–2025; «≤», ровно цель — пройдены).", "",
        f"- Строк {r['rows']}, дат {r['dates']}, {r['first_date']} … {r['last_date']}; данные с датой ≥ 2026-03-02 не читались (предикат при чтении).",
        f"- М17 dev кандидата (dev-часть полного прогона, побитно равная dev-ряду листа В10-KALK): {float(r['m17_dev']):.6f}.",
        f"- База F3 full, прочитанная теми же функциями: {float(r['base_m17_full']):.6f} (известное 0,928004, допуск 5e-7).",
        f"- Дата цели по календарю на d по годам даты d (строк / без даты цели / плановая ≠ фактической по панели бумаги): {r['target_by_year']}.",
        f"- Строки гэпа K1 по годам даты d: {r['gap_rows_by_year']}.",
        f"- sha256 ряда `{r['candidate']}.full.h22.parquet` {r['series_sha256']}; sha256 файлов MON full (зерно:sha) {r['mon_sha256']}; sha256 календаря {r['calendar_sha256']}; sha256 замыкания кода {r['code_sha256']}; время {r['seconds']} с.", "",
        "Статус: результат ворот цели. Таблицы по годам и версии — `lgbm_itog` после решения дирижёра. Версия `.K` заменяет прежнюю строку ворот независимо от знака изменения (правило записано до счёта).", ""])


def write_series(paths: W.Paths, D: pd.DataFrame, f, tcal, tpan, g2) -> str:
    df = D[["date", "ticker", "rv"]].assign(f=f, tcal=tcal, tpan=tpan)
    if g2 is not None:
        df["g2"] = g2
    paths.series.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.series.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(paths.series)
    return hashlib.sha256(paths.series.read_bytes()).hexdigest()


def write(paths: W.Paths, r: dict) -> None:
    paths.doc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: r[k] for k in FIELDS}]).to_csv(paths.result_csv, index=False)
    paths.result_md.write_text(render(r), encoding="utf-8")


def recompute(paths: W.Paths, sha: str) -> dict:
    """Результат по записанному ряду; база, время и sha календаря — из записанного csv."""
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    S = pd.read_parquet(paths.series)
    S["date"] = pd.to_datetime(S["date"])
    dev = run.final_rows(paths, S)
    g2 = S["g2"].to_numpy() if "g2" in S.columns else None
    return collect(paths.cand, S, S["f"].to_numpy(), dev, sha, hashlib.sha256(paths.series.read_bytes()).hexdigest(), float(old["seconds"]), old["base_m17_full"],
                   S["tcal"].to_numpy("datetime64[ns]"), S["tpan"].to_numpy("datetime64[ns]"), g2, old["calendar_sha256"])
