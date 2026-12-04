"""`--check`: ничего не пишет и сырых данных не читает.
Если ворота открывались (есть VOROTA_REZULTAT.* или ряд full) — пересчёт результата из записанного ряда и сверка с csv / md (как `lgbm_h22g.check`, плюс таблицы по годам).
Иначе — проверка dev-артефактов листа: dev-ряд версии, М17 dev и строки «всего» в `DEV_RAZLOZHENIE.csv`, sha файла календаря.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import closure, frame, results
from models_v2.gl3v.lgbm_h22m import window as W


def problems(paths: W.Paths) -> list:
    need = (paths.result_csv, paths.result_md, paths.series, paths.dev_series)
    if (miss := [p.name for p in need if not p.exists()]):
        return [f"нет файлов результата: {miss}"]
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    new = results.recompute(paths, old["code_sha256"])
    bad = [f"{k}: записано {old[k]}, пересчёт {new[k]}" for k in results.CHECKED
           if (abs(float(old[k]) - float(new[k])) > results.TOL if k in ("m17_full", "m17_dev") else str(old[k]) != str(new[k]))]
    if float(old["goal"]) != W.GOAL:
        bad.append(f"цель в результате {old['goal']} ≠ {W.GOAL}")
    if old["candidate"] != paths.cand.name:
        bad.append(f"кандидат в результате {old['candidate']} ≠ {paths.cand.name}")
    if paths.result_md.read_text(encoding="utf-8") != results.render({**new, "goal": old["goal"], "seconds": old["seconds"], "base_m17_full": old["base_m17_full"]}):
        bad.append("VOROTA_REZULTAT.md расходится с пересборкой")
    if old["code_sha256"] != closure.code_sha():
        bad.append("sha кода в результате ≠ текущему (код менялся после ворот)")
    if old["calendar_sha256"] != W.CAL_PIT_SHA:
        bad.append("sha календаря в результате ≠ записанному в window.py")
    return bad


def dev_problems(paths: W.Paths) -> list:
    """Dev-артефакты: ряд, таблица разложения и файл календаря согласованы."""
    for p in (paths.dev_series, paths.table, paths.cal_file):
        if not p.exists():
            return [f"нет dev-файла {p.name}"]
    S = pd.read_parquet(paths.dev_series)
    S["date"] = pd.to_datetime(S["date"])
    q, bad = run.m17_of(S, S["f"].to_numpy(), run.YEARS_DEV), []
    t = pd.read_csv(paths.table)
    row = t[t["год_даты_d"].astype(str) == "всего"]
    if len(row) != 1 or abs(float(row["M17_исправленный"].iloc[0]) - q) > results.TOL:
        bad.append("М17 dev в DEV_RAZLOZHENIE.csv не совпал с пересчётом по dev-ряду")
    if S["date"].max() > W.CUT_DEV:
        bad.append("в dev-ряду дата позже 31.12.2021")
    try:
        frame.check_cal_sha(paths.cal_file)
    except SystemExit as e:
        bad.append(str(e))
    return bad


def main(paths: W.Paths) -> int:
    gate_done = paths.result_csv.exists() or paths.result_md.exists() or paths.series.exists()
    bad = problems(paths) if gate_done else dev_problems(paths)
    print(("check: OK" if gate_done else "check(dev): OK") if not bad else "check: РАСХОЖДЕНИЕ " + "; ".join(bad))
    return 1 if bad else 0
