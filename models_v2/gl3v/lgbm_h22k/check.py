"""`--check`: ничего не пишет и сырых данных не читает.
Если ворота открывались (есть VOROTA_REZULTAT.*) — пересчёт результата из записанного ряда и сверка с csv / md (как `lgbm_h22g.check`).
Иначе — проверка dev-артефактов листа: М17 dev, строки гэпа и sha из записанного dev-ряда против `*.dev_summary.json` и строки кандидата в `DEV_STUPENI.csv`.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import closure, results
from models_v2.gl3v.lgbm_h22k import window as W


def problems(paths: W.Paths) -> list:
    need = (paths.result_csv, paths.result_md, paths.series)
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
    full = {**new, "goal": old["goal"], "seconds": old["seconds"], "base_m17_full": old["base_m17_full"], "base_series_max_dlnF": old["base_series_max_dlnF"], "events_dropped": old["events_dropped"], "target_rows": old["target_rows"]}
    if paths.result_md.read_text(encoding="utf-8") != results.render(full):
        bad.append("VOROTA_REZULTAT.md расходится с пересборкой")
    if old["code_sha256"] != closure.code_sha():
        bad.append("sha кода в результате ≠ текущему (код менялся после ворот)")
    return bad


def dev_problems(paths: W.Paths) -> list:
    """Dev-артефакты: ряд, сводка и таблица ступеней согласованы."""
    for p in (paths.dev_series, paths.dev_summary, paths.rez_dir / "DEV_STUPENI.csv"):
        if not p.exists():
            return [f"нет dev-файла {p.name}"]
    S = pd.read_parquet(paths.dev_series)
    S["date"] = pd.to_datetime(S["date"])
    sm = json.loads(paths.dev_summary.read_text(encoding="utf-8"))
    q = run.m17_of(S, S["f"].to_numpy(), run.YEARS_DEV)
    bad = []
    if abs(q - sm["m17_dev"]) > results.TOL:
        bad.append(f"М17 dev: записано {sm['m17_dev']}, пересчёт {q}")
    if int((S["g2"] > 0).sum()) != sm["gap_rows"]:
        bad.append("строки гэпа в ряду ≠ сводке")
    if hashlib.sha256(paths.dev_series.read_bytes()).hexdigest() != sm["series_sha256"]:
        bad.append("sha dev-ряда ≠ сводке")
    if S["date"].max() > W.CUT_DEV:
        bad.append("в dev-ряду дата позже 31.12.2021")
    t = pd.read_csv(paths.rez_dir / "DEV_STUPENI.csv")
    row = t[t["id"] == paths.cand.name]
    if len(row) != 1 or abs(float(row["M17_dev"].iloc[0]) - q) > 1e-9:
        bad.append("строка кандидата в DEV_STUPENI.csv не совпала с пересчётом")
    return bad


def main(paths: W.Paths) -> int:
    gate_done = paths.result_csv.exists() or paths.result_md.exists() or paths.series.exists()
    bad = problems(paths) if gate_done else dev_problems(paths)
    print(("check: OK" if gate_done else "check(dev): OK") if not bad else "check: РАСХОЖДЕНИЕ " + "; ".join(bad))
    return 1 if bad else 0
