"""`--check`: пересчёт результата ворот из записанного ряда и сверка с VOROTA_REZULTAT.csv / .md. Сырых данных не читает, ничего не пишет."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_h22g import closure, results
from models_v2.gl3v.lgbm_h22g import window as W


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
    if paths.result_md.read_text(encoding="utf-8") != results.render({**new, "goal": old["goal"], "seconds": old["seconds"], "base_m17_full": old["base_m17_full"]}):
        bad.append("VOROTA_REZULTAT.md расходится с пересборкой")
    if old["code_sha256"] != closure.code_sha():
        bad.append("sha кода в результате ≠ текущему (код менялся после ворот)")
    return bad


def main(paths: W.Paths) -> int:
    bad = problems(paths)
    print("check: OK" if not bad else "check: РАСХОЖДЕНИЕ " + "; ".join(bad))
    return 1 if bad else 0
