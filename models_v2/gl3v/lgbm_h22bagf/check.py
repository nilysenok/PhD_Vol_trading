"""`--check`: ничего не пишет и сырых данных не читает.
Если ворота открывались (есть VOROTA_REZULTAT.* или ряд full) — пересчёт результата из записанного ряда и сверка с csv / md; код, календарь и файл членов — с записанными sha.
Иначе — проверка dev-артефактов: отметка dev-equal с текущим sha кода, проверенный dev-ряд версии (М17 dev = записанному, даты ≤ 31.12.2021), файл календаря.
"""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.lgbm_h22bagf import closure, results, vorota, window as W
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import frame, window as WM

NUMERIC = ("m17_full", "m17_dev")
DICTS = ("m17_by_year", "m17_by_seed")


def _differs(k: str, old: str, new: str) -> bool:
    if k in NUMERIC:
        return abs(float(old) - float(new)) > results.TOL
    if k in DICTS:
        a, b = json.loads(old), json.loads(new)
        return set(a) != set(b) or any(abs(a[x] - b[x]) > results.TOL for x in a)
    return str(old) != str(new)


def problems(paths: W.Paths) -> list:
    need = (paths.result_csv, paths.result_md, paths.series, paths.dev_ref)
    if (miss := [p.name for p in need if not p.exists()]):
        return [f"нет файлов результата: {miss}"]
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    new = results.recompute(paths)
    bad = [f"{k}: записано {old[k]}, пересчёт {new[k]}" for k in results.CHECKED if _differs(k, old[k], new[k])]
    if float(old["goal"]) != W.GOAL:
        bad.append(f"цель в результате {old['goal']} ≠ {W.GOAL}")
    if old["candidate"] != paths.cand.name:
        bad.append(f"кандидат в результате {old['candidate']} ≠ {paths.cand.name}")
    if paths.result_md.read_text(encoding="utf-8") != results.render({**new, "goal": old["goal"]}):
        bad.append("VOROTA_REZULTAT.md расходится с пересборкой")
    if old["code_sha256"] != closure.code_sha():
        bad.append("sha кода в результате ≠ текущему (код менялся после ворот)")
    if old["calendar_sha256"] != WM.CAL_PIT_SHA:
        bad.append("sha календаря в результате ≠ записанному в window.py")
    if paths.members.exists() and old["members_sha256"] != vorota.file_sha(paths.members):
        bad.append("sha файла членов full ≠ записанному в результате")
    return bad


def dev_problems(paths: W.Paths, sha: str | None = None) -> list:
    """Dev-артефакты: отметка, проверенный dev-ряд и файл календаря согласованы."""
    for p in (paths.dev_ref, paths.cal_file):
        if not p.exists():
            return [f"нет dev-файла {p.name}"]
    bad = [why] if (why := vorota.marker_problem(paths, sha or closure.code_sha())) is not None else []
    S = pd.read_parquet(paths.dev_ref)
    S["date"] = pd.to_datetime(S["date"])
    if abs(run.m17_of(S, S["f"].to_numpy(), run.YEARS_DEV) - paths.cand.m17_dev) > W.M17_TOL:
        bad.append("М17 dev проверенного dev-ряда ≠ записанному")
    if S["date"].max() > W.CUTS["dev"]:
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
