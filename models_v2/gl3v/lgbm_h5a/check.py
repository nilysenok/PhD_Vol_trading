"""`--check`: ничего не пишет и сырых данных не читает.
Если ворота открывались (есть VOROTA_REZULTAT.* или ряд full) — пересчёт результата из записанного ряда full и сверка с csv / md, sha ряда и кода.
Иначе — проверка dev-артефактов: dev-ряд версии, отметка dev-equal (sha кода, М17 dev = пересчёту по dev-ряду).
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from models_v2.gl3v.lgbm_h5a import closure, dev, results, spec


def problems(paths: spec.Paths) -> list:
    need = (paths.result_csv, paths.result_md, paths.full_series)
    if (miss := [p.name for p in need if not p.exists()]):
        return [f"нет файлов результата: {miss}"]
    old = pd.read_csv(paths.result_csv, dtype=str).iloc[0].to_dict()
    S = pd.read_parquet(paths.full_series)
    new = results.summarize(S)
    bad = [f"{k}: записано {old[k]}, пересчёт {new[k]}" for k in results.CHECKED_NUM if abs(float(old[k]) - float(new[k])) > results.TOL]
    bad += [f"{k}: записано {old[k]}, пересчёт {new[k]}" for k in results.CHECKED_STR if str(old[k]) != str(new[k])]
    if old["candidate"] != spec.NAME:
        bad.append(f"кандидат в результате {old['candidate']} ≠ {spec.NAME}")
    if old["series_sha256"] != hashlib.sha256(paths.full_series.read_bytes()).hexdigest():
        bad.append("sha ряда full в результате ≠ файлу")
    if old["code_sha256"] != closure.code_sha():
        bad.append("sha кода в результате ≠ текущему (код менялся после ворот)")
    if paths.result_md.read_text(encoding="utf-8") != results.render({**new, "candidate": old["candidate"], "code_sha256": old["code_sha256"], "series_sha256": old["series_sha256"],
                                                                     "base_known": old["base_known"]}):
        bad.append("VOROTA_REZULTAT.md расходится с пересборкой")
    return bad


def dev_problems(paths: spec.Paths) -> list:
    if not paths.dev_series.exists() or not paths.marker.exists():
        return ["нет dev-ряда версии или отметки dev-equal"]
    m = json.loads(paths.marker.read_text(encoding="utf-8"))
    S = pd.read_parquet(paths.dev_series)
    bad = []
    if abs(dev.m17_of_series(S) - float(m["m17_dev"])) > results.TOL:
        bad.append("М17 dev в отметке ≠ пересчёту по dev-ряду")
    if m.get("code_sha256") != closure.code_sha():
        bad.append("sha кода в отметке dev-equal ≠ текущему")
    if m.get("dev_series_sha256") != hashlib.sha256(paths.dev_series.read_bytes()).hexdigest():
        bad.append("sha256 dev-ряда ≠ записанному в отметке")
    if m.get("status") != "OK" or not m.get("max_abs_dlnF", 1.0) <= spec.DEV_TOL:
        bad.append("отметка dev-equal без max |Δ ln F| ≤ 1e-12")
    if pd.to_datetime(S["date"]).max() > spec.CUT_DEV:
        bad.append("в dev-ряду дата позже 31.12.2021")
    return bad


def main(paths: spec.Paths) -> int:
    done = paths.result_csv.exists() or paths.result_md.exists() or paths.full_series.exists()
    bad = problems(paths) if done else dev_problems(paths)
    print(("check: OK" if done else "check(dev): OK") if not bad else "check: РАСХОЖДЕНИЕ " + "; ".join(bad))
    return 1 if bad else 0
