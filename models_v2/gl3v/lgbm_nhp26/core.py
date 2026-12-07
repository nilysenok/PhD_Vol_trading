"""Запуск горизонта: замок → расчёт версий → сверка с воротами (до печати числа) → запись ряда и результата → печать (один раз). Сбой после замка — запись об отказе, число не печаталось."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhp26 import guard, score, spec


def runner(hz: int, root: Path, threads: int):
    if hz == 1:
        from models_v2.gl3v.lgbm_nhp26 import h1
        return lambda: h1.run(root, threads, spec.OUT / "cache_h1")
    if hz == 5:
        from models_v2.gl3v.lgbm_nhp26 import h5
        return lambda: h5.run(root)
    from models_v2.gl3v.lgbm_nhp26 import h22
    return lambda: h22.run(root)


def finish(hz: int, res: dict, p: dict) -> dict:
    """Числа версий по двум периодам; М17 2017–2025 обязан равняться воротам (6 знаков) — иначе отказ без записи и без печати."""
    out, rows = {}, []
    for v, r in res.items():
        per = score.periods(score.table(r["frames"], r["col"]))
        want = spec.VERSIONS[v][3]
        if abs(per["full"] - want) > spec.TOL_M17:
            raise spec.Refusal(f"{v}: М17 2017–2025 {per['full']:.7f} ≠ воротам {want} (допуск {spec.TOL_M17}); результат не записан")
        out[v] = {**per, "gate_m17": want, "max_dln_vs_gate": r["mx"], "info": r["info"], "name": spec.VERSIONS[v][0]}
        for i, f in enumerate(r["frames"]):
            rows.append(f[["date", "ticker", "rv", "tp", r["col"]]].rename(columns={r["col"]: "f"}).assign(versiya=spec.VERSIONS[v][0], seed_i=i))
    ser = pd.concat(rows, ignore_index=True)
    guard.check_dates(ser, f"выходной ряд h{hz}")
    tmp = Path(p["series"]).with_suffix(".tmp")
    ser.to_parquet(tmp, index=False)
    os.replace(tmp, p["series"])
    Path(p["res_json"]).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    Path(p["res_md"]).parent.mkdir(parents=True, exist_ok=True)
    Path(p["res_md"]).write_text(render(hz, out), encoding="utf-8")
    return out


def render(hz: int, out: dict) -> str:
    lines = [f"# P26_REZULTAT h{hz}: строки 05.01–03.02.2026 (ничего не отбиралось; число напечатано один раз)", "",
             "| версия | 2017–2025 | 2017 — 03.02.26 | янв–фев 26 |", "|---|---|---|---|"]
    for v, r in out.items():
        lines.append(f"| {r['name']} | {r['full']:.6f} | {r['period']:.6f} | {r['jf']:.6f} |")
    lines += ["", "| версия | строк 2026 | бумаг | max dlnF |", "|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['n_jf']} | {r['t_jf']} | {r['max_dln_vs_gate']:.1e} |" for r in out.values()]
    lines += ["", "Часть 2017–2025 равна ряду ворот (сверка ≤ 1e-12); подробности — JSON рядом.", ""]
    return "\n".join(lines)


def run(hz: int, root: Path = spec.EXT, threads: int = 3) -> dict:
    p = spec.paths(hz)
    guard.take_lock(p)
    try:
        out = finish(hz, runner(hz, root, threads)(), p)
    except BaseException as e:  # сбой после замка: запись об отказе, число 2026 не печаталось
        guard.abort(p, e)
        raise
    for v, r in out.items():
        print(f"{r['name']}: М17 2017–2025 {r['full']:.6f}; 2017 — 03.02.2026 {r['period']:.6f}; янв–фев 2026 {r['jf']:.6f} (строк {r['n_jf']}, бумаг {r['t_jf']}); max|dlnF| ворота {r['max_dln_vs_gate']:.2e}")
    return out
