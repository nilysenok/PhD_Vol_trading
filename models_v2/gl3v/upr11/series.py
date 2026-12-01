"""UPR11: запись рядов выбранной ступени (dev и full) в `data/regen/gl3v/UPR11/`. Имя файла несёт окно: `UPR11.<клетка>.<ступень>.dev.parquet` и `….full.parquet` (класс № 223 а), рядом `.json` с id, sha кода, спецификацией и `files_by_window`.
Тот же движок `harj.series_of` и те же КЛ, что дали числа решения; готовый ряд не перезаписывается (№ 214). Ряды пишутся только у выбранной ступени (`choice.winner`)."""
from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd

from models_v2.gl3v.common import fix_h_s2 as S2
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.upr8 import evalr as E

from . import harj, lad, spec as S

TOL = 1e-6
STAGES = ("dev", "full")


def _winner(cell: str) -> tuple:
    d = json.loads(lad.dec_path(cell).read_text())
    w = d.get("choice", {}).get("winner")
    if not w:
        raise SystemExit(f"{cell}: выбранной ступени нет — ряды не пишутся")
    return d, next(s for s in d["steps"] if s["id"] == w)


def write(cell: str) -> list:
    d, st = _winner(cell)
    k = st["id"].split(".")[-1]
    lad.need_registered(cell, k)
    ps = [S.series_path(cell, k, s) for s in STAGES]
    if any(p.exists() for p in ps):
        raise SystemExit(f"ряд {st['id']} уже записан: {[p.name for p in ps if p.exists()]} (не перезаписывается)")
    cfg, h = S.cfg_of(cell, st["steps"]), S.cell_h(cell)
    raw = {s: harj.series_of(cfg, s) for s in STAGES}  # оба расчёта до первой записи
    pick, _, fin_dev = lad.kl_pick(raw["dev"], h, S.kls_of(cfg))
    if pick != st["kl"]:
        raise SystemExit("КЛ на dev не совпала с записанной в решении")
    fr = {"dev": fin_dev, "full": E.kl_of_full(cell, raw["full"], st["kl"])[0]}
    S.OUT.mkdir(parents=True, exist_ok=True)
    meta = {"id": st["id"], "code_sha": S.code_sha(), "cfg": asdict(cfg), "kl": st["kl"], "files_by_window": {s: p.name for s, p in zip(STAGES, ps)},
            "note": "окно dev — t⁺ ≤ 31.12.2021 (2017–2021), full — 2017–2025; КЛ выбрана на dev"}
    for s, p in zip(STAGES, ps):
        fr[s].to_parquet(p, index=False)
        p.with_suffix(".json").write_text(json.dumps({**meta, "stage": s, "n_rows": len(fr[s])}, indent=1, sort_keys=True, ensure_ascii=False))
    return [str(p) for p in ps]


def check(cell: str) -> list:
    """Только чтение: файлы есть, имя несёт окно, М17 ряда совпадает с решением (dev — шаг выбора, full — ворота), в dev-файле нет t⁺ позже 31.12.2021."""
    d = json.loads(lad.dec_path(cell).read_text())
    w = d.get("choice", {}).get("winner")
    if not w:
        return [f"{cell}: ряды не требуются (выбранной ступени нет)"] if list(S.OUT.glob(f"{S.PFX}.{cell}.*.parquet")) else []
    st, bad, k, h = next(s for s in d["steps"] if s["id"] == w), [], w.split(".")[-1], S.cell_h(cell)
    want = {"dev": st["m17_dev"], "full": d["full"][w]["m17_cand"]}
    for s in STAGES:
        p = S.series_path(cell, k, s)
        if f".{s}." not in p.name:
            bad.append(f"{p.name}: нет окна в имени")
        if not p.exists():
            bad.append(f"нет файла {p.name}")
            continue
        fr = sser.read_frame(p)
        if s == "dev" and pd.to_datetime(pd.read_parquet(p)["tp"]).max() > lad.DEV_END:
            bad.append(f"{p.name}: в dev-ряду цель позже 31.12.2021")
        m = S2._checks([fr], h, "KL0")[s]["M17"]
        if abs(m - want[s]) > TOL:
            bad.append(f"{p.name}: М17 {s} {m:.6f} против решения {want[s]:.6f}")
    return bad


def check_all() -> list:
    return [b for c in S.CELLS if lad.dec_path(c).exists() for b in check(c)]
