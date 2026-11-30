"""T2S7: решение «улучшение» для кандидата (ES-потолок): A1–A7 `t2.rule.compare` против базы (спецификация `Kc` на тех же трёх зёрнах), строгий dev t⁺ ≤ 31.12.2021 (70), калибровка (24) на собственном ряде (37).

Решение — по спецификации кандидата и ВСЕМ её зёрнам (61, № 221 а): кадров меньше числа зёрен базы — отказ. Правило принятия не меняется (Ж-323 п. 8): порог A1 — 1,0 %, A2–A7 как в карточке C1.
Справкой (не критерий) печатается R2 LightGBM (`t3.post.compare`, `r2_pass`). Запись решения — один раз (`reg.save_decision`). Победитель при двух принятых — `winner` (по порядку простоты, `t2.rule.choose`).
"""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17_extra
from models_v2.gl3v.t2 import rule
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t2s5.case import Case
from models_v2.gl3v.t3 import post

dec = lad.dec


def _py(x):
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    raise TypeError(type(x))


def plain(o):
    """Объект с числами numpy → обычные типы Python (для JSON решения)."""
    return json.loads(json.dumps(o, default=_py))


def strict(d: pd.DataFrame, h: int) -> pd.DataFrame:
    """Строки строгого окна dev (t⁺ ≤ 31.12.2021, ключи dev-панели) — единственное определение окна (Д7, (70))."""
    return m17_extra.strict(d, h).reset_index(drop=True)


def seed_frames(C: Case, files, seeds, kl: str, label: str) -> dict:
    """{зерно: кадр date, ticker, rv, f, step, trees} строгого dev; f — после КЛ `kl`, посчитанной на этом же ряде (37). Кадров меньше зёрен — отказ."""
    raw = sel.raw_frames([[p] for p in files], C.h)
    if len(raw) != len(seeds):
        raise SystemExit(f"кадров {len(raw)}, зёрен {len(seeds)} — решение по спецификации идёт по всем зёрнам (№ 221 а)")
    out = {}
    for s, p, f in zip(seeds, files, sel.final_frames(raw, kl, label, C.h)):
        meta = pd.read_parquet(p, columns=["date", "ticker", "step", "trees"]).assign(date=lambda x: pd.to_datetime(x["date"]))
        d = f.merge(meta, on=["date", "ticker"], how="left")
        if d["step"].isna().any():
            raise SystemExit(f"{p}: у строк ряда нет шага или числа деревьев")
        out[int(s)] = strict(d, C.h)
    return out


def base_frames(C: Case) -> dict:
    return seed_frames(C, C.base_dev, C.seeds, C.base_kl, C.base_label)


def status(C: Case) -> list:
    """Строки по порядку объявления: id, состояние (принята | не принята | к счёту); ступени независимы (сетка объявлена до счёта), лестницы нет."""
    d = dec(C)
    return [{"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]} if k in d else {"id": k, "status": "к счёту"} for k in C.cand]


def next_ids(C: Case) -> list:
    return [r["id"] for r in status(C) if r["status"] == "к счёту"]


def decide(C: Case, k: str) -> dict:
    """A1–A7 кандидата k против базы; только в состоянии «к счёту», при регистрации всех пар и готовом ряде dev; запись один раз."""
    if k not in next_ids(C):
        raise SystemExit(f"{k}: решение недопустимо (к счёту: {next_ids(C)}) — ничего не записано")
    cfg, files = C.cfg_of(k), C.files(k, "dev", C.cfg_of(k).seeds)
    miss = [i for i in lad.need_ids(C, k) if i not in reg.have(C.h)]
    if miss or not all(p.exists() for p in files):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw = sel.raw_frames([[p] for p in files], C.h)
    if len(raw) != len(cfg.seeds) or set(cfg.seeds) != set(C.seeds):
        raise SystemExit(f"{k}: зёрна кандидата {cfg.seeds} не совпали с зёрнами базы {C.seeds} (№ 221 а) — ничего не записано")
    rows, pick = sel.rows_dev(raw, C.rid(k), C.h)
    base, cand = base_frames(C), seed_frames(C, files, cfg.seeds, pick, C.rid(k))
    A = rule.compare(base, cand, C.h, rule_thr(C))
    r2 = post.compare({s: d[["date", "ticker", "rv", "f"]] for s, d in base.items()}, {s: d[["date", "ticker", "rv", "f"]] for s, d in cand.items()}, C.h)
    braw = sel.raw_frames([[p] for p in C.base_dev], C.h)
    d = {"id": k, "cfg": asdict(cfg), "pick": pick, "cal_rows": rows, "A": plain(A), "r2": plain(r2) | {"pass": post.r2_pass(r2)},
         "dev": sel.m17_pair(raw, sel.final_frames(raw, pick, C.rid(k), C.h), C.h, "dev"), "base_dev": sel.m17_pair(braw, sel.final_frames(braw, C.base_kl, C.base_label, C.h), C.h, "dev"),
         "accepted": bool(A["pass"]), "series_sha": reg.sha_files(files)}
    reg.save_decision(C.decisions, d)
    return d


def rule_thr(C: Case) -> float:
    return float(C.state["thr"])


def winner(C: Case) -> str | None:
    """Принятая версия: единственная принятая; при двух — как `rule.choose`: более простая, если более сложная не лучше её ещё на ≥ 1,0 % при A2–A7. None — принятых нет."""
    d = dec(C)
    acc = [k for k in C.cand if k in d and d[k]["accepted"]]
    if not acc:
        return None
    win, fr = acc[0], {}
    for k in acc:
        fr[k] = seed_frames(C, C.files(k, "dev", C.seeds), C.seeds, d[k]["pick"], C.rid(k))
    for n in acc[1:]:
        if rule.compare(fr[win], fr[n], C.h, 1.0)["pass"]:
            win = n
    return win


def raw_of(C: Case, k: str, window: str = "dev") -> list:
    return lad.raw_of(C, k, window)


def fin_of(C: Case, k: str, window: str = "dev") -> list:
    return lad.fin_of(C, k, window)
