"""Р5-VERS: общий прогон кандидата — выбор КЛ на своём ряде (24), решение (42) против базы."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

import vboot as B
import vlib as V
import vsel as S

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
OUT = V.ROOT + "docs/otchety/gl3v/VERIFY_R5S/"


def seeds_frames(paths: list, h: int, rv: str, f: str) -> list:
    return [V.frame(pd.read_parquet(V.RG + p), h, rv=rv, f=f) for p in paths]


def run(cid: str, raw: list, h: int, base: list, variants=S.ORDER, force: str | None = None) -> tuple:
    """Возвращает (строка итогов, таблица КЛ). `base` — уже откалиброванные кадры базы; force — КЛ задана (КЛ0-кандидат)."""
    sel = S.select(raw, h, variants)
    pick = force or sel["pick"]
    L = V.pair(S.final_frames(raw, pick), base, h, "dev")
    d = B.decision(L, h)
    row = {"id": cid, "h": h, "kl": pick, "m17": V.m17(L, "a"), "m17_base": V.m17(L, "b"), "loss": d["loss"], "up_replica": d["up_replica"],
           "up_own": d["up_own_mean"], "up_own_sd": d["up_own_sd"], "up_own_big": d["up_own_big"],
           "pass_own": B.verdict(d["loss"], d["up_own_big"]), "pass_replica": B.verdict(d["loss"], d["up_replica"])}
    cal = pd.DataFrame([{"id": cid, "h": h, "variant": v, **r} for v, r in sel["rows"].items()])
    return row, cal


def parse_md_rows(path: str, split_at: str | None = None) -> dict:
    """Строки таблиц отчёта `| id | … |`: {(секция, id): список ячеек}. Секции — по заголовкам «## … h5/h22»."""
    sec, out = "", {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("## "):
            sec = "h22" if "h22" in line else "h5"
        m = re.match(r"\|\s*(T2S2\.\w+|T2U\.Kv(?:\.r2)?)\s*\|(.*)", line)
        if m:
            out.setdefault((sec, m.group(1)), [c.strip() for c in m.group(2).strip().strip("|").split("|")])
    return out


def num(s: str):
    try:
        return float(s.replace("+", "").replace("−", "-"))
    except ValueError:
        return float("nan")
