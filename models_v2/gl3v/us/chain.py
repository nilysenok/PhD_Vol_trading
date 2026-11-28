"""Р4-T23S: цепочка кандидатов по (50): от текущей рекомендованной простой версии вниз до первого не прошедшего (42)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.us import sel, spec as S

BASE_KL = "KL1"  # КЛ рекомендованных простых версий — выбор `KAL3_SEL.csv` на их собственных рядах


def next_to_compute(fam: str) -> str | None:
    """Следующий кандидат к счёту: первый, у кого нет ряда, при условии, что все предыдущие приняты; None — цепочка закончена или остановилась."""
    st = status(fam)
    for r in st:
        if r["state"] == "не считался":
            return r["id"]
        if r["state"] == "не принята":
            return None
    return None


def verify_raw(k: str) -> None:
    """Ряд k выровнен с панелью: факт совпал с y5 по ключу (сдвиг +1 день и подмена факта не проходят), бумаг 17, годы 2017–2025, прогноз положителен."""
    from models_v2.gl3v.kal import calc as kcalc
    P = kcalc._tp_table()[["date", "ticker", f"y{S.H}"]]
    for d in sel.raw_frames(k):
        m = d.merge(P, on=["date", "ticker"], how="left")
        if not np.allclose(m["rv"], m[f"y{S.H}"], rtol=1e-9) or d["ticker"].nunique() != 17 or not (d["f"] > 0).all():
            raise ValueError(f"{k}: ряд не выровнен с панелью (факт ≠ y{S.H}, бумаг ≠ 17 или прогноз ≤ 0)")
        if not d["date"].dt.year.between(2017, 2025).all():
            raise ValueError(f"{k}: строки вне 2017–2025")


def one(k: str, prev: str, prev_kl: str) -> dict:
    """Строка кандидата k против последней принятой `prev` (её КЛ — prev_kl)."""
    verify_raw(k)
    rows, pick = sel.rows_dev(k)
    r = sel.ni(sel.final_frames(k, pick), sel.final_frames(prev, prev_kl))
    fam = S.CAND[k][0]
    eid, ekl = S.EXACT[fam]
    ex = sser.version_frames(sser.find_version(S.H, eid, ekl), "dev")
    re_ = sel.ni(sel.final_frames(k, pick), ex)
    return {"id": k, "fam": fam, "prev": prev, "prev_kl": prev_kl, "pick": pick, "cal_rows": rows, "ni": r, "ni_exact": re_,
            "dev": sel.m17_pair(k, pick, "dev"), "full": sel.m17_pair(k, pick, "full"), "state": "принята" if r["accepted"] else "не принята"}


def base_row(fam: str) -> dict:
    b = S.BASE[fam]
    return {"id": b, "fam": fam, "pick": BASE_KL, "dev": sel.m17_pair(b, BASE_KL, "dev"), "full": sel.m17_pair(b, BASE_KL, "full"), "state": "база (рекомендована сейчас)"}


def status(fam: str) -> list:
    """Строки цепочки по порядку: считанные до первого не прошедшего; остальные — «не считался»."""
    out, prev, prev_kl, stop = [], S.BASE[fam], BASE_KL, False
    for k in S.CHAIN[fam]:
        if stop:
            out.append({"id": k, "fam": fam, "state": "после остановки не считался"})
            continue
        if not all(p.exists() for p in S.paths(k)):
            out.append({"id": k, "fam": fam, "state": "не считался"})
            stop = True
            continue
        r = one(k, prev, prev_kl)
        out.append(r)
        if r["state"] == "принята":
            prev, prev_kl = k, r["pick"]
        else:
            stop = True
    return out


def simplest(fam: str) -> str:
    """Простейшая прошедшая версия: последняя принятая, иначе база."""
    ok = [r["id"] for r in status(fam) if r["state"] == "принята"]
    return ok[-1] if ok else S.BASE[fam]


def _trees(k: str) -> list:
    """Числа деревьев по шагам ≤ 2025 и зёрнам из рядов/метаданных (LightGBM — мета шагов; XGBoost — столбец trees)."""
    if S.CAND.get(k, ("", ""))[0] == "XGB" or k == "Kv":
        out = []
        for p in S.paths(k):
            d = pd.read_parquet(p, columns=["step", "trees"])
            out += d[d["step"] <= 2025].drop_duplicates("step")["trees"].astype(int).tolist()
        return out
    out = []
    for p in S.paths(k):
        steps = json.loads(p.with_suffix(".json").read_text())["steps"]
        out += [s["n_trees"] for s in steps if s["year"] <= 2025]
    return out


def _leaves_cap(k: str) -> list:
    if S.CAND.get(k, ("", ""))[0] == "XGB" or k == "Kv":
        return [2 ** (S.CAND[k][2][1] if k in S.CAND else 6)]
    from models_v2.gl3v.us import lgbc
    from models_v2.gl3v.t3c5 import fit as f5
    sp = lgbc.spec_of(k) if k in S.CAND else f5.spec_of("U5", "full")
    return [int(e["num_leaves"]) for y, e in sp["hp_by_year"].items() if int(y) <= 2025]


def complexity(k: str) -> dict:
    """(43): признаки; деревья; потолок листьев; верхняя граница листьев = деревья × потолок (граница, не оценка); зёрна."""
    t, lv = _trees(k), _leaves_cap(k)
    x = (S.CAND.get(k, ("XGB" if k == "Kv" else "LGB",))[0] == "XGB") or k == "Kv"
    return {"id": k, "features": 8 if x else 23, "trees_mean": float(np.mean(t)), "trees_min": int(min(t)), "trees_max": int(max(t)),
            "leaves_cap_mean": float(np.mean(lv)), "leaves_cap_min": int(min(lv)), "leaves_cap_max": int(max(lv)),
            "leaves_bound": float(np.mean(t) * np.mean(lv)), "seeds": len(S.SEEDS)}
