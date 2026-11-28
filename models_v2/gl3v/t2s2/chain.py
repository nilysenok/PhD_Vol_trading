"""Р5-SIMPXGB: лестницы по измерениям (50) и комбинация (карточка §2–§3). Решение — (42) против базы (59); справочно — против последней принятой ступени."""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.t2s2 import sel, spec as S

_ROW: dict = {}


def combos_path(h: int):
    return S.OUT / f"combos_h{h}.json"


def combos(h: int) -> dict:
    """Зарегистрированные комбинации: id → {tips, cfg}."""
    p = combos_path(h)
    return json.loads(p.read_text()) if p.exists() else {}


def cfg_by_id(k: str, h: int) -> S.Cfg:
    return S.Cfg(**combos(h)[k]["cfg"]) if k in combos(h) else S.cfg_of(h, k)


def desc_of(k: str, h: int) -> str:
    return S.CAND[h][k][1] if k in S.CAND[h] else "комбинация вершин лестниц: " + ", ".join(f"{d}={t}" for d, t in combos(h)[k]["tips"].items())


def done(k: str, h: int) -> bool:
    return all(p.exists() for p in S.paths(k, h))


def verify_raw(k: str, h: int) -> None:
    """Ряд выровнен с панелью: факт совпал с y{h}, бумаг 17, годы 2017–2025, прогноз положителен (сдвиг +1 день и подмена факта не проходят)."""
    from models_v2.gl3v.kal import calc as kcalc
    P = kcalc._tp_table()[["date", "ticker", f"y{h}"]]
    for d in sel.raw_frames(k, h):
        m = d.merge(P, on=["date", "ticker"], how="left")
        if not np.allclose(m["rv"], m[f"y{h}"], rtol=1e-9) or d["ticker"].nunique() != 17 or not (d["f"] > 0).all():
            raise ValueError(f"{k} h{h}: ряд не выровнен с панелью")


def base_row(h: int) -> dict:
    kl = S.BASE_KL[h]
    return {"id": "B", "pick": kl, "dev": sel.m17_pair("B", h, kl, "dev"), "full": sel.m17_pair("B", h, kl, "full"), "state": "база (наиболее точная, (59))"}


def one(k: str, h: int, prev: str | None) -> dict:
    """Строка ступени k: КЛ на собственном ряде, (42) против базы, справочно против последней принятой `prev`, устойчивость; full — только принятой."""
    if (k, h) in _ROW:
        return _ROW[(k, h)]
    verify_raw(k, h)
    rows, pick = sel.rows_dev(k, h)
    cand, base = sel.final_frames(k, h, pick), sel.final_frames("B", h, S.BASE_KL[h])
    r = sel.ni(cand, base, h)
    out = {"id": k, "pick": pick, "cal_rows": rows, "ni": r, "prev": prev, "dev": sel.m17_pair(k, h, pick, "dev"), "steady": sel.steadiness(cand, base, h),
           "state": "принята" if r["accepted"] else "не принята"}
    if prev is not None:
        pk = _ROW[(prev, h)]["pick"]
        out["ni_prev"] = sel.ni(cand, sel.final_frames(prev, h, pk), h)
    if r["accepted"]:
        out["full"] = sel.m17_pair(k, h, pick, "full")
    _ROW[(k, h)] = out
    return out


def ladder_status(h: int, dim: str) -> list:
    """Строки лестницы по порядку: считанные до первого не прошедшего; остальные — «не считался» / «после остановки»."""
    out, prev, stop = [], None, False
    for k in S.ladder(h, dim):
        if stop:
            out.append({"id": k, "state": "после остановки не считался"})
        elif not done(k, h):
            out.append({"id": k, "state": "не считался"})
            stop = True
        else:
            r = one(k, h, prev)
            out.append(r)
            stop = r["state"] != "принята"
            prev = k if r["state"] == "принята" else prev
    return out


def tips(h: int) -> dict:
    """Измерение → вершина (последняя принятая ступень лестницы); измерения без принятых ступеней не входят."""
    t = {}
    for d in S.DIMS:
        ok = [r["id"] for r in ladder_status(h, d) if r["state"] == "принята"]
        if ok:
            t[d] = ok[-1]
    return t


def pending(h: int) -> list:
    """Ступени лестниц, которые считаются следующими (первая «не считался» в каждой лестнице)."""
    return [r["id"] for d in S.DIMS for r in ladder_status(h, d) if r["state"] == "не считался"]


def combo_rows(h: int) -> list:
    return [one(k, h, None) for k in combos(h) if done(k, h)]


def next_combo(h: int) -> dict | None:
    """Следующая комбинация (карточка §3): все вершины; после отказа — без измерения с наибольшей одиночной потерей; None — лестницы не кончены, комбинация принята или m < 2."""
    if pending(h):
        return None
    t, cs = dict(tips(h)), combos(h)
    while len(t) >= 2:
        kid = f"K{len(t)}"
        if kid not in cs:
            return {"id": kid, "tips": t, "cfg": S.combo_cfg(h, t).__dict__}
        if not done(kid, h) or one(kid, h, None)["state"] == "принята":
            return None
        worst = max(t, key=lambda d: (one(t[d], h, None)["ni"]["loss_pct"], -S.DIMS.index(d)))
        t.pop(worst)
    return None


def all_done(h: int) -> list:
    """Все считанные ступени h (лестницы по порядку измерений, затем комбинации по убыванию m)."""
    ids = [k for d in S.DIMS for k in S.ladder(h, d) if done(k, h)]
    return ids + sorted((k for k in combos(h) if done(k, h)), key=lambda x: -len(combos(h)[x]["tips"]))


def accepted_ids(h: int) -> list:
    ids = [r["id"] for d in S.DIMS for r in ladder_status(h, d) if r["state"] == "принята"]
    return ids + [r["id"] for r in combo_rows(h) if r["state"] == "принята"]


def recommended(h: int, cx) -> str:
    """Простейшая принятая версия по (43): меньше листьев на модель, затем меньше входов, затем меньше моделей; иначе база. `cx` — id → сложность."""
    ids = accepted_ids(h)
    return min(ids, key=lambda k: (cx[k]["leaves_model"], cx[k]["features"], cx[k]["n_models"])) if ids else "B"
