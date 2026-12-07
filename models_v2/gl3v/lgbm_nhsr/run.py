"""Сборка сравнения: те же строки у всех рядов горизонта, пары «новая—HAR-J», «прежняя—HAR-J», «новая—прежняя», тест 2019, по годам."""
from __future__ import annotations

import pandas as pd

from . import calc, series, spec
from .spec import SravError

GROUPS = {1: ["h1"], 5: ["h5"], 22: ["h22", "h22k"]}
PAIRS = (("NH", "new", "harj"), ("OH", "old", "harj"), ("NO", "new", "old"))  # (код, a, b): новая—HAR-J, прежняя—HAR-J, новая—прежняя


def _sv(group: str, name: str, frames: list, keys, known: float, ref: pd.DataFrame, check_tp: bool = False) -> dict:
    pos = int((frames[0]["rv"] > 0).sum())
    own = calc.own_m17(frames)
    mx_abs, mx_rel = calc.fact_drv([frames], ref, keys)
    tpm = None
    if check_tp and "tp" in frames[0]:
        a = frames[0].set_index(["date", "ticker"])["tp"]
        b = ref.drop_duplicates(["date", "ticker"]).set_index(["date", "ticker"])["tp"]
        a = a[a.index.isin(keys)]
        tpm = int((a != b.reindex(a.index)).sum())
    return {"group": group, "series": name, "rows_pos": pos, "common": len(keys), "outside": pos - len(keys), "max_abs_drv": mx_abs, "max_rel_drv": mx_rel,
            "tp_mismatch": tpm, "m17_own": own, "m17_known": known, "ok": abs(own - known) <= spec.TOL_KNOWN}


def _group_full(h: int, harj: dict, out: dict) -> None:
    vs = GROUPS[h]
    new = {v: series.new_full(v) for v in vs}
    old = {v: series.old_full(v) for v in vs}
    hj = harj["frames"][0]
    allf = [s["frames"] for s in (*new.values(), *old.values(), harj)]
    keys = calc.common_keys(allf)
    for v in vs:
        out["files"] += [(f"{kind} {v}", p, s) for kind, d in (("новая", new), ("прежняя", old)) for p, s in d[v]["files"]]
        out["sverka"] += [_sv(f"h{h}", f"новая {spec.NEW_ID[v]}", new[v]["frames"], keys, spec.KNOWN_NEW[v], hj, True),
                          _sv(f"h{h}", f"прежняя {spec.OLD_ID[v]}", old[v]["frames"], keys, spec.KNOWN_OLD[v], hj)]
    out["sverka"].append(_sv(f"h{h}", "HAR-J K14", harj["frames"], keys, spec.KNOWN_HARJ[h], hj))
    sets = {"new": new, "old": old}
    for v in vs:
        for code, a, b in PAIRS:
            fa = harj["frames"] if a == "harj" else sets[a][v]["frames"]
            fb = harj["frames"] if b == "harj" else sets[b][v]["frames"]
            L = calc.pair_L(fa, fb, keys, hj)
            base = {"pair": code, "variant": v, "h": h}
            out["rows"] += [base | r for r in calc.rows(L, h, spec.WINDOWS)]
            if code == "NH":
                y = calc.by_year(L, spec.YEARS)
                out["years"] += [base | {"year": int(i), "m17_a": r.a, "m17_b": r.b, "diff_pct": r.diff_pct} for i, r in y.iterrows()]


def _group_t19(h: int, harj: dict, t19: dict, out: dict) -> None:
    vs = [v for v in (("h1PO", "h1P") if h == 1 else GROUPS[h]) if v in t19]
    if not vs:
        return
    hj = harj["frames"][0]
    keys = calc.common_keys([t19[v]["frames"] for v in vs] + [harj["frames"]])
    out["sverka"].append(_sv(f"т2019 h{h}", "HAR-J K14 T2019", harj["frames"], keys, spec.KNOWN_HARJ_T19[h], hj))
    for v in vs:
        out["files"] += [(f"тест 2019 {v}", p, s) for p, s in t19[v]["files"]]
        out["sverka"].append(_sv(f"т2019 h{h}", f"тест {spec.T19_ID[v]}", t19[v]["frames"], keys, spec.KNOWN_T19[v], hj, True))
        L = calc.pair_L(t19[v]["frames"], harj["frames"], keys, hj)
        out["rows"] += [{"pair": "T19", "variant": v, "h": h} | r for r in calc.rows(L, h, {"2019": (2019,)}, ("A",))]


def build() -> dict:
    out = {"rows": [], "years": [], "sverka": [], "files": [], "t19_missing": []}
    t19 = {v: series.new_t19(v) for v in ("h5", "h22", "h22k")} | series.h1_t19()
    out["t19_missing"] = [v for v in ("h1PO", "h1P") if v not in t19]
    for h in (1, 5, 22):
        harj = series.harj(h)
        out["files"].append(("HAR-J full", *harj["files"][0]))
        _group_full(h, harj, out)
        hj19 = series.harj(h, t19=True)
        out["files"].append(("HAR-J T2019", *hj19["files"][0]))
        _group_t19(h, hj19, t19, out)
    return out


def refuse_if_bad(res: dict) -> None:
    bad = [f"{s['group']} {s['series']}: {s['m17_own']:.6f} ≠ {s['m17_known']:.6f}" for s in res["sverka"] if not s["ok"]]
    if bad:
        raise SravError("М17 ряда не равен записанному: " + "; ".join(bad))
