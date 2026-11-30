"""Р8-STAT (Ж-324 п. 5, 8, 3; толкование (131)): расчёт строк окна 2022–2025 и нового семейства R11 (часть `stat.r11_znach`; поведение не менялось при выносе из него)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from ..common import evalq, m17
from . import final_stat as FS
from . import r9_znach as Z
from . import r10_oos as O
from . import r11_calc as C
from .r11_text import KAL, NEW_FAM_KEY

HARC22 = "data/regen/gl3v/T1/T1c9.HARC22.full.h22.parquet"  # ряд HAR-C h22 цикла 9 (в манифесте FIX версии нет); КЛ1 — по закрытым парам (`series.calibrate_raw`)
HARC_KL = "KL1"  # Ж-324 п. 5: «HAR-C h5/h22 с КЛ1»
ZnachError = Z.ZnachError
P = Z.P
M7 = {"GRU": ("gru", "GRU (M7)"), "LSTM": ("lstm", "LSTM (M7)")}


def release_of(root: Path) -> int:
    got = {h: json.loads((root / P / f"FIX/FIX_h{h}.json").read_text(encoding="utf-8")).get("release") for h in (1, 5, 22)}
    if len(set(got.values())) != 1 or not isinstance(got[1], int):
        raise ZnachError(f"выпуск FIX в манифестах не один или не число: {got}")
    return got[1]


def kal_rows(root: Path) -> dict:
    with (root / KAL).open(encoding="utf-8", newline="") as f:
        return {(r["model"], int(r["h"])): r for r in csv.DictReader(f)}


def strong_specs(h: int, root: Path, S, tek_rows) -> list:
    """Сравнения нового семейства на горизонте h: (hyp, подпись базы, загрузчик кадров). HAR-C h5 — версия манифеста, КЛ — из манифеста; h22 — ряд цикла 9 + КЛ1; GRU, LSTM — КЛ из KAL_OSN (таблица (а))."""
    out = []
    if h == 5:
        v = next(v for v in S.fix_versions(5) if v["model"] == "HAR-C" and v["role"] == "exact")
        out.append(("S.HARC", f"HAR-C: {v['series_id']} ({v['kl']})", lambda v=v: S.version_frames(v, "full")))
    if h == 22:
        out.append(("S.HARC", f"HAR-C: T1c9.HARC22 ({HARC_KL}, КЛ по закрытым парам; в манифесте FIX версии нет)",
                    lambda: S.calibrate_raw([S.read_frame(root / HARC22)], 22, HARC_KL)))
    kr = kal_rows(root)
    for name, (key, lab) in M7.items():
        sel = kr[(name, h)]["selected"]
        path = root / "data/regen/gl3v/KAL" / f"KAL.{name}.{sel}.full.h{h}.parquet"
        out.append((f"S.{name}", f"{lab} ({sel})", (lambda p=path: [S.read_frame(p)]) if sel != "KL0" else (lambda k=key: S.current(k, h))))
    return out


def _eval(row: dict, hy: list, get, keys, h: int, m: int, full: bool) -> dict:
    """Строка пары: потери на full → окно 2022–2025 (М17, Δ, DM-p, бутстрап, MDE, стресс); full: статистика full считается здесь (новое семейство), у семейств R10 — из источника."""
    from ..common.m17_table import WINDOWS  # noqa: PLC0415
    from . import core, series as S  # noqa: PLC0415

    try:
        L = core.pair_losses(hy, get(), h, "full")
        core.require_years(L, "full")
        q = float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS["full"]))["a"])
        Lw = O.oos_window(L, keys)
        miss = [y for y in O.OOS_YEARS if y not in set(Lw["year"].unique())]
        if miss:
            raise m17.M17Refusal(f"нет строк за годы {miss} окна 2022–2025")
        st = O.oos_stat(Lw, h)
        out = row | {"data": "да", "m17_full_new": q} | st | C.oos_extras(L, Lw, h, st, m)
        if full:
            f = FS.pair_stats(L, h)
            out["full"] = {k: f[k] for k in ("m17_new", "m17_base", "delta_pct", "dm_hln", "p1", "p_boot", "T") if k in f}
        return out
    except (S.NoSeries, evalq.KeyMismatch, m17.M17Refusal) as e:
        return row | {"data": "нет", "note": str(e)}


def adjust(rows: list) -> None:
    """Холм окна 2022–2025 (DM-p и бутстрап-p) и full нового семейства: основные семейства — `final_stat.holm_decl` (m объявлено), новое — `r11_calc.holm_new` (m = 8, только свои строки)."""
    O.holm_oos(rows)
    for fam in FS.FAMILIES:
        ix = [i for i, r in enumerate(rows) if r["family"] == fam and "p1" in r]
        for i, a in zip(ix, FS.holm_decl([rows[i]["p_boot"] for i in ix], fam) if ix else []):
            rows[i]["p_boot_holm"] = float(a)
    ix = [i for i, r in enumerate(rows) if r["family"] == NEW_FAM_KEY and r.get("data") == "да"]
    if ix:
        for key, src in (("p_holm", "p1"), ("p_boot_holm", "p_boot")):
            for i, a in zip(ix, C.holm_new([rows[i][src] for i in ix])):
                rows[i][key] = float(a)
        for i, a in zip(ix, C.holm_new([rows[i]["full"]["p1"] for i in ix])):
            rows[i]["full"]["p_holm"] = float(a)
        for i, a in zip(ix, C.holm_new([rows[i]["full"]["p_boot"] for i in ix])):
            rows[i]["full"]["p_boot_holm"] = float(a)
    for r in rows:
        if r.get("data") == "да" and "p_holm" in r:
            r["status_oos"] = C.status_oos(r["p_holm"], r["p_boot"])
            r["power"] = C.power_note(r["delta_pct"], r["mde50_pct"], r["mde80_pct"], r["p_holm"])
            r["below_mde"] = C.below_mde(r["delta_pct"], r["mde50_pct"])


def compute(root: Path) -> list:
    """Все строки окна 2022–2025: семейства R10 (по снимку `final_FIX.json`) и новое семейство; Холм объявленным m."""
    import json as _j  # noqa: PLC0415

    from ..common import data  # noqa: PLC0415
    from . import final_rows as R, series as S, tek_rows  # noqa: PLC0415

    snap = root / O.FINAL_SNAP
    if not snap.is_file():
        raise ZnachError(f"нет снимка {O.FINAL_SNAP} (сначала `stat.final --write`)")
    out = []
    with S.use_snapshot(_j.loads(snap.read_text(encoding="utf-8"))):
        panel = data.load("full")
        for h in (1, 5, 22):
            keys = O.oos_keys(data.pairs(panel, h))
            hy, sig, todo = O._comparisons(h, R, S, tek_rows)  # noqa: SLF001
            out += [_eval({"family": fam, "h": str(h), "hyp": hyp, "base": base, "hybrid": sig}, hy, get, keys, h, FS.FAMILIES[fam], False) for fam, hyp, base, get in todo]
            out += [_eval({"family": NEW_FAM_KEY, "h": str(h), "hyp": hyp, "base": base, "hybrid": sig}, hy, get, keys, h, C.NEW_M, True) for hyp, base, get in strong_specs(h, root, S, tek_rows)]
    adjust(out)
    return out


def sha_rows(rows: list) -> str:
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def consistency(inp: dict, rows: list) -> list:
    """Сверка с источником: строки семейств R10 (версии, М17 гибрида full) — `r10_oos.consistency`; гибрид нового семейства на каждом h — тот же ряд (М17 full и подпись), что у основных строк."""
    bad = O.consistency(inp, [r for r in rows if r["family"] != NEW_FAM_KEY])
    main = {r["h"]: r for r in rows if r["family"] == "main" and r.get("data") == "да"}
    for r in (r for r in rows if r["family"] == NEW_FAM_KEY):
        ref = main.get(r["h"])
        if r.get("data") != "да":
            bad.append(f"новое семейство h{r['h']} {r['hyp']}: нет данных ({r.get('note', '')})")
        elif ref is None or r["hybrid"] != ref["hybrid"] or abs(r["m17_full_new"] - ref["m17_full_new"]) > 1e-9:
            bad.append(f"новое семейство h{r['h']} {r['hyp']}: гибрид не совпал с гибридом основных строк")
    n = {(r["h"], r["hyp"]) for r in rows if r["family"] == NEW_FAM_KEY}
    if len(n) != C.NEW_M:
        bad.append(f"в новом семействе {len(n)} гипотез, объявлено {C.NEW_M}")
    return bad
