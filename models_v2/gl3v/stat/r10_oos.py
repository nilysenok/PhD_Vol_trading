"""Р7-FX4, толкование (127): окно 2022–2025 для значимости R10 (`stat.r10_znach`): пары с датой цели t⁺ ≥ 01.01.2022 — вне окна выбора dev (t⁺ ≤ 31.12.2021); не отложенная выборка 2026.

Чистые функции окна (ключи, таблица потерь, М17 / Δ / DM, Холм тем же семейством) и расчёт при `--write` по сохранённым рядам и снимку манифестов `final_FIX.json` (те же версии, что у `FINAL_ZH*`).
p — DM (HLN), односторонний «гибрид лучше», без бутстрапа; Холм — с объявленным числом гипотез семейства (`final_stat.FAMILIES`). Данные ≥ 2026-03-02 не читаются (панель full — до 2026-02-27, ряды — до 2025).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from . import r9_znach as Z

FINAL_SNAP = Z.P + "STAT/INPUTS/final_FIX.json"
OOS_FROM = pd.Timestamp("2022-01-01")
OOS_LAST_YEAR = 2025
OOS_YEARS = (2022, 2023, 2024, 2025)
FAMS = {"ZH1": "main", "ZH1R": "recommended", "ZH2": "extended"}  # ключ источника -> семейство `final_stat.FAMILIES`


def oos_keys(pairs: pd.DataFrame, start: pd.Timestamp | None = None) -> pd.MultiIndex:
    """Ключи (дата, бумага) пар окна 2022–2025: цель известна (y > 0), дата прогноза в 2017–2025, дата цели t⁺ (`tp`) не раньше `start` (по умолчанию 01.01.2022)."""
    start = OOS_FROM if start is None else start
    p = pairs[(pairs["y"] > 0) & (pairs["date"].dt.year.between(2017, OOS_LAST_YEAR)) & (pairs["tp"] >= start)]
    return pd.MultiIndex.from_frame(p[["date", "ticker"]])


def oos_window(L: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    """Строки таблицы потерь пары `L` из окна 2022–2025 (ключи `oos_keys`)."""
    return L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(keys)].reset_index(drop=True)


def oos_stat(L: pd.DataFrame, h: int) -> dict:
    """М17 обоих рядов, Δ, % (плюс — гибрид лучше), DM (HLN) и односторонний p на таблице потерь окна 2022–2025 (годы окна — все годы таблицы, включая хвост 2021 с t⁺ в 2022)."""
    from . import core  # noqa: PLC0415

    r = core.dm_m17([], [], h, L=L)
    return {"m17_new": r["m17_a"], "m17_base": r["m17_b"], "delta_pct": r["rel_pct"], "dm_hln": r["dm_hln"], "p1": r["p1"], "T": r["T"], "n_rows": r["n_rows"]}


def holm_oos(rows: list) -> None:
    """Холм на окне 2022–2025 по каждому семейству: m — объявленное число гипотез (как на full), строки без ряда (нет `p1`) не входят."""
    from . import final_stat as FS  # noqa: PLC0415

    for fam in FS.FAMILIES:
        ix = [i for i, r in enumerate(rows) if r["family"] == fam and "p1" in r]
        if ix:
            for i, a in zip(ix, FS.holm_decl([rows[i]["p1"] for i in ix], fam)):
                rows[i]["p_holm"] = float(a)


def _comparisons(h: int, R, S, tek_rows) -> tuple:
    """(кадры гибрида, подпись, список (семейство, гипотеза, подпись базы, загрузчик кадров базы)) — те же сравнения, что у full-строк `final_rows.plan`."""
    hy, sig = tek_rows.hybrid(h, "full")
    todo = []
    for fam, which, sfx in (("main", "exact", ""), ("recommended", "rec", "r")):
        for m in R.BASES:
            bf, bid = R.base_frames(h, m, "full", which)
            todo.append((fam, R.HYP_OF[m] + sfx, f"{m}: {bid}", lambda bf=bf: bf))
    todo += [("extended", f"ext:{key}", lab, lambda key=key: S.current(key, h)) for key, lab in tek_rows.EXT]
    return hy, sig, todo


def _one(row: dict, hy: list, get, keys, h: int) -> dict:
    """Строка окна: потери пары на full (сверка М17 full с источником) → окно 2022–2025 → показатели; нет ряда / ключи / бумаги — `data = нет` с причиной."""
    from ..common import evalq, m17  # noqa: PLC0415
    from ..common.m17_table import WINDOWS  # noqa: PLC0415
    from . import core, series as S  # noqa: PLC0415

    try:
        L = core.pair_losses(hy, get(), h, "full")
        core.require_years(L, "full")
        row["m17_full_new"] = float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS["full"]))["a"])
        Lw = oos_window(L, keys)
        miss = [y for y in OOS_YEARS if y not in set(Lw["year"].unique())]
        if miss:
            raise m17.M17Refusal(f"нет строк за годы {miss} окна 2022–2025")
        return row | {"data": "да"} | oos_stat(Lw, h)
    except (S.NoSeries, evalq.KeyMismatch, m17.M17Refusal) as e:
        return row | {"data": "нет", "note": str(e)}


def compute_oos(root: Path) -> list:
    """Строки окна 2022–2025 по сравнениям основного, рекомендованного и расширенного семейств; версии — из снимка `final_FIX.json`; Холм объявленным m."""
    from ..common import data  # noqa: PLC0415
    from . import final_rows as R, series as S, tek_rows  # noqa: PLC0415

    snap = root / FINAL_SNAP
    if not snap.is_file():
        raise Z.ZnachError(f"нет снимка {FINAL_SNAP} (сначала `stat.final --write`)")
    out = []
    with S.use_snapshot(json.loads(snap.read_text(encoding="utf-8"))):
        panel = data.load("full")
        for h in (1, 5, 22):
            keys = oos_keys(data.pairs(panel, h))
            hy, sig, todo = _comparisons(h, R, S, tek_rows)
            out += [_one({"family": fam, "h": str(h), "hyp": hyp, "base": base, "hybrid": sig}, hy, get, keys, h) for fam, hyp, base, get in todo]
    holm_oos(out)
    return out


def sha_rows(rows: list) -> str:
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def consistency(inp: dict, oos: list) -> list:
    """Сверка строк окна 2022–2025 со строками full источника: семейство, подпись базы и канала, М17 гибрида на full (допуск 1e-9). Пусто — сошлось."""
    bad = []
    for k, fam in FAMS.items():
        src = {(r["h"], r["hyp"]): r for r in inp[k]["rows"] if r["window"] == "full" and r.get("data", "да") == "да"}
        mine = {(r["h"], r["hyp"]): r for r in oos if r["family"] == fam and r.get("data") == "да"}
        for key in sorted(set(src) | set(mine)):
            s, o = src.get(key), mine.get(key)
            if s is None or o is None:
                bad.append(f"{fam} h{key[0]} {key[1]}: строка с данными есть только в {'окне 2022–2025' if s is None else 'источнике full'}")
            elif o["base"] != s["base"] or o["hybrid"] != s["hybrid"] or abs(o["m17_full_new"] - float(s["m17_new"])) > 1e-9:
                bad.append(f"{fam} h{key[0]} {key[1]}: версии или М17 full окна 2022–2025 не совпали с {Z.SRC[k]}")
    return bad
