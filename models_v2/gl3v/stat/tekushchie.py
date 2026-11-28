"""DM_TEKUSHCHIE.csv — текущая матрица сравнений гибрида (Р4-STAT, п. 6): 9 основных, 9 расширенных, 3 сравнения H1.x; окна dev и full. CLI: `--write` | `--check`.

Технический прогон модуля `stat`, не вывод по H1: гибрид = резерв, подпись по (47). Тест — DM на D_t (HLN, одностороннее «гибрид лучше»), бутстрап по датам B = 9999,
Холм по каждому семейству и окну с объявленным m (9 / 9 / 3), статусы по (45). N испытаний реестра — справочный столбец, записан при `--write`; `--check` его не пересчитывает.
"""
from __future__ import annotations

import csv
import sys

import numpy as np

from ..common import reestr
from . import boot, core, family
from . import series as S
from .csvio import run, to_text
from .tek_rows import comparisons, hybrid

OUT = S.STAT / "DM_TEKUSHCHIE.csv"
COLS = ["family", "window", "h", "hybrid", "base", "T", "lag", "m17_hybrid", "m17_base", "hybrid_better_pct", "dm_hln", "p1", "p_holm", "p_boot", "p_boot_holm", "status",
        "n_registry", "note"]


def one(h: int, window: str, fam: str, base_label: str, load) -> dict:
    row = {"family": fam, "window": window, "h": h, "base": base_label}
    try:
        hy, sig = hybrid(h, window)
        row["hybrid"] = sig
        base = load()
    except S.NoSeries as e:
        return row | {"hybrid": row.get("hybrid", ""), "status": "нет ряда", "note": str(e)}
    L = core.pair_losses(hy, base, h, window)
    try:
        core.require_years(L, window)
    except core.m17.M17Refusal as e:
        return row | {"status": "нет ряда", "note": f"ряд базы не покрывает окно: {e}"}
    r = core.dm_m17([], [], h, window, L=L)
    row |= {"T": r["T"], "lag": r["lag"], "m17_hybrid": r["m17_a"], "m17_base": r["m17_b"], "hybrid_better_pct": r["rel_pct"], "dm_hln": r["dm_hln"], "p1": r["p1"]}
    if r["degenerate"]:
        return row | {"p_boot": 1.0, "note": "ряды тождественны (резерв = база): D_t ≡ 0, тест не определён, p = 1"}
    return row | {"p_boot": boot.boot_m17(L, h, boot.B_MAIN)["p_boot"]}


def adjust(rows: list) -> None:
    """Холм по семейству и окну (m объявлено), статусы по (45); строки без p (нет ряда) в поправку не входят."""
    for fam in family.FAMILIES:
        for w in ("dev", "full"):
            ix = [i for i, r in enumerate(rows) if r["family"] == fam and r["window"] == w and "p1" in r]
            if not ix:
                continue
            ph = family.holm_family([rows[i]["p1"] for i in ix], fam)
            pb = family.holm_family([rows[i]["p_boot"] for i in ix], fam)
            for i, a, b in zip(ix, ph, pb):
                rows[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status": family.status(float(a), rows[i]["p_boot"])}


def existing_n() -> int | None:
    if not OUT.exists():
        return None
    with open(OUT, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            return int(r["n_registry"]) if r["n_registry"] else None
    return None


def build(n_reg: int | None) -> str:
    rows = [one(h, w, *c) for w in ("dev", "full") for h in (1, 5, 22) for c in comparisons(h, w)]
    adjust(rows)
    for r in rows:
        r["n_registry"] = n_reg
        extra = "H1.x: новая против первоначальной (печатной) — третье семейство; " if r["family"] == "h1x" else ""
        scope = "окно dev — разработка, ряд гибрида выбран на dev; " if r["window"] == "dev" else ""
        r["note"] = f"технический прогон модуля, не вывод по H1; {scope}{extra}{r.get('note', '')}".rstrip("; ")
    order = {f: i for i, f in enumerate(family.FAMILIES)}
    rows.sort(key=lambda r: (order[r["family"]], r["window"] != "dev", r["h"], r["base"]))
    return to_text(rows, COLS)


def main(argv: list) -> int:
    return run(argv, OUT, lambda: build(existing_n() if argv == ["--check"] else reestr.n_program()), "tekushchie", snap=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
