"""Генератор листа Р5-XGB: `python3 -m models_v2.gl3v.t2ust.build --write | --check`. Другой аргумент — отказ (rc 2), ничего не пишется.

`--write` берёт входы живых манифестов FIX, фиксирует снимок `USTOJCH_SNAP.json` (если его ещё нет) и пишет таблицы и отчёт. `--check` читает снимок, сверяет sha входных файлов,
пересобирает всё по снимку (не по живому манифесту, класс № 178) и сравнивает с файлами; ничего не пишет.
"""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from ..stat import series as S
from . import inputs as I, prost, render, tables as T, verdict as V

NAMES = {"fixcheck": "FIXCHECK", "tick": "TICK", "hydr": "HYDR", "loto": "LOTO", "cel": "CEL", "years": "YEARS", "seed": "SEED", "why": "WHY", "hydryear": "HYDRYEAR"}


def compute(snap: dict) -> dict:  # xtask: длинная — последовательная сборка таблиц по горизонтам
    """Все таблицы и текст отчёта по снимку входов. Возвращает {имя файла: текст}."""
    with S.use_snapshot(snap["fix"]):
        per = {}
        for h in I.HS:
            fr = T.load(h)
            per[h] = (fr, T.own(fr))
        tick = pd.concat([T.tick_rows(h, per[h][1]) for h in I.HS], ignore_index=True)
        tabs = {"tick": tick, "fixcheck": pd.concat([T.fixcheck_rows(h, tick, snap) for h in I.HS], ignore_index=True), "hydr": T.hydr_rows(tick),
                "loto": T.loto_rows(tick), "cel": pd.concat([T.cel_rows(h, per[h][1]) for h in I.HS], ignore_index=True),
                "years": pd.concat([T.years_rows(h, per[h][0]) for h in I.HS], ignore_index=True),
                "seed": pd.concat([T.seed_rows(h, per[h][0]) for h in I.HS], ignore_index=True),
                "why": pd.concat([T.why_rows(h, *per[h]) for h in I.HS], ignore_index=True),
                "hydryear": pd.concat([T.hydryear_rows(h, per[h][1]) for h in I.HS], ignore_index=True)}
    F = {h: V.facts(h, tabs["hydr"], tabs["loto"], tabs["years"], tabs["seed"]) for h in I.HS}
    P = {"decision": prost.decision_rows(tick), "check": prost.check_rows(tick)}
    snap_sha = hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()
    out = {f"USTOJCH_{n}.csv": tabs[k].to_csv(index=False, float_format="%.10g") for k, n in NAMES.items()}
    out |= {"USTOJCH_PROST.csv": P["decision"].to_csv(index=False, float_format="%.10g"), "USTOJCH_PROSTCHECK.csv": P["check"].to_csv(index=False, float_format="%.10g")}
    out["USTOJCH.md"] = render.head(snap_sha) + "\n" + render.sections(tabs, F, P)
    return out


def write() -> int:
    I.OUT.mkdir(parents=True, exist_ok=True)
    if not I.SNAP.exists():
        I.SNAP.write_text(json.dumps(I.make_snapshot(), sort_keys=True, indent=1), encoding="utf-8")
    snap = I.load_snapshot()
    bad = I.verify_snapshot(snap)
    if bad:
        print("ОТКАЗ: входы не совпадают со снимком:\n" + "\n".join(bad))
        return 1
    for name, text in compute(snap).items():
        (I.OUT / name).write_text(text, encoding="utf-8")
    print("записано")
    return 0


def check() -> int:
    snap = I.load_snapshot()
    bad = I.verify_snapshot(snap)
    for name, text in compute(snap).items():
        p = I.OUT / name
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            bad.append(f"{name}: расходится с пересборкой")
    print("OK: файлы совпали с пересборкой по снимку" if not bad else "ПРОВАЛ:\n" + "\n".join(bad))
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: --write | --check")
        return 2
    return write() if argv[0] == "--write" else check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
