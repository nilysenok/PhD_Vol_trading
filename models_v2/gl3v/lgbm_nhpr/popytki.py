"""Счёт попыток и открытий из первичных файлов: `VOROTA.csv`, замки `GATE_STARTED*` / `*.lock` / `*.GATE_LOCK`, записи `OPENINGS*.jsonl`, повторы `H1T19_*.json`.
Тексты отчётов не используются; журнал — только для ступеней dev (числа с указанием записи). Каталоги `fwd`, `OTL` не обходятся и не открываются.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime

import pandas as pd

from . import spec

BASE = spec.REPO / "data/regen/gl3v_lgbm"
SKIP = ("fwd", "otl", "protokol_otlozh")
EXPECT = {"full_total": 14, "full_block": 4, "full_block_ref": 1, "test_block": 8, "views": 2, "steps": 81}
_T = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _rel(p) -> str:
    return str(p.relative_to(spec.REPO)) if p.is_relative_to(spec.REPO) else str(p)


def vorota() -> pd.DataFrame:
    d = pd.read_csv(spec.VOROTA)
    d["kind"] = ["тест 2019" if ".t19" in c.lower() else "full" for c in d["candidate"]]
    return d


def _iso(s: str) -> str:
    if re.fullmatch(r"\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d", s):
        return datetime.strptime(s, "%d.%m.%Y %H:%M:%S").strftime("%Y-%m-%d %H:%M:%S")
    return s


def _lock(p) -> dict:
    txt = p.read_text(encoding="utf-8").strip()
    name = p.name
    m = re.search(r"ворота (\S+) начаты", txt)
    if txt.startswith("{"):
        j = json.loads(txt)
        cand, when = j["cid"], _iso(j["time"])
    else:
        cand = m.group(1) if m else (txt.split()[0] if name == "S0.GATE_LOCK" else re.sub(r"^GATE_STARTED\.|\.(GATE_LOCK|lock)$", "", name))
        when = _T.search(txt).group(1)
    if name.startswith("P26_STARTED"):
        kind, cand = "строки 2026", "P26-" + name.split(".")[1]
    else:
        kind = "тест 2019" if ".t19" in cand.lower() else "full"
    arch = "arhiv" in str(p.parent) or ("GATE_LOCK" in name and (p.parent / name.replace("GATE_LOCK", "GATE_ABORT.txt")).exists())
    return {"candidate": cand, "kind": kind, "time": when, "file": _rel(p), "aborted": arch}


def _walk(pred) -> list:
    out = []
    for root, dirs, files in os.walk(BASE):
        dirs[:] = sorted(d for d in dirs if not any(s in d.lower() for s in SKIP))
        out += [BASE.joinpath(os.path.relpath(root, BASE), f) for f in sorted(files) if pred(f)]
    return out


def locks() -> pd.DataFrame:
    fs = _walk(lambda f: f.startswith("GATE_STARTED") or f.endswith(".lock") or f.endswith("GATE_LOCK") or f.startswith("GATE_LOCK"))
    return pd.DataFrame([_lock(p) for p in fs]).sort_values("time").reset_index(drop=True)


def openings() -> pd.DataFrame:
    out = []
    for p in _walk(lambda f: f.startswith("OPENINGS") and f.endswith(".jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                j = json.loads(ln)
                out.append({"time": _iso(j["time"]), "what": j["what"], "m17": float(j["m17_test"]), "file": _rel(p)})
    return pd.DataFrame(out).sort_values("time").reset_index(drop=True)


def repeats() -> pd.DataFrame:
    """Повторы без открытия: `H1T19_*.json` (ряд h1 теста 2019 — повтор прогона, число равно записанному)."""
    out = []
    for p in sorted(spec.RYADY.glob("H1T19_*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        out.append({"time": j["time"], "what": f"h1 т2019 {j['vid']}: повтор ряда", "m17": j["m17_test"], "delta": j["delta"]["test"],
                    "file": _rel(p)})
    return pd.DataFrame(out).sort_values("time").reset_index(drop=True)


def _h(c: str) -> int:
    return 1 if c.startswith("H1") else 5 if c.startswith("H5") else 22


def full_table(V: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    """Открытия full: строка VOROTA со статусом «разрешено» + время замка (не оборванного); порядок — по времени замка."""
    ok = L[(L["kind"] == "full") & ~L["aborted"]].drop_duplicates("candidate").set_index("candidate")["time"]
    rows = []
    for r in V[V["kind"] == "full"].itertuples():
        rows.append({"version": r.candidate, "date": r.date, "time": ok.get(r.candidate, ""), "status": r.status, "note": r.note,
                     "reference": "справочн" in r.note})
    d = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    d.insert(0, "n", range(1, len(d) + 1))
    d["block"] = d["time"].str.startswith("2026-12-07")
    return d


def test_table(L: pd.DataFrame, O: pd.DataFrame) -> pd.DataFrame:
    """Открытия теста 2019: записи OPENINGS*.jsonl + замки без записи числа (у h22 записи нет). Оборванные замки (сбой 19:00) — не открытия."""
    rows = [{"time": r.time, "version": r.what, "h": 5 if ("P19" in r.what or "P14" in r.what) else _h(r.what), "m17": r.m17, "source": r.file}
            for r in O.itertuples()]
    named = set(O["what"])
    for r in L[(L["kind"] == "тест 2019") & ~L["aborted"]].itertuples():
        if r.candidate not in named:
            rows.append({"time": r.time, "version": r.candidate, "h": _h(r.candidate), "m17": float("nan"), "source": r.file + " (записи числа нет)"})
    d = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    d.insert(0, "n", range(1, len(d) + 1))
    return d


def steps() -> pd.DataFrame:
    """Ступени на dev и валидациях по кругам: число берётся из записи журнала регулярным выражением (нет записи — отказ)."""
    z = spec.ZHURNAL.read_text(encoding="utf-8")
    spots = [("Л-034", "круг 2: виды на dev", r"ступеней dev — (\d+) \+ (?:\d+)"), ("Л-034", "круг 2: «+ 4» заголовка", r"ступеней dev — \d+ \+ (\d+)"),
             ("Л-035", "В27-SLOJ: слой S на dev", r"ступеней dev — (\d+)\n"), ("Л-035", "В27-VAL18: валидация 2018", r"прогона теста 2019 \(ступеней — (\d+)\)"),
             ("Л-037", "В29-T19E: валидация смесей h5", r"\(\d+ кандидатов; ступеней — (\d+)\)"), ("Л-039", "круг 6: кандидаты по 2017–2018", r"— (\d+) кандидатов, без слоя")]
    out = []
    for rec, what, rx in spots:
        m = re.search(rx, z)
        if not m:
            raise ValueError(f"журнал: нет записи для «{what}» ({rec})")
        out.append({"record": rec, "what": what, "n": int(m.group(1))})
    if not re.search(r"9 ступеней по тикерам и S0", z) or not re.search(r"В28-TIK2: хвосты блока 05.12 закрыты", z):
        raise ValueError("журнал: нет записи про ступени по тикерам и S0")
    out.append({"record": "Л-035, Л-040", "what": "тикеры 3×2 и S0 3 строки", "n": 9})
    return pd.DataFrame(out)


def journal_total() -> int:
    m = re.search(r"ступеней на dev и валидациях — (\d+)", spec.ZHURNAL.read_text(encoding="utf-8"))
    return int(m.group(1)) if m else -1


def counts() -> dict:
    V, L, O = vorota(), locks(), openings()
    F, T, S = full_table(V, L), test_table(L, O), steps()
    return {"full_total": len(F), "full_block": int(F["block"].sum()), "full_block_ref": int((F["block"] & F["reference"]).sum()), "test_block": len(T),
            "views": 2, "steps": int(S["n"].sum()), "vorota_rows": len(V), "vorota_test_rows": int((V["kind"] == "тест 2019").sum()),
            "locks": len(L), "locks_aborted": int(L["aborted"].sum()), "openings_records": len(O), "journal_steps": journal_total()}
