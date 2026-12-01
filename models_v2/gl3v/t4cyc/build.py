"""Сборка таблиц листа CYC из источников: циклы гибрида C0–C13, причины, абляция, блок LightGBM. Файлы пишет `report.py`; здесь только расчёт."""
from __future__ import annotations

import csv
import io
import re

from . import abl, facts, ladder, late, lgb
from .src import DASH, Src, fmt

OUT = "docs/otchety/gl3v/T4/CYC/"
FILES = {"table": "CYC_TABLE.csv", "reasons": "CYC_REASONS.csv", "abl": "CYC_ABL.csv", "lgb": "CYC_LGB.csv", "doc": "CYC.md"}
COLS_TABLE = ["cycle", "h", "scale", "metric", "kind", "n_r1", "checked", "accepted", "n_acc", "f_before", "f_after", "m17_full", "verification", "reg_n", "res_n",
              "in_total", "note", "source"]
COLS_REASONS = ["cycle", "h", "scale", "step", "role", "slot", "decision", "pass_r1", "adv_pct", "p_dm", "base", "alt", "gates", "reason", "reason_final", "in_total", "source"]
COLS_LGB = ["cycle", "h", "id", "what", "decision", "reason", "m17_dev", "m17_base", "effect_pct", "mde", "source", "block", "in_hybrid_total"]
COLS_ABL = ["h", "variant", "role", "off", "complexity_before", "complexity_after", "m17_dev_before", "m17_dev_after", "loss_pct", "upper90_pct", "pass42",
            "p_holm_full_before", "p_holm_full_after", "status_full_after", "p_holm_oos_before", "p_holm_oos_after", "oos_significant", "time_s", "decision",
            "dev_class", "verification", "source"]
PLAIN = ("cand", "step")


def to_csv(cols: list, rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if r.get(c) is None else (r[c] if not isinstance(r[c], float) else repr(r[c])) for c in cols])
    return buf.getvalue()


def _hkey(r: dict):
    return (r["n"], 0 if r["in_total"] else 1, int(r["h"]) if r["h"].isdigit() else 99)


def gather(src: Src) -> dict:
    """Все данные листа: строки циклов, строки ступеней, абляция, LightGBM, статусы, full, (в3). Источник один — `src`."""
    rows, steps = ladder.all_ladder(src)
    for fn in (late.c11, late.c12, late.c0):
        r, s = fn(src)
        rows += r
        steps += s
    r13, s13 = late.c13(src, facts.reestr_counts(src, 13))
    rows += r13
    steps += s13
    full = facts.full_m17(src)
    status = {n: facts.status_text(facts.verify_last(src, n)) for n in range(0, 14)}
    reg = {n: facts.reestr_counts(src, n) for n in range(0, 14)}
    for r in rows:
        r["verification"] = status[r["n"]]
        r["reg_n"], r["res_n"] = reg[r["n"]]["reg"], reg[r["n"]]["res"]
        f = full.get((r["n"], r["h"]))
        r["m17_full"] = fmt(f[0]) if f and r["in_total"] else DASH
        r.setdefault("kind", "ступени R1")
    rows.sort(key=_hkey)
    steps.sort(key=lambda s: (int(re.match(r"C(\d+)", s["cycle"]).group(1)), 0 if s.get("in_total") else 1))
    return {"rows": rows, "steps": steps, "abl": abl.abl_rows(src), "c14": lgb.c14(src), "c15": lgb.c15(src), "status": status, "reg": reg, "full": full,
            "r1sum": facts.r1_summary(src), "abl_md": abl.md_decisions(src), "channels": facts.release_channels(src)}


def totals(d: dict) -> list:
    """«Принято N из M» гибрида по горизонту: строки R1 (как в (в): принято = accepted) и ступени (cand/step). C14, C15, C1 r2 и C0 не входят."""
    out = []
    for h in ("1", "5", "22"):
        rr = [r for r in d["rows"] if r["in_total"] and r["h"] == h]
        st = [s for s in d["steps"] if s.get("in_total") and s["h"] == h and s["role"] in PLAIN]
        out.append({"h": h, "acc_rows": sum(r["n_acc"] for r in rr), "r1_rows": sum(r["n_r1"] for r in rr),
                    "acc_steps": sum(1 for s in st if s["decision"] == "принята"), "steps": len(st), "cycles": len([r for r in rr if r["n_r1"]])})
    return out


def table_rows(d: dict) -> list:
    return [dict(r, in_total="да" if r["in_total"] else "нет") for r in d["rows"]]


def reason_rows(d: dict) -> list:
    out = []
    for s in d["steps"]:
        s = dict(s)
        s["in_total"] = "да" if s.get("in_total") else "нет"
        s["pass_r1"] = "да" if s["pass_r1"] else "нет"
        for k in ("adv_pct", "p_dm"):
            s[k] = "" if s[k] is None else f"{s[k]:.6g}"
        for k in ("base", "alt"):
            s[k] = "" if s[k] is None else f"{s[k]:.6f}"
        out.append(s)
    return out
