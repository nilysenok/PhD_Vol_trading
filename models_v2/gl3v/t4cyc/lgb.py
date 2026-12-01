"""Циклы LightGBM C14 и C15 (команда T3, не гибрид): ступени и кандидаты из `C14_DEV.md`, `C14_DECISIONS.json`, `C15_DEV.md`."""
from __future__ import annotations

import re

from .src import CycError, Src

C14, C14J, C15 = "docs/otchety/gl3v/T3/C14/C14_DEV.md", "docs/otchety/gl3v/T3/C14/C14_DECISIONS.json", "docs/otchety/gl3v/T3/C15/C15_DEV.md"
MARK = "циклы LightGBM, не гибрид: в итог «принято N из M» гибрида не входят"


def _table(lines: list, start_re: str) -> list:
    i = next((k for k, ln in enumerate(lines) if re.match(start_re, ln)), None)
    if i is None:
        raise CycError(f"нет таблицы по шаблону {start_re!r}")
    out = []
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        out.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return out


def c14(src: Src) -> list:
    lines = src.lines(C14)
    tab = {r[0]: r for r in _table(lines, r"\| ступень \| КЛ ")}
    comp = [re.match(r"- (\w+): (.+)$", ln) for ln in lines if re.match(r"- \w+: (не принята|не запускается)", ln)]
    if not comp or not tab:
        raise CycError(f"{C14}: нет состава ступеней или таблицы")
    dec = {d["id"]: d for d in src.json(C14J)["decisions"]}
    rows = []
    for m in comp:
        sid, status = m.group(1), m.group(2)
        reason = status
        k = next((k for k, ln in enumerate(lines) if ln.startswith(f"### {sid}:")), None)
        what = lines[k][len(f"### {sid}:"):].strip() if k is not None else ""
        if status == "не принята":
            sec = next((ln for ln in lines[(k or 0) + 1:] if ln.startswith("Решение:")), None) if k is not None else None
            mm = re.match(r"Решение: \*\*(.+?)\*\*", sec or "")
            if not mm:
                raise CycError(f"{C14}: нет «Решение: **…**» у {sid}")
            reason = mm.group(1)
            if sid not in dec or dec[sid]["accepted"]:
                raise CycError(f"{C14J}: решение {sid} не совпало с «не принята» в {C14}")
        t = tab.get(sid)
        rows.append({"cycle": "C14", "h": "1", "id": sid, "what": what, "decision": status, "reason": reason, "m17_dev": t[2] if t else "", "m17_base": t[3] if t else "",
                     "effect_pct": t[4] if t else "", "mde": "", "source": f"{C14}; {C14J}", "block": MARK, "in_hybrid_total": "нет"})
    return rows


def c15(src: Src) -> list:
    lines = src.lines(C15)
    rows = []
    for r in _table(lines, r"\| id \| h \| механизм"):
        rows.append({"cycle": "C15", "h": r[1], "id": r[0], "what": r[2], "decision": "не регистрируется" if "не регистрируется" in r[7] else r[7], "reason": r[7],
                     "m17_dev": "", "m17_base": "", "effect_pct": r[5], "mde": r[6], "source": C15, "block": MARK, "in_hybrid_total": "нет"})
    if not rows:
        raise CycError(f"{C15}: пустая таблица кандидатов")
    return rows
