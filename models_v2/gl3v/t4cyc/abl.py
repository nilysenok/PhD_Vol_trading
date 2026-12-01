"""Абляция компонент выпуска (T4/ABL): строки `ABL_TABLE.csv`, решения из `ABL.md` разд. 1, статус проверки из реестра вердиктов."""
from __future__ import annotations

import re

from .facts import verify_table
from .src import DASH, T4, CycError, Src, fmt, num

ABL_CSV, ABL_MD = T4 + "ABL/ABL_TABLE.csv", T4 + "ABL/ABL.md"
NEST = r"\((?:[^()]|\([^()]*\))*\)"
CLASS = {"необходима": "Необходимы", "кандидат на исключение": "Кандидаты на исключение", "не принято: устойчивость": "Не приняты по устойчивости",
         "не принято: значимость": "Не приняты по значимости"}


def md_decisions(src: Src) -> dict:
    """{(h, вариант): решение} по `ABL.md` разд. 1: списки «Необходимы / Кандидаты на исключение / Не приняты по … : a, b»."""
    text = src.text(ABL_MD)
    sec = text.split("## 1.")[1].split("\n## ")[0]
    out = {}
    for ln in sec.split("\n"):
        m = re.match(r"- \*\*h = (\d+)", ln)
        if not m:
            continue
        for cls, head in CLASS.items():
            mm = re.search(head + r"(?: " + NEST + r")?: ([^.]*)\.", ln)
            if not mm:
                raise CycError(f"{ABL_MD}: h = {m.group(1)}: нет списка «{head}»")
            for v in re.split(r",\s*", mm.group(1).strip()):
                if v and v != "нет":
                    out[(m.group(1), v)] = cls
    return out


def verify_rows(src: Src) -> dict:
    last = {}
    for r in verify_table(src):
        if r["объект"].startswith("ABL"):
            last[r["объект"]] = r
    return last


def status(last: dict, h: str, vid: str) -> str:
    own = last.get(f"ABL h{h} {vid}")
    if own:
        return f"{own['вердикт']} ({own['время']})"
    grp = next((r for o, r in last.items() if o.startswith("ABL необходимые")), None)
    return f"групповая строка реестра: {grp['вердикт']} ({grp['время']})" if grp else "ждёт проверки"


def cx(r: dict, side: str) -> str:
    a, m, s, i = (r["atoms_b"], r["leaves_b"], r["layers_b"], r["inputs_b"]) if side == "b" else (r["atoms"], r["leaves"], r["layers"], r["inputs"])
    return f"{int(num(a))} ({int(num(m))} мод. + {int(num(s))} сл.), вх. {fmt(i, 0) if i not in ('', None) else DASH}"


def abl_rows(src: Src) -> list:
    data = src.csv(ABL_CSV)
    last = verify_rows(src)
    rows = []
    for r in data:
        base = r["id"] == "BASE"
        rows.append({"h": r["h"], "variant": r["id"], "role": r["role"], "off": r["text"], "complexity_before": cx(r, "b"), "complexity_after": cx(r, "a"),
                     "m17_dev_before": fmt(r["m17_dev_b"]), "m17_dev_after": fmt(r["m17_dev"]),
                     "loss_pct": DASH if base else fmt(r["loss_pct"], 3), "upper90_pct": DASH if base else fmt(r["upper90"], 3),
                     "pass42": DASH if base else ("да" if r["pass42"] == "True" else "нет"),
                     "p_holm_full_before": fmt(r["p_full_b"]), "p_holm_full_after": fmt(r["p_full"]), "status_full_after": r["status"],
                     "p_holm_oos_before": fmt(r["p_oos_b"]), "p_holm_oos_after": fmt(r["p_oos"]),
                     "oos_significant": DASH if base else ("да" if r["oos_yes"] == "True" else "нет"), "time_s": fmt(r["time_s"], 3),
                     "decision": r["final"], "dev_class": r["dev_class"], "verification": DASH if base else status(last, r["h"], r["id"]),
                     "source": ABL_CSV})
    return rows
