"""Р5-SIMPXGB: блок dev отчёта `S2_DEV.md` и таблица калибровок `S2_CAL.csv` (числа — только из рядов; решение — (42) против базы (59))."""
from __future__ import annotations

import csv
import io

from models_v2.gl3v.t2s2 import chain, sel, spec as S

LABEL = {5: "XGBoost h5", 22: "XGBoost h22 (справочно: устойчивость и простота)"}


def f(x, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def tab(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def verdict(r: dict) -> str:
    n = r["ni"]
    if r["state"] == "принята":
        return "принята (а и б)"
    return "не принята: " + ", ".join(t for t, ok in (("(а) потеря > 0,5 %", n["cond_a"]), ("(б) верхняя граница > 1,0 %", n["cond_b"])) if not ok)


def all_rows(h: int) -> list:
    """Строки ступеней в порядке отчёта: лестницы по измерениям, затем комбинации."""
    rows = [(d, r) for d in S.DIMS for r in chain.ladder_status(h, d)]
    return rows + [("K", r) for r in chain.combo_rows(h)]


def dev_rows(h: int) -> list:
    b = chain.base_row(h)
    out = [[S.BASE_LABEL[h], "—", "база: " + base_desc(h), b["pick"], f(b["dev"]["M17"]), "—", "—", "—", "—", "—", "наиболее точная на момент карточки (59)"]]
    for d, r in all_rows(h):
        desc = chain.desc_of(r["id"], h)
        if "ni" not in r:
            out.append([f"T2S2.{r['id']}", d, desc, "—", "—", "—", "—", "—", "—", "—", r["state"]])
            continue
        n, st = r["ni"], r["steady"]
        pv = r.get("ni_prev")
        out.append([f"T2S2.{r['id']}", d, desc, r["pick"], f(r["dev"]["M17"]), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}", st["years_not_worse"], st["tickers_not_worse"],
                    f"{pv['loss_pct']:+.3f} / {pv['upper90_pct']:+.3f}" if pv else "—", verdict(r)])
    return out


def base_desc(h: int) -> str:
    return {5: "8 входов HARJ_D0, глубина 6, ES потолок 1000, ГП H0, блок Y−1", 22: "8 входов, глубина 12, потолок 51, HP диссертации, блок Y−1"}[h]


def kl0_rows(h: int, ids: list) -> list:
    """«Та же версия, КЛ0» против базы по (42): цена калибровки (карточка §1)."""
    base = sel.final_frames("B", h, S.BASE_KL[h])
    out = []
    for k in ids:
        pick = chain.base_row(h)["pick"] if k == "B" else chain.one(k, h, None)["pick"]
        if pick == "KL0":
            continue
        n = sel.ni(sel.final_frames(k, h, "KL0"), base, h)
        out.append([S.series_id(k, h), pick, f(sel.m17_pair(k, h, "KL0", "dev")["M17"]), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}",
                    "принята (а и б)" if n["accepted"] else "не принята"])
    return out


def dev_block(h: int, rec: str) -> list:
    head = ["версия", "измерение", "что", "КЛ (выбор на своём ряде)", "М17 dev", "потеря против базы, %", "верхняя 90 %, %", "лет не хуже базы из 5", "бумаг не хуже базы из 17",
            "справочно: против последней принятой, потеря % / верхняя %", "вердикт (42)"]
    out = [f"## {LABEL[h]}", ""] + tab(head, dev_rows(h)) + [""]
    k0 = kl0_rows(h, ["B", rec])
    if k0:
        out += ["«Та же версия, КЛ0» (КЛ как кандидат «проще», карточка §1), против базы по (42):", ""]
        out += tab(["версия", "КЛ в версии", "М17 dev при КЛ0", "потеря, %", "верхняя 90 %, %", "вердикт (42)"], k0) + [""]
    return out


def cal_csv(hs=S.HS) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "h", "variant", "rel_pct", "years_better", "dm_p1", "accepted", "selected", "M17_dev"])
    for h in hs:
        all_rows(h)  # лестницы по порядку: строки ступеней получают «против последней принятой» до обращения без неё
        for k in chain.all_done(h):
            for c in chain.one(k, h, None)["cal_rows"]:
                w.writerow([f"T2S2.{k}", h, c["variant"], f"{c['rel_pct']:.4f}", c["years_better"], f"{c['dm_p1']:.4f}", int(c["accepted"]), int(c["selected"]), f"{c['M17']:.6f}"])
    return buf.getvalue()
