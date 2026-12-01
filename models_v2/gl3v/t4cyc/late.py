"""Циклы C0 и C11–C13: строки по горизонтам и строки причин из записанных решений (`C*_DEV.md`, `C*_R1.csv`, `C11B_G.md`, `ARH13.md`)."""
from __future__ import annotations

import re

from .ladder import _step
from .src import DASH, T4, CycError, Src, fmt, md_rows

C11_R1 = [("A", "C11A", "1"), ("V1", "C11V1", "22")]  # (подкаталог, префикс файлов, h)


def _row(cycle: str, n: int, h: str, kind: str, n_r1: int, checked: str, accepted: str, n_acc: int, before, after, note: str, source: str) -> dict:
    return {"cycle": cycle, "n": n, "h": h, "scale": "О", "metric": "М17", "kind": kind, "n_r1": n_r1, "checked": checked, "accepted": accepted,
            "n_acc": n_acc, "f_before": before, "f_after": after, "note": note, "source": source, "in_total": True}


def _final_line(src: Src, rel: str, start: int = 0) -> tuple:
    lines = src.lines(rel)
    j = next((k for k in range(start, len(lines)) if lines[k].startswith("**Итог.**")), None)
    if j is None:
        raise CycError(f"{rel}: нет «Итог»")
    return lines[j].replace("**Итог.**", "").strip(), j + 1


def c11(src: Src) -> tuple:
    rows, steps = [], []
    for d, pre, h in C11_R1:
        rel, dev = T4 + f"C11/{d}/{pre}_R1.csv", T4 + f"C11/{d}/{pre}_DEV.md"
        data = src.csv(rel)
        text, ln = _final_line(src, dev)
        f = re.search(r"М17 dev ([0-9.]+)", text)
        if not f:
            raise CycError(f"{dev}: в итоге нет М17 dev")
        acc = "ничего" if "не принята" in text.split(":")[0] else DASH
        rows.append(_row("C11", 11, h, "ступени R1", len(data), ", ".join(r["name"] for r in data), acc, 0, fmt(f.group(1)), fmt(f.group(1)),
                         text.split(" Ориентир")[0], f"{rel}; {dev}:{ln}"))
        for i, r in enumerate(data):
            steps.append(_step(11, h, "О", r, "m17", [], None, rel, i))
    for d, pre, h, tag, sub in (("B", "C11B_G", "5", "C11B", "диагностика Г-пары, ступеней нет"), ("V2", "C11V2_G", "22", "C11V2", "диагностика Г-пары, счёт не открыт по (73)")):
        rel = T4 + f"C11/{d}/{pre}.md"
        lines = src.lines(rel)
        i = next((k for k, ln in enumerate(lines) if ln.startswith("## Решение")), None)
        if i is None:
            raise CycError(f"{rel}: нет раздела «Решение»")
        par = next(ln for ln in lines[i + 1:] if ln.strip())
        f = re.search(r"dev ([0-9.]+)", par)
        why = par.split(" Ориентир")[0].strip()
        rows.append(_row("C11", 11, h, sub, 0, DASH, "ничего", 0, fmt(f.group(1)), fmt(f.group(1)), why, f"{rel}:{i + 2}"))
        steps.append({"cycle": "C11", "h": h, "scale": "О", "step": f"{tag} (ступеней нет)", "role": "диагностика", "slot": "", "decision": "не принята",
                      "pass_r1": False, "adv_pct": None, "p_dm": None, "base": None, "alt": None, "gates": "", "reason": why, "reason_final": "",
                      "source": f"{rel}:{i + 2}", "in_total": True})
    return rows, steps


def c12(src: Src) -> tuple:
    rel, r1 = T4 + "C12/C12_DEV_V2.md", T4 + "C12/C12_R1.csv"
    chk = src.lines(T4 + "C12/C12_DEV.md")
    lines = src.lines(rel)
    data = src.csv(r1)
    rows, steps = [], []
    finals = [k for k, ln in enumerate(lines) if ln.startswith("**Итог.**")]
    if len(finals) != 3:
        raise CycError(f"{rel}: итогов {len(finals)}, ожидалось 3 (h = 1, 5, 22)")
    for h, k in zip(("1", "5", "22"), finals):
        head = lambda s: re.sub(r"\*\*", "", s.split(" Решения по dev")[0])  # noqa: E731
        if k >= len(chk) or head(chk[k]) != head(lines[k]):
            raise CycError(f"C12_DEV.md и C12_DEV_V2.md: итог h = {h} различается до слов «Решения по dev»")
        t = head(lines[k].replace("**Итог.**", "").strip()).strip()
        m = re.search(r"М17 dev ([0-9.]+) против B0 ([0-9.]+)", t)
        if not m:
            raise CycError(f"{rel}:{k + 1}: нет «М17 dev … против B0 …»")
        g = [r for r in data if r.get("h", "1") == h]
        acc = re.match(r"(\S+) принят ", t)
        ver = re.search(r"точная версия (\S+) \(.*простая (\S+) \(", t)
        kind = "ступени R1" if g else "упрощение (UPR), ступеней R1 нет"
        accepted = acc.group(1) if acc else (f"версии: точная {ver.group(1)}, простая {ver.group(2)}" if ver else "ничего")
        rows.append(_row("C12", 12, h, kind, len(g), ", ".join(r["name"] for r in g) or DASH, accepted, 1 if acc else 0,
                         fmt(m.group(2)), fmt(m.group(1)), t, (f"{r1}; " if g else "") + f"{rel}:{k + 1}"))
        for r in g:
            steps.append(_step(12, h, "О", r, "m17", [r["name"]] if acc and acc.group(1) == r["name"] else [], None, r1, data.index(r)))
    return rows, steps


def c13(src: Src, counts: dict) -> tuple:
    rel = T4 + "C13/ARH13.md"
    lines = src.lines(rel)
    i = next((k for k, ln in enumerate(lines) if ln.startswith("## 0.")), None)
    j = next((k for k in range((i or 0) + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    tab = [(k, [c.strip() for c in ln.strip().strip("|").split("|")]) for k, ln in enumerate(lines[i:j], start=i) if ln.strip().startswith("| (")]
    if not tab:
        raise CycError(f"{rel}: нет таблицы направлений в разд. 0")
    stop = next((ln for ln in lines[i:j] if "Регистрировать гипотезы C13 не предлагаю" in ln), None)
    if stop is None:
        raise CycError(f"{rel}: нет решения «Регистрировать гипотезы C13 не предлагаю»")
    note = f"диагностика, ступеней нет, reg {counts['reg']} / res {counts['res']}; " + stop.strip().split(" Карточка")[0]
    rows = [_row("C13", 13, "5, 22", "диагностика, ступеней нет", 0, "; ".join(c[0] for _, c in tab), "ничего", 0, DASH, DASH, note, f"{rel}; REESTR.csv (team=T4, cycle=C13)")]
    steps = []
    for k, c in tab:
        steps.append({"cycle": "C13", "h": "5, 22", "scale": "О", "step": c[0], "role": "проект", "slot": "", "decision": "не принята", "pass_r1": False,
                      "adv_pct": None, "p_dm": None, "base": None, "alt": None, "gates": "", "reason": c[4], "reason_final": f"эффект: {c[2]}; MDE: {c[3]}",
                      "source": f"{rel}:{k + 1}", "in_total": True})
    return rows, steps


def c0(src: Src) -> tuple:
    rel = T4 + "C0/C0_DEV.md"
    text = src.text(rel)
    gate = {r[0]: r for r in md_rows(text, "## Ворота")}
    var: dict = {}
    for r in md_rows(text, "## Варианты на dev"):
        var[(r[0], r[1])] = r
    seen = sorted({h for h, _ in var}, key=int)
    if not seen or not gate:
        raise CycError(f"{rel}: нет таблиц «Ворота» или «Варианты на dev»")
    bullets = {m.group(1): m.group(0) for m in re.finditer(r"^- (F[13]) при .*$", text, re.M)}
    rows, steps = [], []
    for h in seen:
        main = next(k for k in var if k[0] == h and k[1].startswith("V1-F0"))
        ra = var[(h, "V1-R")][2]
        f0 = var[main][2]
        names = [k[1] for k in var if k[0] == h and k[1].startswith("V1-")]
        g = gate[h]
        rows.append(_row("C0", 0, h, "ворота и карточка, правила R1 нет", 0, ", ".join(names), "V1-F0 (основной)", 0, fmt(ra.replace(",", ".")), fmt(f0.replace(",", ".")),
                         f"ворота (2017–2025): D1 R-a {g[1]} = опубл. {g[2]}; R-b − R-a {g[5]}. Метрика — D1 dev (не М17)", f"{rel}"))
        for k in (k for k in var if k[0] == h and k[1].startswith("V1-F")):
            v = k[1][3:5]
            why = bullets.get(v, "") if h == "5" and v in ("F1", "F3") else ""
            if k != main and not why:
                continue  # причина записана только для F1 и F3 при h = 5; своих слов нет
            steps.append({"cycle": "C0", "h": h, "scale": "О", "step": k[1], "role": "вариант", "slot": "", "decision": "принята" if k == main else "не принята",
                          "pass_r1": False, "adv_pct": None, "p_dm": None, "base": num_d(var[(h, 'V1-R')][2]), "alt": num_d(var[k][2]), "gates": "",
                          "reason": why or DASH, "reason_final": "", "source": rel, "in_total": False})
    return rows, steps


def num_d(s: str):
    return float(s.replace(",", "."))
