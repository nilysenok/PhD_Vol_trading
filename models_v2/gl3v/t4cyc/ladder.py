"""Циклы C1–C10: строки по (цикл, h, шкала) и строки ступеней (причины) из `C*_R1.csv` и итогов `C*_DEV.md`. Числа — только из файлов."""
from __future__ import annotations

import re

from .src import DASH, SC, T4, CycError, Src, flag, fmt, num

# файлы правила R1 циклов 1–6 (C2 разложен по горизонтам)
R1_FILES = {1: ["C1/C1_R1.csv"], 2: ["C2/C2H1_R1.csv", "C2/C2_R1.csv", "C2/C2H22_R1.csv"], 3: ["C3/C3_R1.csv"],
            4: ["C4/C4_R1.csv"], 5: ["C5/C5_R1.csv"], 6: ["C6/C6_R1.csv"]}
GATES = ("a", "b", "c", "d", "e42", "f_ctl")
PLAIN = ("cand", "step")  # роли без подписи в списке «что проверялось»


def ver_scale(src: Src, n: int, g: list) -> str:
    if "scale" in g[0]:
        return SC[g[0]["scale"]]
    m = re.search(r"на шкале ([ОС])", src.text(T4 + f"C{n}/C{n}_DEV.md").split("\n")[0])
    return m.group(1) if m else DASH


def outcome(src: Src, n: int, h: int) -> dict:
    """Итог цикла n (7–10) по h: «**Итог.**» раздела `## h = …` файла `C<n>_DEV.md`."""
    rel = T4 + f"C{n}/C{n}_DEV.md"
    lines = src.lines(rel)
    i = next((k for k, ln in enumerate(lines) if re.match(rf"## h = {h}\b", ln)), None)
    j = next((k for k in range((i or 0) + 1, len(lines)) if lines[k].startswith("**Итог.**")), None) if i is not None else None
    if j is None:
        raise CycError(f"{rel}: нет «Итог» раздела h = {h}")
    t = lines[j]
    acc = re.search(r"принята ступень (\w+)" if n == 7 else r"принят F = ([^\s*]+)\*\*", t)
    v = re.search(r"М17 dev ([0-9.]+) против B0 ([0-9.]+)", t)
    one = re.search(r"М17 dev ([0-9.]+)", t)
    f, b0 = (v.group(1), v.group(2)) if v else ((one.group(1),) * 2 if one else (None, None))
    cut = "; Λ" if n == 7 else " Точная по"
    gates = re.search(r"не прошла ворота замены против B0\*\* \(([^)]*)\)", t)
    return {"acc": acc.group(1) if acc else None, "F": f, "B0": b0, "line": j + 1, "rel": rel,
            "text": t.replace("**Итог.**", "").split(cut)[0].strip(), "repl_gates": gates.group(1) if gates else None}


def _step(n: int, h: str, scale: str, r: dict, met: str, final: list, out, rel: str, idx: int) -> dict:
    adv = num(r["adv"]) * 100 if "adv" in r else num(r["adv_pct"])
    ok = r["name"] in final
    rf = ""
    if flag(r["pass"]) and not ok:
        rf = f"не прошла ворота замены против B0 ({out['repl_gates']})" if out and out["repl_gates"] else \
            f"accepted=False в файле; chain_after={r.get('chain_after', DASH)}"
    return {"cycle": f"C{n}", "h": h, "scale": scale, "step": r["name"], "role": r.get("role", "cand"), "slot": r.get("slot", ""),
            "decision": "принята" if ok else "не принята", "pass_r1": flag(r["pass"]), "adv_pct": adv, "p_dm": num(r["p_dm"]),
            "base": num(r.get(f"{met}_base")), "alt": num(r.get(f"{met}_alt")),
            "gates": "".join(("1" if flag(r[g]) else "0") for g in GATES), "reason": r["reason"], "reason_final": rf,
            "source": f"{rel}:{idx + 2}"}


def _group(rows: list) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault((r.get("scale", ""), r["h"]), []).append(r)
    return out


def _names(g: list) -> str:
    return ", ".join(r["name"] + ("" if r.get("role", "step") in PLAIN else f" ({r['role']})") for r in g)


def ladder_1_6(src: Src, n: int, files: list, label: str | None = None) -> tuple:
    rows, steps = [], []
    for f in files:
        rel = T4 + f
        data = src.csv(rel)
        met = "m17" if "m17_base" in data[0] else "d1"
        for (_, h), g in _group(data).items():
            acc = [r for r in g if flag(r["accepted"])]
            before = g[0][f"{met}_base"]
            after = acc[-1][f"{met}_alt"] if acc else before
            sc = ver_scale(src, n, g)
            lab = label or f"C{n}"
            rows.append({"cycle": lab, "n": n, "h": h, "scale": sc, "metric": "М17" if met == "m17" else "D1", "n_r1": len(g),
                         "checked": _names(g), "accepted": ", ".join(r["name"] for r in acc) or "ничего", "n_acc": len(acc),
                         "f_before": fmt(before), "f_after": fmt(after), "note": "F ≡ B0 (ступени не приняты)" if not acc else "",
                         "source": rel})
            final = [r["name"] for r in acc]
            for r in g:
                st = _step(n, h, sc, r, met, final, None, rel, data.index(r))
                st["cycle"] = lab
                steps.append(st)
    return rows, steps


def ladder_7_10(src: Src, n: int) -> tuple:
    rel = T4 + f"C{n}/C{n}_R1.csv"
    data = src.csv(rel)
    rows, steps = [], []
    for h in (1, 5, 22):
        o = outcome(src, n, h)
        g = [r for r in data if r["h"] == str(h)]
        if not g and n != 10:
            raise CycError(f"{rel}: нет строк h = {h}")
        pas = ", ".join(r["name"] for r in g if flag(r["pass"] if n > 7 else r["accepted"]))
        lead = f"R1 против F⁰ прошли: {pas or 'никто'}. " if n == 7 else \
            (f"R1 (а)–(е) против B0 прошли: {pas or 'никто'}. " if g else "кандидатов на ступень нет. ")
        rows.append({"cycle": f"C{n}", "n": n, "h": str(h), "scale": "О", "metric": "М17", "n_r1": len(g),
                     "checked": (_names(g) if n == 7 else ", ".join(r["name"] for r in g)) or DASH, "accepted": o["acc"] or "ничего",
                     "n_acc": 1 if o["acc"] else 0, "f_before": fmt(o["B0"]), "f_after": fmt(o["F"]), "note": lead + o["text"],
                     "source": f"{rel}; {o['rel']}:{o['line']}"})
        for r in g:
            steps.append(_step(n, str(h), "О", r, "m17", [o["acc"]] if o["acc"] else [], o, rel, data.index(r)))
    return rows, steps


def all_ladder(src: Src) -> tuple:
    """(строки таблицы, строки ступеней) по C1–C10 в порядке цикла, затем ревизия C1 r2 (флаг `in_total` = False)."""
    rows, steps = [], []
    for n in range(1, 7):
        r, s = ladder_1_6(src, n, R1_FILES[n])
        rows += r
        steps += s
    for n in range(7, 11):
        r, s = ladder_7_10(src, n)
        rows += r
        steps += s
    for r in rows:
        r["in_total"] = True
    r2, s2 = ladder_1_6(src, 1, ["C1/C1_R2_R1.csv"], label="C1r2")
    for r in r2:
        r["in_total"] = False
        r["note"] = "ревизия r2 шкалы С цикла 1 (без сессий выходного дня; `C1_R2.md`); в (в) не входит и в счёт «принято N из M» не входит. " + r["note"]
    for s in s2:
        s["in_total"] = False
    for s in steps:
        s["in_total"] = True
    return rows + r2, steps + s2
