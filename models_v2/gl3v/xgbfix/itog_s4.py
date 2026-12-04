"""Раздел 4 (разложение пути h5 от исходной спецификации, лист razl) и раздел 5 (проект таблицы 2.8, лист tabl28)."""
from __future__ import annotations

from . import itog_s4b as S4B
from . import itog_text as T
from .itog_base import Data, dec, md_table, pct

R = "razl/"
TAB = "tabl28/TABL_2_8_PROEKT.csv"
LADDER_A, LADDER_B = "A", "B"
WINS = (("dev", "dev"), ("full", "full (основное)"), ("full_strict", "full (строгое)"), ("y2225", "2022–2025"))
CUT = 170
FEW = 60


def cut(s: str, n: int = CUT) -> str:
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def nodes(D: Data) -> list:
    return D.table(R + "RAZL_UZLY.csv")


def node_names(D: Data) -> dict:
    return {r["узел"]: r["версия"] for r in nodes(D)}


def m17_cell(D: Data, node: str, kl: str, win: str = "full") -> tuple[str, str]:
    r = D.find(R + "RAZL_M17.csv", **{"узел": node, "вариант": kl, "окно": win})
    return (D.d(r[0], "М17 общие"), D.i(r[0], "строк общих")) if r else ("—", "—")


def node_table(D: Data) -> tuple[list[str], list[str]]:
    rows, long = [], []
    for r in nodes(D):
        n = r["узел"]
        raw, kl1 = m17_cell(D, n, "без КЛ"), m17_cell(D, n, "КЛ1")
        txt = r["что меняется против предыдущего узла"]
        rows.append([n, r["версия"], r["входов"], r["глубина"], cut(txt), raw[0], kl1[0], raw[1] if raw[1] != "—" else kl1[1]])
        if len(txt) > CUT:
            long.append(f"- Узел {n}, полностью: {txt}")
    head = ["узел", "версия", "входов", "глубина", "что меняется против предыдущего узла", "М17 full без КЛ", "М17 full с КЛ1", "общих строк"]
    return md_table(head, rows), long


def ladder_rows(D: Data, ladder: str, win: str) -> list:
    return [r for r in D.table(R + "RAZL_VKLAD.csv") if r["лестница"].startswith(ladder + ":") and r["окно"] == win]


def ladder_table(D: Data, ladder: str) -> list[str]:
    names, rows = node_names(D), []
    for r in ladder_rows(D, ladder, "full"):
        a, b = r["от узла"], r["к узлу"]
        step = f"{names.get(a, a)} → {names.get(b, b)}" if a != b else f"{names.get(a, a)}: калибровка"
        rows.append([r["шаг"], step, r["тип"], D.d(r, "М17 от"), D.d(r, "М17 к"), D.d(r, "вклад ΔQLIKE"), D.pc(r, "доля полного пути, %", 1), r["в пределах разброса зёрен"]])
    path = ladder_rows(D, ladder, "full")
    tail = f"Полный путь (узел 0 → узел 7): {D.d(path[0], 'полный путь')}, строк общих {D.i(path[0], 'строк общих')}." if path else ""
    return md_table(["шаг", "от → к", "тип шага", "М17 от", "М17 к", "вклад ΔQLIKE", "доля пути", "в пределах разброса зёрен"], rows) + ["", tail]


def share_table(D: Data) -> list[str]:
    names, out = node_names(D), []
    for ladder in (LADDER_A, LADDER_B):
        by = {w: {r["шаг"]: r for r in ladder_rows(D, ladder, w)} for w, _ in WINS}
        for step in sorted(by["full"], key=int):
            r = by["full"][step]
            a, b = r["от узла"], r["к узлу"]
            out.append([ladder, step, f"{a} → {b}" if a != b else f"{a}: КЛ1", D.pc(by["dev"].get(step), "доля полного пути, %", 1), D.pc(r, "доля полного пути, %", 1),
                        D.pc(by["y2225"].get(step), "доля полного пути, %", 1)])
    return md_table(["лестница", "шаг", "узлы", "dev, % пути", "full, % пути", "2022–2025, % пути"], out)


def calib_phrase(D: Data) -> str:
    a = [r for r in ladder_rows(D, LADDER_A, "full") if r["тип"].startswith("калибровка КЛ1")]
    b = [r for r in ladder_rows(D, LADDER_B, "full") if r["тип"].startswith("калибровка узла")]
    n0 = D.find(R + "RAZL_M17.csv", **{"узел": "0", "вариант": "КЛ1", "окно": "full"})
    if not a or not b:
        return D.gap(R + "RAZL_VKLAD.csv", "нет шага калибровки в лестнице A или B")
    xa, xb = D.num(a[0], "доля полного пути, %"), D.num(b[0], "доля полного пути, %")
    note = (n0[0].get("примечание") or "") if n0 else ""
    s = (f"Вклад калибровки КЛ1 зависит от порядка: {pct(xa, 1)} полного пути, если она последний шаг (лестница A), и {pct(xb, 1)}, если первый (лестница B); "
         "раздельного аддитивного вклада нет.")
    return s + (f" КЛ1 на печатном ряду — {note}." if note else "")


def within_lines(D: Data) -> list[str]:
    names, out = node_names(D), []
    for w, label in WINS:
        parts = []
        for ladder in (LADDER_A, LADDER_B):
            hit = [r for r in ladder_rows(D, ladder, w) if r["в пределах разброса зёрен"] == "да" and not r["тип"].startswith("нет изменения")]
            parts.append(f"{ladder}: " + (", ".join(f"{r['от узла']} → {r['к узлу']} ({D.d(r, 'вклад ΔQLIKE')})" for r in hit) or "нет"))
        out.append(f"- {label}: " + "; ".join(parts))
    return out


def onoseed_table(D: Data) -> list[str]:
    rows = [[r["строка"], D.d(r, "М17 узла 0"), D.d(r, "М17 узла 1"), D.d(r, "вклад шага 0 → 1"), D.pc(r, "доля полного пути, %", 1)]
            for r in D.find(R + "RAZL_SPRAV.csv", **{"окно": "full"})]
    return md_table(["строка", "М17 узла 0", "М17 узла 1", "вклад шага 0 → 1", "доля полного пути"], rows)


def section4(D: Data) -> list[str]:
    tbl, long = node_table(D)
    out = ["## 4. Разложение пути h5: от исходной спецификации к текущей (лист razl)", "",
           "Вклад шага = М17 узла − М17 предыдущего узла на общих строках всех узлов; узлы — уже посчитанные версии, новых обучений нет. "
           "Лестница A: калибровка КЛ1 — последний шаг; лестница B: КЛ1 применена первой. Окно основное.", "", "### 4.1. Узлы пути", ""] + tbl + [""] + long
    out += ["", "### 4.2. Лестница A (КЛ1 последним шагом)", ""] + ladder_table(D, LADDER_A)
    out += ["", "### 4.3. Лестница B (КЛ1 первой)", ""] + ladder_table(D, LADDER_B)
    out += ["", "### 4.4. Порядок калибровки и разброс зёрен", "", calib_phrase(D), "", "Шаги, чей вклад по модулю меньше полуразмаха М17 между зёрнами 42–44 (грубая мера шума, не тест):", ""] + within_lines(D)
    out += ["", "### 4.5. Шаг 0 → 1: три зерна и одно зерно (основное окно)", ""] + onoseed_table(D)
    out += ["", "### 4.6. Доли пути на dev, full и 2022–2025", ""] + share_table(D)
    return out + [""] + S4B.section4_extra(D)


def compact_rows(D: Data) -> tuple[list[list[str]], list[str]]:
    rows = D.table(TAB)
    order = list(dict.fromkeys(r["параметр"] for r in rows))
    cell = {(r["параметр"], r["h"]): f"{r['исходная: значение']} / {r['итоговая: значение']}" for r in rows}
    out, skipped = [], []
    for p in order:
        cs = [cell.get((p, str(h)), "—") for h in (1, 5, 22)]
        if any(len(c) > FEW for c in cs):
            skipped.append(p)
        else:
            out.append([p] + cs)
    return out, skipped


def range_note(D: Data) -> list[str]:
    rows, out = D.table(TAB), []
    for h in (1, 5, 22):
        sub = [r for r in rows if r["h"] == str(h)]
        o = [r for r in sub if r["исходная в диапазоне docx"] in ("да", "нет")]
        f = [r for r in sub if r["итоговая в диапазоне docx"] in ("да", "нет")]
        bo = [r["параметр"] for r in o if r["исходная в диапазоне docx"] == "нет"]
        bf = [r["параметр"] for r in f if r["итоговая в диапазоне docx"] == "нет"]
        ver = sub[0]["итоговая версия"] if sub else "?"
        out.append(f"- h{h} ({ver}): вне диапазона таблицы 2.6 исходная {len(bo)} из {len(o)} ({', '.join(bo) or 'нет'}); итоговая {len(bf)} из {len(f)} ({', '.join(bf) or 'нет'}).")
    nf = sum(any(str(v).startswith("не найдено") for v in r.values()) for r in rows)
    return out + [f"- Ячеек со значением «не найдено»: {nf} из {len(rows)} строк проекта."]
