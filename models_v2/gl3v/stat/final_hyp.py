"""Ж5 — таблица гипотез (Р4-DMF, блок п. 14.3): десять столбцов блока, статусы только из пяти, правило резерва (47) и первоначальных рядов (`DMF_CARD.md` §4, §6).

Статус строки — из `final_stat.adjust` (`status_raw`); здесь только применение правил: нет данных, резерв, оговорка об отложенной оценке (Ж7).
"""
from __future__ import annotations

import csv

from . import final_h18, final_stat as FS

COLS5 = ["Гипотеза", "Горизонт", "QLIKE эталона", "QLIKE новой", "Δ, %", "DM", "p", "p скорр.", "Доверительный интервал", "Вывод",
         "window", "family", "hybrid", "p_boot", "p_boot_holm", "n_registry"]
CONFIRMED, PARTIAL = FS.STATUS[2], FS.STATUS[1]
NOTE_J7 = "; окно full открывалось в циклах 2–4, окончательное подтверждение — отложенная проверка (Ж7)"
OFFICIAL = "H1 (официальная формулировка): гибрид против исправленного HAR-J"
NAME = {"H1.4": "H1.4: гибрид против исправленного HAR-J", "H1.5": "H1.5: гибрид против улучшенного XGBoost", "H1.6": "H1.6: гибрид против улучшенного LightGBM",
        "H1.1": "H1.1: исправленный HAR-J против первоначального", "H1.2": "H1.2: улучшенный XGBoost против первоначального",
        "H1.3": "H1.3: улучшенный LightGBM против первоначального", "H1.7": "H1.7: новый гибрид против первоначального"}


def conclusion(r: dict) -> str:
    """Вывод строки: нет данных — «недостаточно данных»; резерв гибрида — «недостаточно данных» (статус резерва справочно); иначе статус (45) с оговоркой Ж7."""
    if r["data"] != "да":
        return f"{FS.NO_DATA}: {r['note']}"
    if r["reserve"]:
        return f"{FS.NO_DATA}: гибрид не построен — {r['hybrid']}; справочно для резерва: {r['status_raw']}"
    return r["status_raw"] + (NOTE_J7 if r["status_raw"] != FS.STATUS[0] else "")


def status_head(verdict: str) -> str:
    """Статус в начале текста вывода (до «:», «;», « (»); должен быть одним из пяти статусов блока (кроме неиспользуемого «требуется независимая оценка»)."""
    return verdict.split(":")[0].split(";")[0].split(" (")[0]


def _num(x, fmt: str = "{:.4f}") -> str:
    return "—" if x is None or x != x else fmt.format(x)


def pfmt(p) -> str:
    """p-значение для таблицы: меньше 0,0001 — «<0,0001» (а не «0,0000»)."""
    return "—" if p is None or p != p else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def row5(r: dict, name: str, n_reg: int | None) -> dict:
    ok = r["data"] == "да"
    ci = f"[{r['ci_lo']:.2f}; {r['ci_hi']:.2f}] % (95 %, бутстрап)" if ok else "—"
    return {"Гипотеза": name, "Горизонт": f"h{r['h']}", "QLIKE эталона": _num(r.get("m17_base") if ok else None), "QLIKE новой": _num(r.get("m17_new") if ok else None),
            "Δ, %": _num(r.get("delta_pct") if ok else None, "{:.2f}"), "DM": _num(r.get("dm_hln") if ok else None, "{:.2f}"), "p": pfmt(r.get("p1") if ok else None),
            "p скорр.": pfmt(r.get("p_holm") if ok else None), "Доверительный интервал": ci, "Вывод": conclusion(r), "window": r["window"], "family": r["family"],
            "hybrid": r["hybrid"], "p_boot": pfmt(r.get("p_boot") if ok else None), "p_boot_holm": pfmt(r.get("p_boot_holm") if ok else None), "n_registry": n_reg}


def row_h18(r: dict, res: dict, n_reg: int | None) -> dict:
    txt = (f"У0 Δ {res['delta_pct']:.2f} %: {'да' if res['u0'] else 'нет'}; У1 годы {res['years_win']}/{res['years_n']} (≥ {final_h18.YEARS_MIN}): {'да' if res['u1'] else 'нет'}; "
           f"У2 бумаги {res['tickers_win']}/{res['tickers_n']} (≥ {final_h18.TICKERS_MIN}): {'да' if res['u2'] else 'нет'}; "
           f"У3 режимы Δ высокий {res['delta_high']:.2f} %, низкий {res['delta_low']:.2f} %: {'да' if res['u3'] else 'нет'}")
    r2 = {**r, "data": "да", "status_raw": res["verdict"]}
    out = row5(r2, "H1.8: преимущество гибрида устойчиво по годам, акциям и режимам (эталон HAR-J)", n_reg)
    return out | {"Δ, %": _num(res["delta_pct"], "{:.2f}"), "DM": "—", "p": "—", "p скорр.": "—", "Доверительный интервал": "—", "p_boot": "—", "p_boot_holm": "—", "Вывод": f"{conclusion(r2)}; критерии: {txt}"}


def status_row(r: dict) -> str:
    """Статус строки: нет данных или резерв гибрида — «недостаточно данных», иначе статус (45)."""
    if r.get("family") == "reserve":  # Р5-FIXR7: строка против резерва HAR-C — справка, не гипотеза
        return "справочно"
    return FS.NO_DATA if (r["data"] != "да" or r["reserve"]) else r["status_raw"]


def h1_total(rows: list, n_reg: int | None) -> dict:
    """H1 в целом (DMF_CARD §4) по строкам H1 трёх горизонтов (словари сравнений): подтверждена на всех трёх h; частично — хотя бы на одном «подтверждена» или «частично»."""
    st = [status_row(r) for r in rows]
    if all(s == CONFIRMED for s in st):
        s = CONFIRMED
    elif any(s in (CONFIRMED, PARTIAL) for s in st):
        s = PARTIAL
    else:
        s = FS.STATUS[0]
    return {"Гипотеза": "H1 (официальная формулировка): все три горизонта", "Горизонт": "h1, h5, h22", "QLIKE эталона": "—", "QLIKE новой": "—", "Δ, %": "—", "DM": "—",
            "p": "—", "p скорр.": "—", "Доверительный интервал": "—", "Вывод": s + " (по горизонтам: " + "; ".join(f"h{r['h']} — {x}" for r, x in zip(rows, st)) + ")",
            "window": "full", "family": "main", "hybrid": "", "p_boot": "—", "p_boot_holm": "—", "n_registry": n_reg}


def ni_rows(path, n_reg: int | None) -> list:
    """Упрощённые модели из `NI_FIX.csv` (не меньшая эффективность (42), dev): Δ = −Λ, DM и p не определены; принята простая — «подтверждена по принятому критерию (42)»."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            nm = f"Упрощённая модель: {r['model']}" + (f" ({r['simple_id']} против {r['exact_id']})" if r["simple_id"] else "")
            base = {"Гипотеза": nm, "Горизонт": f"h{r['h']}", "DM": "—", "p": "—", "p скорр.": "—", "window": "dev", "family": "simple", "hybrid": "", "p_boot": "—",
                    "p_boot_holm": "—", "n_registry": n_reg}
            if not r["simple_id"]:
                out.append(base | {"QLIKE эталона": "—", "QLIKE новой": "—", "Δ, %": "—", "Доверительный интервал": "—", "Вывод": f"{FS.NO_DATA}: {r['verdict']}"})
                continue
            ok = r["accepted"] == "да"
            role = "" if r["base_role"].startswith("точная") else f"; {r['base_role']}"
            out.append(base | {"QLIKE эталона": _num(float(r["m17_exact"])), "QLIKE новой": _num(float(r["m17_simple"])), "Δ, %": _num(-float(r["loss_pct"]), "{:.2f}"),
                               "Доверительный интервал": f"Λ ≤ {float(r['upper90_pct']):.2f} % (90 %, одностор.)",
                               "Вывод": (CONFIRMED + " (42): " if ok else FS.STATUS[0] + ": ") + r["verdict"] + role})
    return out
