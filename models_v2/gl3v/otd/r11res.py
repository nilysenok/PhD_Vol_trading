"""Р8c-OTD11: разделы (и1)–(и4) отчёта владельцу — исследования волны 8 вне выпуска: K1 (дивидендный гэп), K3 (монотонная форма), C13 (архитектурный разбор), C15 (LightGBM).

Числа — из файлов-источников; статус независимой проверки — из реестра вердиктов (`r11.study_status`: последняя строка по объекту, строк нет — «ждёт проверки»), не литералом.
Шок 2020 — «историческая стресс-проверка (изученный период)», не отложенная выборка: пометка берётся из подписи окна источника, нет пометки — отказ.
"""
from __future__ import annotations

import re

from .r11 import col, md_rows, reg_rows, ru, status_line, study_status
from . import r13k1
from .r11chk import OUT
from .r11k1 import k1
from .render import Section
from .src import DASH, P, OtdError, Src, fmt, fp, num

K3_CSV, K3_MD = P + "T4/K3/K3_CMP.csv", P + "T4/K3/K3_CMP.md"
C13_MD, C15_MD = P + "T4/C13/ARH13.md", P + "T3/C15/C15_DEV.md"


def k3(src: Src, rel: int, rows: list) -> Section:
    data = src.csv(K3_CSV)
    outc = {m.group(1): m.group(2) for m in re.finditer(r"### (H-K3\.\d): .*?\n(?:.*\n)*?- Исход \(.*?\): \*\*(.+?)\*\*", src.text(K3_MD))}
    miss = [h for h in ("H-K3.1", "H-K3.2") if h not in outc]
    if miss:
        raise OtdError(f"K3_CMP.md: нет исхода гипотез {miss}")
    pairs = (("F3", "MON"), ("HS22", "HS22p"))
    wins = (("dev", "dev ("), ("стресс 2020", "стресс 2020-02…04 по d"), ("full", "full 2017"), ("2022–2025", "2022–2025"))
    out = []
    for lab, pref in wins:
        for b, a in pairs:
            g = [r for r in data if r["window"].startswith(pref) and r["base"] == b and r["alt"] == a]
            if len(g) != 1:
                raise OtdError(f"K3_CMP.csv: окно {lab}, пара {b}/{a} — строк {len(g)}")
            r = g[0]
            if lab == "стресс 2020" and "изученный период" not in r["window"]:
                raise OtdError("K3_CMP.csv: окно стресса 2020 без пометки «изученный период»")
            hyp = r["hyp"]
            out.append([r["window"], r["title"], fmt(num(r["m17_base"])), fmt(num(r["m17_alt"])), fmt(num(r["adv_pct"]), 2), fp(r["p_dm"]), hyp or DASH, fp(r["p_holm_m2"]) if hyp else DASH,
                        f"[{fmt(num(r['boot_lo90']), 2)}; {fmt(num(r['boot_hi90']), 2)}]" if hyp else DASH, outc[hyp] if hyp else DASH, K3_CSV])
    cols = ["Окно", "Пара (база → ряд)", "М17 базы", "М17 ряда", "Δ, % (плюс — ряд лучше)", "p DM", "Гипотеза", "p Холма (m = 2)", "Бутстрап 90 %, Δ %", "Исход предрегистрации", "Источник"]
    return Section(f"(и2) K3 — монотонная форма MON и гибрид HS22′ на h22, исследовательское сравнение ({OUT} R{rel}; исследование волны 8; {study_status(rows, 'K3')})", cols, out, key=2, tag="(и2)",
                   note=f"{status_line(src, K3_MD)} Исследовательское сравнение: на роль выпуска не претендует, база не заменяется. Шок 2020 — историческая стресс-проверка (изученный период), не отложенная выборка; окно 2022–2025 просмотрено для других моделей. "
                        "Предрегистрированные гипотезы — окно 2022–2025, Холм m = 2, α = 0,10; Δ — плюс: ряд лучше базы.")


def c13(src: Src, rel: int, rows: list) -> Section:
    head, body = md_rows(src.lines(C13_MD), r"Три направления Ж-324 п\. 6", "ARH13.md")
    return Section(f"(и3) C13 — архитектурный разбор: причины превосходства HAR-C h5 и GRU h22, три направления ({OUT} R{rel}; исследование волны 8; {study_status(rows, 'C13')})", head + ["Источник"],
                   [[ru(x) for x in r] + [C13_MD] for r in body], key=1, tag="(и3)", note=f"{status_line(src, C13_MD)} Ступени не зарегистрированы, в выпуск и в гибрид не входят.")


def c15(src: Src, rel: int, rows: list) -> Section:
    lines = src.lines(C15_MD)
    head, body = md_rows(lines, r"^Правило:", "C15_DEV.md")
    ix = [col(head, w, "C15_DEV.md") for w in ("id", "h", "механизм", "ожидание", "MDE(0,5)", "решение")]
    verdict = next((ln.replace("**", "").strip() for ln in lines if ln.startswith("**Направление")), "")
    return Section(f"(и4) C15 — LightGBM h1 и h22: кандидаты против MDE ({OUT} R{rel}; исследование волны 8; {study_status(rows, 'C15')})",
                   ["Кандидат", "h", "Механизм", "Ожидание, % М17 (оценка)", "MDE(0,5): наименьший / типичный, %", "Решение", "Источник"], [[ru(r[i]) for i in ix] + [C15_MD] for r in body], key=2, tag="(и4)",
                   note=f"{status_line(src, C15_MD)} {verdict} Ожидания — оценки автора до счёта, не измерения.")


def research(src: Src, rel: int) -> list:
    rows = reg_rows(src)
    line2 = r13k1.sections(src, rel) if rel >= 13 else []   # вторая линия сигнала (Ж-332): с R13; закрытые R11 и R12 текст не меняют
    return [*k1(src, rel, rows), *line2, k3(src, rel, rows), c13(src, rel, rows), c15(src, rel, rows)]
