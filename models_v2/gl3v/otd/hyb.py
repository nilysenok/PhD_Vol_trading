"""Таблица 3 (Ж-318 п. 6): (а) циклы, (б) ANC/LIN, (в) сравнение с самостоятельными, (г) механизмы SBER."""

from __future__ import annotations

import re

from . import hyb_a
from .render import Doc, Section
from .src import DASH, P, OtdError, Src, fmt, fp, num

ZH1, KARTA, ARH7 = P + "STAT/FINAL_ZH1.csv", P + "KARTA_SBER/KARTA.csv", P + "T4/C7/ARH7.md"
COLS_V = ["Окно", "h", "Гипотеза", "Гибрид", "База", "Δ, % (плюс — лучше базы)", "p DM (односторонний)", "p Холма", "p бутстрапа",
          "p бутстрапа с Холмом", "Статус", "Резерв", "Источник"]
COLS_G1 = ["Серия", "Механизм на SBER (источник)", "Элемент C7", "h", "Статус переноса", "Что не перенесено и почему", "Результат элемента в C7", "Источник"]
COLS_G2 = ["Номер", "Механизм", "Статус на SBER", "Переносим в панель 17", "В главе 3", "Перенос и проверка", "Причина (почему не сработал)", "Источник"]


def versus(src: Src) -> Section:
    rows = []
    for r in src.csv(ZH1):
        if r["family"] != "main":
            continue
        rows.append([r["window"], r["h"], r["hyp"], r["hybrid"], r["base"], fmt(r["delta_pct"], 3), fp(r["p1"]), fp(r["p_holm"]),
                     fp(r["p_boot"]), fp(r["p_boot_holm"]), r["status"], r["reserve"], ZH1])
    if not rows:
        raise OtdError("FINAL_ZH1.csv: нет строк семейства main")
    return Section("(в) Гибрид против сильнейших самостоятельных моделей (семейство main, Холм по 9)", COLS_V, rows, key=3, tag="(в) сравнение",
                   note="Гибрид — канал выпуска FIX (блок `hybrid`, (114)); столбец «Резерв» — признак прежнего правила (47), у выпусков R8 и позже — «нет». Δ — к М17 базы, плюс — гибрид лучше.")


def _arh7_rows(src: Src) -> list:
    lines = src.lines(ARH7)
    i = next((k for k, ln in enumerate(lines) if ln.startswith("## 4. Перенос механизмов SBER")), None)
    if i is None:
        raise OtdError("ARH7.md: нет раздела 4 «Перенос механизмов SBER»")
    out = []
    for k in range(i + 1, len(lines)):
        if lines[k].startswith("## "):
            break
        if lines[k].startswith("|") and not lines[k].startswith("|---"):
            c = [x.strip() for x in lines[k].strip().strip("|").split("|")]
            if len(c) == 5 and c[0] != "серия":
                out.append((k + 1, c))
    if not out:
        raise OtdError("ARH7.md: таблица переноса механизмов пуста")
    return out


def _anc_result(src: Src) -> str:
    r1 = src.csv(hyb_a.C7_R1)
    parts = []
    for h in (1, 5, 22):
        o = hyb_a.c7_outcome(src, h)
        row = [r for r in r1 if r["h"] == str(h) and r["name"] == "ANC"]
        if not row:
            continue
        passed = "прошла R1" if row[0]["accepted"] == "True" else "R1 не пройдена"
        parts.append(f"h{h}: {'принята' if o['acc'] == 'ANC' else 'не принята'} ({passed})")
    return "ANC — " + "; ".join(parts)


def mechanisms(src: Src) -> list:
    anc = _anc_result(src)
    g1 = []
    for ln, c in _arh7_rows(src):
        taken = not c[2].startswith("не входит")
        g1.append([c[0], c[1], c[2], c[3], "перенесён в C7" if taken else "не перенесён", c[4],
                   anc if c[2].startswith("ANC") else DASH, f"{ARH7}:{ln}"])
    g2 = []
    for r in src.csv(KARTA):
        ch = r["в_главе3"].strip()
        st = ("перенесён и проверен: " + re.sub(r"^да:?\s*", "", ch)) if ch.startswith("да") else ("не перенесён" if ch.startswith("нет") else DASH)
        g2.append([r["id"], r["механизм"], r["статус"], r["переносим_в_панель_17"], ch, st, r["почему_не_сработал"] or ch, KARTA + "; " + r["источник"]])
    return [Section("(г1) Перенос механизмов SBER в C7: что перенесено и что нет (ARH7, разд. 4)", COLS_G1, g1, key=2, tag="(г1) перенос в C7",
                    note="Статус «перенесён» — элемент входит в C7 по таблице `ARH7.md` разд. 4; «Результат элемента в C7» дан только там, где у элемента есть отдельная ступень (ANC), "
                         "для остальных результат — совместный, см. раздел (б). Параметры SBER не переносились (ARH7, разд. 4)."),
            Section("(г2) Карта механизмов SBER K01–K66, N01–N07: перенос в главу 3 (KARTA_SBER/KARTA.csv)", COLS_G2, g2, key=1, tag="(г2) карта SBER",
                    note="«Перенесён и проверен» — по столбцу `в_главе3` карты (значение «да: …» с указанием ступеней T4/C1–C4 и источником); «не перенесён» — значение «нет»; тире — нет значения. "
                         "Все числа SBER — потолок: подбор и счёт на одних данных (KARTA.md, разд. 0).")]


def build(src: Src) -> Doc:
    with src.scope() as used:
        secs = [hyb_a.cycles(src), hyb_a.anc_lin(src), versus(src), *mechanisms(src)]
    notes = ["Прогресс циклов — файлы правила R1 `T4/C{n}/C{n}_R1.csv`; итог цикла 7 — `T4/C7/C7_DEV.md`, `C7_FULL.md`; циклы 8–10 — `T4/C<n>/C<n>_R1.csv`, `C<n>_DEV.md`. Сравнение (в) — `STAT/FINAL_ZH1.csv`; механизмы SBER (г) — `KARTA_SBER/KARTA.csv`, `T4/C7/ARH7.md`.",
             "CSV — длинный формат (раздел, строка, показатель, значение, источник): разделы имеют разные столбцы."]
    return Doc("OTD_HYB", "Таблица 3 — гибрид: циклы C1–C10, ANC и LIN, сравнение, механизмы SBER (Ж-318 п. 6)", notes, secs, used, long=True)
