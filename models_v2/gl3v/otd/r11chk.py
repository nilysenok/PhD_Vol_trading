"""Р8c-OTD11: согласованность готового отчёта выпуска R11 (класс № 158, 182 б): «подтверждена» только при p Холма меньше порога, исследования волны 8 помечены «вне выпуска» и не стоят в итоге по целям, шок 2020 — не «отложенная» выборка.

Проверяется текст отчёта, а не источники: подменённый статус или заголовок ловится независимо от пересборки.
"""
from __future__ import annotations

import re

from .src import DASH, fmt, num

OUT = "вне выпуска"  # метка исследований волны 8 в заголовках разделов (и…)
CONF = "подтверждена по принятому критерию"
ALPHA = 0.05
ALPHA_K3 = 0.10  # K3: предрегистрация α = 0,10 (K3_CMP.md)
# (раздел, столбец статуса, столбцы p, порог): «подтверждена» допустима только при p Холма меньше порога (критерий статуса — p Холма и p бутстрапа по блокам; здесь проверяется необходимое условие по DM — p Холма)
RULES = (("(г)", "Статус", ("p Холма",), ALPHA), ("(г)", "Статус, 2022–2025", ("p Холма, 2022–2025",), ALPHA),
         ("(з)", "Статус full после", ("p Холма full после",), ALPHA), ("(и1б)", "Статус full", ("p Холма full",), ALPHA),
         ("(и1б)", "Статус 2022–2025", ("p Холма 2022–2025",), ALPHA), ("(и2)", "Исход предрегистрации", ("p Холма (m = 2)",), ALPHA_K3))
FREE_SKIP = ("План следующего цикла", "Задачи агентов")  # слова дирижёра вставляются как есть: в них проверка 2020 не применяется
RESEARCH_IN_GOALS = r"T4K1|S-K1|K1s|T4K3|K3_|T4C13|T3c15|MON|HS22′"


def sections(text: str) -> list:
    out: list = []
    for ln in text.split("\n"):
        if ln.startswith("## "):
            out.append([ln[3:], []])
        elif out:
            out[-1][1].append(ln)
    return out


def table(lines: list) -> tuple | None:
    t = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if ln.startswith("|") and not ln.startswith("|---")]
    return (t[0], t[1:]) if len(t) > 1 else None


def _pv(s: str):
    return num(s) if s not in ("", DASH, "не посчитано") else None


def mutants(t: str) -> list:
    """Подложенные ошибки готового текста R11: «подтверждена» при p Холма не меньше порога, исследование K1 как часть выпуска, K1 в таблице целей, шок 2020 как «отложенная» выборка. `check` обязан ловить каждую."""
    lines = t.split("\n")
    out = []
    i = next((k for k, ln in enumerate(lines) if ln.startswith("## (г)")), None)
    j = next((k for k in range(i or 0, len(lines)) if "| не подтверждена |" in lines[k]), None) if i is not None else None
    if j is not None:
        m = list(lines)
        m[j] = m[j].replace("| не подтверждена |", f"| {CONF} |", 1)
        out.append(("«подтверждена» при p Холма не меньше порога (г)", "\n".join(m)))
    out.append(("K1 назван частью выпуска", "\n".join(ln.replace(f"{OUT} R", "в выпуске R", 1) if ln.startswith("## (и1) ") else ln for ln in lines)))
    k = next((n for n, ln in enumerate(lines) if ln.startswith("| Гибрид | ")), None)
    if k is not None:
        m = list(lines)
        m[k] = m[k].replace("| Гибрид | ", "| Гибрид (T4K1) | ", 1)
        out.append(("K1 в таблице целей «Итог»", "\n".join(m)))
    out.append(("шок 2020 назван отложенной выборкой", t + "\nШок 2020 — отложенная выборка.\n"))
    return out


OLD_K1 = r"K1(?!s)"  # метка прежнего K1 в столбце «Версия» (K1s — основная строка)
MAIN_FAM = r"гибрид \+ K1s.*самостоятельной \+ K1s"  # основное семейство: «гибрид + K1s против самостоятельной + K1s»
MIXED_FAM = r"гибрид \+ K1s.*самостоятельной без K1"  # смешанное: K1s-гибрид против модели без K1


def mutants_k1(t: str) -> list:
    """Подложенные ошибки раздела K1s (Р9-OTD): прежний K1 как основной, смешанное сравнение как превосходство, нет основного семейства, прежний K1 без пометки «до исправления PIT». `check` обязан ловить каждую."""
    lines = t.split("\n")
    out = []

    def mut(pred, fn, what):
        k = next((n for n, ln in enumerate(lines) if pred(ln)), None)
        if k is not None:
            m = list(lines)
            m[k] = fn(m[k])
            out.append((what, "\n".join(m)))
    mut(lambda ln: ln.startswith("| K1s "), lambda ln: ln.replace("| K1s — строгий PIT (основная)", "| K1 — по дате рекомендации (основная)", 1), "прежний K1 подан как основной (и1)")
    mut(lambda ln: ln.startswith("| M |") and "не цитировать" in ln, lambda ln: ln.replace("справочно — не цитировать", "основное — для утверждения о превосходстве гибрида при K1s", 1), "смешанное сравнение подано как превосходство (и1б)")
    mut(lambda ln: ln.startswith("| B |") and "основное — для" in ln, lambda ln: ln.replace("основное — для утверждения о превосходстве гибрида при K1s", "справочно", 1), "нет основного семейства (и1б)")
    mut(lambda ln: ln.startswith("| K1 до исправления"), lambda ln: ln.replace("K1 до исправления PIT (не цитировать)", "K1", 1), "прежний K1 без пометки «до исправления PIT» (и1)")
    return out


GOAL_NO = "нет"          # столбец «В таблице целей «Итог»» разделов (и1в): с сигналом — всегда «нет…»
GOAL_OK = r"(?<!не )достигнута"


def mutants_line(t: str) -> list:
    """Подложенные ошибки второй линии сигнала (Ж-332, Л1): гибрид с сигналом в таблице целей «Итог»; цель засчитана в (и1в); одна версия плацебо в (и1в3). `check` обязан ловить каждую."""
    lines = t.split("\n")
    out = []

    def mut(pred, fn, what):
        k = next((n for n, ln in enumerate(lines) if pred(ln)), None)
        if k is not None:
            m = list(lines)
            m[k] = fn(m[k])
            out.append((what, "\n".join(m)))
    sec = sections(t)
    sig = next((r[5] for title, ls in sec if title.startswith("(и1в) ") for r in (table(ls) or ([], []))[1] if r[0].startswith("Гибрид")), None)
    if sig is not None:
        mut(lambda ln: ln.startswith("| Гибрид | 1 |"), lambda ln: re.sub(r"\| \d,\d{4} \|", f"| {sig} |", ln, count=1), "число гибрида с сигналом в таблице целей «Итог»")
    mut(lambda ln: ln.startswith("| Гибрид h1 + K1s |"), lambda ln: ln.replace(NOT_REACHED_TXT, "достигнута", 1), "цель засчитана гибриду с сигналом (и1в)")
    mut(lambda ln: ln.startswith("| Гибрид h1 + K1s |"), lambda ln: ln.replace("| нет — с сигналом, в основной выпуск не включён |", "| да |", 1), "гибрид с сигналом включён в таблицу целей (и1в)")
    k = next((n for n, ln in enumerate(lines) if ln.startswith("| 1 | основной | dev |") and "| 10000 |" in ln), None)
    if k is not None:
        out.append(("одна версия плацебо, нет R = 10000 (и1в3)", "\n".join(ln for n, ln in enumerate(lines) if not (ln.startswith("| ") and "| 10000 |" in ln and re.match(r"^\| \d+ \| (основной|справочно) \|", ln)))))
    return out


NOT_REACHED_TXT = "— не достигнута"


def known_line(t: str, check_text) -> str | None:
    """Известный ответ для `--check-known`: все четыре мутанта второй линии ловятся полной проверкой `check_text`; иначе — текст отказа."""
    line = mutants_line(t)
    if len(line) != 4:
        return "мутантов второй линии сигнала (и1в) меньше четырёх (нет строки для подмены)"
    bad = next((what for what, mut in line if mut == t or not check_text(mut)), None)
    return None if bad is None else f"мутант второй линии сигнала не ловится: {bad}"


def check_line(secs: list) -> list:
    """Вторая линия сигнала (и1в…): с сигналом в «Итог» не входит и цель не засчитана; плацебо — обе версии (R = 200 и R = 10000) для каждой строки (h, окно); число гибрида с сигналом не стоит в «Итог»."""
    bad = []
    sig = None
    for title, lines in secs:
        tb = table(lines)
        if tb is None:
            continue
        head, rows = tb
        if title.startswith("(и1в) ") and "Цель Ж-312" in head:
            ig, ic, im = head.index("В таблице целей «Итог»"), head.index("Цель Ж-312"), head.index("М17 full, с K1s")
            for r in rows:
                if not r[ig].startswith(GOAL_NO):
                    bad.append(f"(и1в): {r[0]} с сигналом показан в таблице целей «Итог»: {r[ig][:40]}")
                if re.search(GOAL_OK, r[ic]) or r[ic].startswith("да"):
                    bad.append(f"(и1в): цель засчитана строке с сигналом: {r[0]}: {r[ic][:50]}")
                if r[0].startswith("Гибрид"):
                    sig = r[im]
            for ln in lines:                                                  # примечание раздела (проза): цель не засчитана и «выше цели» не обращено в «ниже»
                if ln.startswith("|") or "Цель" not in ln:
                    continue
                if re.search(GOAL_OK, ln):
                    bad.append(f"(и1в): цель засчитана в примечании: {ln[:60]}")
                if NOT_REACHED_TXT.lstrip("— ") not in ln or "ниже цели" in ln:
                    bad.append(f"(и1в): примечание не говорит «цель не достигнута, выше цели»: {ln[:60]}")
        if title.startswith("(и1в3) ") and "R перестановок" in head:
            ir, ih, iw = head.index("R перестановок"), head.index("h"), head.index("Окно")
            got: dict = {}
            for r in rows:
                got.setdefault((r[ih], r[iw]), set()).add(r[ir])
            for k, v in got.items():
                if v != {"200", "10000"}:
                    bad.append(f"(и1в3): h{k[0]} {k[1]}: версии плацебо {sorted(v)} вместо R = 200 и R = 10000")
            if not got:
                bad.append("(и1в3): нет строк плацебо")
    if sig is not None:
        for title, lines in secs:
            if title.startswith("Итог:"):
                tb = table(lines)
                if tb and any(r[3] == sig for r in tb[1]):
                    bad.append("Итог: в таблице целей стоит число гибрида с сигналом")
    return bad


def check_k1(secs: list) -> list:
    """(и1): основная строка — K1s, прежний K1 только с пометкой «до исправления PIT»; (и1б): основное семейство — «гибрид + K1s против самостоятельной + K1s», смешанное — «не цитировать»."""
    bad = []
    for title, lines in secs:
        tb = table(lines)
        if tb is None:
            continue
        head, rows = tb
        if title.startswith("(и1) ") and "Версия" in head:
            iv = head.index("Версия")
            if not rows or not rows[0][iv].startswith("K1s"):
                bad.append("(и1): основная (первая) строка — не K1s")
            for r in rows:
                if re.match(OLD_K1, r[iv]) and "до исправления PIT" not in r[iv]:
                    bad.append(f"(и1): прежний K1 без пометки «до исправления PIT»: {r[iv][:50]}")
                if re.match(OLD_K1, r[iv]) and "основная" in r[iv]:
                    bad.append("(и1): прежний K1 назван основным")
        if title.startswith("(и1б) ") and "Роль" in head:
            iw, ir = head.index("Что сравнивается"), head.index("Роль")
            if not any(r[ir].startswith("основное") for r in rows):
                bad.append("(и1б): нет основного семейства (гибрид + K1s против самостоятельной + K1s)")
            for r in rows:
                if r[ir].startswith("основное") and not re.search(MAIN_FAM, r[iw]):
                    bad.append(f"(и1б): основным названо семейство не «гибрид + K1s против самостоятельной + K1s»: {r[iw][:60]}")
                if re.search(MIXED_FAM, r[iw]) and "не цитировать" not in r[ir]:
                    bad.append(f"(и1б): смешанное сравнение (K1s-гибрид против модели без K1) без «не цитировать»: {r[ir][:50]}")
    return bad


def check(text: str) -> list:
    """Замечания к готовому отчёту (пусто — верно)."""
    bad = []
    secs = sections(text)
    bad += check_k1(secs)
    bad += check_line(secs)
    for sec, st_col, pcols, thr in RULES:
        for title, lines in secs:
            if not title.startswith(sec + " "):
                continue
            tb = table(lines)
            if tb is None:
                continue
            head, rows = tb
            if st_col not in head or any(p not in head for p in pcols):
                continue
            for r in rows:
                s = r[head.index(st_col)]
                ps = [_pv(r[head.index(p)]) for p in pcols]
                if s.startswith(CONF) and any(p is None or p >= thr for p in ps):
                    bad.append(f"{sec}: «{s[:20]}…» при p {', '.join(r[head.index(p)] for p in pcols)} (порог {fmt(thr, 2)}): {'; '.join(r[:3])[:70]}")
    for title, lines in secs:
        if title.startswith("(и") and f"{OUT} R" not in title.split(";")[0]:
            bad.append(f"{title[:6]}: исследование волны 8 без пометки «{OUT} R<выпуск>» в заголовке")
        if title.startswith("Итог:") and re.search(RESEARCH_IN_GOALS, "\n".join(lines)):
            bad.append("Итог: в таблице целей исследование волны 8 (K1, K3, C13, C15) — они вне выпуска")
    for title, lines in secs:
        if title.startswith(FREE_SKIP):
            continue
        for ln in lines:
            if re.search(r"2020", ln) and re.search(r"отложенн", ln, re.I) and not re.search(r"не\s+отложенн", ln, re.I):
                bad.append(f"{title[:12]}: шок 2020 назван «отложенной» выборкой/проверкой — это историческая стресс-проверка (изученный период): {ln[:60]}")
    return bad
