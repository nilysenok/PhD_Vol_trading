"""Р8c-OTD11: таблицы цикла отчёта владельцу выпуска R11 (Ж-324 п. 11) и общие разборщики источников волны 8.

(ж) самостоятельные модели — упрощения UPR8 (`UPR8/UPR8.md`); (з) гибрид — абляция (`T4/ABL/ABL_TABLE.csv`); исследования (и1)–(и4) — `r11res`, проверка готового текста — `r11chk`.
Числа — только из файлов-источников, в текст модуля не вписываются; статус независимой проверки — из реестра вердиктов (последняя строка по объекту главнее), не литералом.
"""
from __future__ import annotations

import re

from .render import Section
from .src import DASH, P, OtdError, Src, fmt, fp, num

REG = P + "VERIFY_STATUS_ITOG.csv"
UPR8 = P + "UPR8/UPR8.md"
ABL_CSV, ABL_MD = P + "T4/ABL/ABL_TABLE.csv", P + "T4/ABL/ABL.md"
STUDIES = ("K1", "K3", "C13", "C15")
NO_ROWS = "в реестре вердиктов строк нет"
K1_WAIT = "ждёт независимой проверки VERIFY_K1: строк в реестре вердиктов нет"


def ru(s) -> str:
    """Текст источника: десятичная точка между цифрами → запятая (идентификаторы вида UPR8.HJ22.N1 не затрагиваются)."""
    return re.sub(r"(?<=\d)\.(?=\d)", ",", str(s))


def md_rows(lines: list, start: str, what: str) -> tuple:
    """Первая таблица markdown после строки по образцу `start` (строки таблицы могут быть с отступом): (заголовок, строки). Ширина строк должна совпасть с заголовком."""
    i = next((k for k, ln in enumerate(lines) if re.search(start, ln)), None)
    if i is None:
        raise OtdError(f"{what}: нет строки по образцу {start!r}")
    tab: list = []
    for ln in lines[i + 1:]:
        s = ln.strip()
        if s.startswith("|"):
            tab.append([c.strip() for c in s.strip("|").split("|")])
        elif tab:
            break
    if len(tab) < 3:
        raise OtdError(f"{what}: после {start!r} нет таблицы")
    for r in tab[2:]:
        if len(r) != len(tab[0]):
            raise OtdError(f"{what}: ширина строки {len(r)} ≠ заголовок {len(tab[0])}: {r[0][:30]!r}")
    return tab[0], tab[2:]


def col(head: list, name: str, what: str) -> int:
    got = [i for i, c in enumerate(head) if c == name or c.startswith(name)]
    if len(got) != 1:
        raise OtdError(f"{what}: столбец {name!r} — найдено {len(got)}")
    return got[0]


def status_line(src: Src, rel: str) -> str:
    """Строка «Статус: …» файла-источника без разметки жирного."""
    for ln in src.lines(rel):
        if ln.startswith("Статус:"):
            return ln.replace("**", "").strip()
    raise OtdError(f"{rel}: нет строки «Статус:»")


# ---------------------------------------------------------------- реестр вердиктов

def is_study(code: str, r: dict) -> bool:
    obj, note = (r.get("объект") or "").strip(), r.get("примечание") or ""
    if code == "K1" and re.match(r"T4K1H\d+\.", obj):  # ряды прежнего K1 (T4K1H<h>.…): проверены VERIFY_K1
        return True
    if code == "K1" and note.startswith("VERIFY_K1S"):  # проверка строгой замены — не прежний K1
        return False
    return bool(re.match(rf"(T[34])?{code}(\b|[._ ])|S-{code}\b", obj)) or note.startswith(f"VERIFY_{code}")


def is_k1s(r: dict) -> bool:
    """Строка реестра о строгой замене K1s: ряды `T4K1SH<h>.…`, файлы `K1S_…` или примечание «VERIFY_K1S…» (прежний K1 — `is_study`)."""
    obj, note = (r.get("объект") or "").strip(), r.get("примечание") or ""
    return bool(re.match(r"(T4)?K1S", obj)) or note.startswith("VERIFY_K1S")


def _scope(r: dict) -> bool:
    obj = (r.get("объект") or "").strip()
    return obj.startswith(("UPR8.", "ABL")) or any(is_study(c, r) for c in STUDIES) or is_k1s(r)


def reg_rows(src: Src) -> list:
    return src.csv_part(REG, _scope, "UPR8, ABL, K1, K3, C13, C15")


def last_verdict(rows: list, obj: str) -> str | None:
    """Вердикт последней строки реестра по объекту (последняя главнее) вместе с временем записи; нет строки — None."""
    got = [r for r in rows if (r.get("объект") or "").strip() == obj]
    if not got:
        return None
    r = got[-1]
    return f"{(r.get('вердикт') or '').strip()} ({(r.get('время') or '').strip()})"


K1S_WAIT = "K1s ждёт независимой проверки: строк K1s в реестре вердиктов нет"


def k1s_status(rows: list) -> str:
    """Статус независимой проверки K1s: последняя строка по каждому объекту реестра; строк нет — «ждёт проверки»."""
    last: dict = {}
    for r in rows:
        if is_k1s(r):
            last[(r.get("объект") or "").strip()] = (r.get("вердикт") or "").strip()
    if not last:
        return K1S_WAIT
    ok = sum(1 for v in last.values() if v == "воспроизведено")
    rem = sum(1 for v in last.values() if v.startswith("воспроизведено с замечани"))
    bad = sorted(f"{o[:40]}: {v}" for o, v in last.items() if v != "воспроизведено" and not v.startswith("воспроизведено с замечани"))
    return f"K1s: объектов в реестре {len(last)}; воспроизведено: {ok}; с замечаниями: {rem}; иной вердикт: {len(bad)}" + (f" ({'; '.join(bad)})" if bad else "")


def study_status(rows: list, code: str) -> str:
    """Статус независимой проверки исследования: последняя строка по каждому объекту; строк нет — «ждёт проверки» (K1) либо «строк нет»."""
    last: dict = {}
    for r in rows:
        if is_study(code, r):
            last[(r.get("объект") or "").strip()] = (r.get("вердикт") or "").strip()
    if not last:
        return K1_WAIT if code == "K1" else f"{NO_ROWS} (VERIFY_{code} не записан)"
    ok = sum(1 for v in last.values() if v == "воспроизведено")
    rem = sum(1 for v in last.values() if v.startswith("воспроизведено с замечани"))
    bad = sorted(f"{o[:40]}: {v}" for o, v in last.items() if v != "воспроизведено" and not v.startswith("воспроизведено с замечани"))
    return f"объектов в реестре: {len(last)}; воспроизведено: {ok}; с замечаниями: {rem}; иной вердикт: {len(bad)}" + (f" ({'; '.join(bad)})" if bad else "")


# ---------------------------------------------------------------- (ж) UPR8

CELL_RE = re.compile(r"^### (.+?) \(`(\w+)`\)\s*$")
NUM = r"(\d+(?:\.\d+)?)"
REV_FULL = re.compile(rf"Просмотр \(71[^)]*\): full М17 база {NUM} → {NUM}, потеря ([+-]?\d+(?:\.\d+)?) %, DM p \(кандидат лучше\) {NUM}")
REV_OOS = re.compile(rf"2022–2025 отдельной строкой: М17 база {NUM} → {NUM}, потеря ([+-]?\d+(?:\.\d+)?) %, DM p \(кандидат лучше\) {NUM}")
COLS_UPR = ["Клетка", "Ступень", "Что изменено", "Исходная сложность", "Новая сложность", "QLIKE (М17 dev) до → после", "Значимость на dev: потеря, % / граница 90 %; бумаг / лет",
            "Значимость, просмотр: full и 2022–2025 (DM p, кандидат лучше)", "Стресс 2020-02…04 (историческая стресс-проверка, изученный период), %", "Вычислительные затраты: время обучения / прогноза, до → после",
            "Решение ступени", "Решение клетки", "Независимая проверка (реестр)", "Источник"]


def upr8_cells(text: str) -> list:
    """Клетки `UPR8.md` раздела 2: имя, код, решение клетки, база, строки ступеней (10 столбцов), просмотры full и 2022–2025."""
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.startswith("## 2.")), None)
    end = next((i for i, ln in enumerate(lines) if ln.startswith("## 3.")), len(lines))
    if start is None:
        raise OtdError("UPR8.md: нет раздела «## 2.»")
    idx = [i for i in range(start, end) if CELL_RE.match(lines[i])]
    cells = []
    for k, i in enumerate(idx):
        block = lines[i + 1:(idx[k + 1] if k + 1 < len(idx) else end)]
        name, code = CELL_RE.match(lines[i]).groups()
        dec = next((re.search(r"Решение клетки: \*\*(.+?)\*\*", ln) for ln in block if "Решение клетки:" in ln), None)
        if dec is None:
            raise OtdError(f"UPR8.md {name}: нет «Решение клетки»")
        base = next((ln for ln in block if ln.startswith("База:")), "")
        steps = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block if ln.startswith("| UPR8.")]
        for s in steps:
            if len(s) != 10:
                raise OtdError(f"UPR8.md {name}: строка ступени {s[0]} — {len(s)} столбцов, нужно 10")
        full = next((m for m in (REV_FULL.search(ln) for ln in block) if m), None)
        oos = next((m for m in (REV_OOS.search(ln) for ln in block) if m), None)
        note = next((ln for ln in block if ln and not ln.startswith(("База:", "|", "Справочно", "Просмотр", "2022–2025", "###"))), "")
        cells.append({"name": name, "code": code, "dec": dec.group(1), "base": base, "steps": steps, "full": full, "oos": oos, "note": note})
    if not cells:
        raise OtdError("UPR8.md: клеток не найдено")
    return cells


def _dm(full, oos) -> str:
    def one(m, lab):
        return f"{lab}: М17 базы {ru(m.group(1))} → {ru(m.group(2))}, потеря {ru(m.group(3))} %, p {ru(m.group(4))}"
    return "; ".join(one(m, lab) for m, lab in ((full, "full"), (oos, "2022–2025")) if m) or DASH


def upr8(src: Src, rows: list) -> Section:
    out = []
    for c in upr8_cells(src.text(UPR8)):
        chosen = re.search(r"принята (UPR8\.\S+)", c["dec"])
        chosen = chosen.group(1) if chosen else None
        base = ru(c["base"].split(" Решение клетки")[0].replace("База: ", "").rstrip(".")) or DASH
        if not c["steps"]:
            out.append([c["name"], DASH, ru(c["note"]) or DASH, base, DASH, DASH, DASH, DASH, DASH, DASH, "ступени не рассматривались", c["dec"], DASH, UPR8])
            continue
        for s in c["steps"]:
            sid, change, init, new, q, loss, bl, crisis, tm, dec = (ru(x) for x in s)
            ver = last_verdict(rows, sid) or (NO_ROWS if dec.startswith("принята") else DASH)
            out.append([c["name"], sid, change, init, new, q, f"{loss}; бумаг / лет: {bl}", _dm(c["full"], c["oos"]) if sid == chosen else "просмотр считается только для выбранной ступени клетки", crisis, tm, dec, c["dec"], ver, UPR8])
    note = ("Ж-324 п. 11: исходная и новая сложность, QLIKE до и после, значимость, вычислительные затраты и решение — по каждой ступени сокращения самостоятельных моделей (`UPR8/UPR8.md`, разд. 2). "
            "QLIKE — М17 dev (окно 2017–2021, шкала О), выбор и счёт на одном dev: числа — потолок. Значимость на dev — потеря М17 (плюс — хуже базы) и верхняя граница 90 %-го интервала по критерию (42); "
            "просмотр full и 2022–2025 — только для принятой ступени, не для выбора (71); «DM p (кандидат лучше)» — односторонний p, что упрощённая версия лучше базы. "
            "Время — как записано в источнике (ход dev, одна бумага; для отбора входов включает обучение модели важности). Статус независимой проверки — из реестра `VERIFY_STATUS_ITOG.csv` (последняя строка по объекту); "
            "проверялись принятые ступени клеток, у остальных строки реестра нет. «Новая сложность» — число параметров или листьев, деревьев и входов по определению источника; определение (б) отчёта здесь не применяется.")
    return Section("(ж) Таблица цикла (Ж-324 п. 11): самостоятельные модели — упрощения UPR8", COLS_UPR, out, key=2, tag="(ж)", note=note)


# ---------------------------------------------------------------- (з) ABL

COLS_ABL = ["h", "Вариант", "Что выключено", "Исходная сложность", "Новая сложность", "QLIKE (М17 dev) до → после", "(42): потеря, % / граница 90 %", "(42) пройден", "p Холма full до", "p Холма full после",
            "Статус full после", "p Холма 2022–2025 до", "p Холма 2022–2025 после", "Значимо на 2022–2025", "Время счёта, с", "Решение", "Независимая проверка (реестр)", "Источник"]
NEED_ABL = {"h", "id", "role", "text", "atoms", "atoms_b", "leaves", "leaves_b", "layers", "layers_b", "inputs", "inputs_b", "m17_dev", "m17_dev_b", "loss_pct", "upper90", "pass42", "p_full", "p_full_b", "status",
            "p_oos", "p_oos_b", "oos_yes", "time_s", "final"}


def _cx(r: dict, suf: str) -> str:
    return f"{r['atoms' + suf]} ({r['leaves' + suf]} мод. + {r['layers' + suf]} сл.), вх. {fmt(num(r['inputs' + suf]), 0)}"


def abl(src: Src, rows: list) -> Section:
    data = src.csv(ABL_CSV)
    if not data or not NEED_ABL <= set(data[0]):
        raise OtdError(f"{ABL_CSV}: нет столбцов {sorted(NEED_ABL - set(data[0] if data else []))}")
    group = next((r for r in rows if (r.get("объект") or "").startswith("ABL необходимые")), None)
    out = []
    for r in sorted(data, key=lambda r: (int(r["h"]), r["role"] != "base", data.index(r))):
        base = r["role"] == "base"
        own = last_verdict(rows, f"ABL h{r['h']} {r['id']}")
        if base:
            ver = DASH
        elif own:
            ver = own
        elif group is not None:
            ver = f"групповая строка реестра: {(group.get('вердикт') or '').strip()} ({(group.get('время') or '').strip()})"
        else:
            ver = NO_ROWS
        out.append([r["h"], r["id"], r["text"], _cx(r, "" if base else "_b"), _cx(r, ""), f"{fmt(num(r['m17_dev_b']))} → {fmt(num(r['m17_dev']))}",
                    DASH if base else f"{fmt(num(r['loss_pct']), 3)} / {fmt(num(r['upper90']), 3)}", DASH if base else ("да" if r["pass42"] == "True" else "нет"),
                    fp(r["p_full_b"]), fp(r["p_full"]), r["status"], fp(r["p_oos_b"]), fp(r["p_oos"]), "да" if r["oos_yes"] == "True" else "нет", fmt(num(r["time_s"]), 3), r["final"], ver, ABL_CSV])
    note = (f"Ж-324 п. 11, критерий 5: абляция гибрида выпуска — компоненты HGT (h1), F5s (h5), HS22ss (h22), шкала О (`T4/ABL/ABL.md`). {status_line(src, ABL_MD)} "
            "«Исходная сложность» — сложность опоры (атомы: самостоятельные модели + корректирующие слои, входы деревьев), «новая» — после выключения компоненты. Решение «кандидат на исключение» — не выпуск: упрощение выпускается отдельным листом после независимого воспроизведения и по решению интегратора; "
            "«необходима» — выключение не проходит критерий (42). Значимость full — p Холма варианта против сильнейшей самостоятельной модели (до — опора); «Значимо на 2022–2025» — p Холма окна меньше порога. "
            "Время счёта — самой абляции из сохранённых компонент, не обучения моделей (измерителя времени самостоятельных моделей нет).")
    return Section("(з) Таблица цикла (Ж-324 п. 11): гибрид — абляция компонент ABL", COLS_ABL, out, key=2, tag="(з)", note=note)


def cycle_tables(src: Src) -> list:
    rows = reg_rows(src)
    return [upr8(src, rows), abl(src, rows)]
