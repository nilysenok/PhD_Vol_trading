"""Разделы 7–8 и 10: проверки (реестр гейтов, независимые проверки, согласованность цифр), отступления листов дословно, пропуски «нет в csv»."""
from __future__ import annotations

from . import itog_gates as G
from . import itog_s7b as S7B
from . import itog_text as T
from .itog_base import Data, dec, goal_problems, md_table
from .itog_s0 import HS, SPEC_2019, SPEC_ITOG, row_of

SHEETS = (("h5", "принятие ступени h5"), ("h22", "устойчивость h22"), ("spec", "исходная спецификация против текущей"), ("razl", "разложение h5 и таблица 2.8"))
VERIFY = (("h5", "VERIFY_H5.md"), ("h22", "VERIFY_H22.md"), ("spec", "VERIFY_SPEC.md"), ("razl", "VERIFY_RAZL.md"))
TOL = 1e-9
CMD = "docs/plany/xgb/itog/KOMANDY.md"
SCRIPT = "docs/plany/xgb/itog/proverka.sh"


def read(D: Data, rel: str) -> str:
    p = D.base / rel
    return p.read_text(encoding="utf-8") if p.exists() else ""


def own_total(text: str) -> tuple[int, int] | None:
    """Записи реестра самого листа по кругам складываются (у листа с двумя кругами их две)."""
    claims = G.registry_claims(text)
    return (sum(a for a, _ in claims), sum(b for _, b in claims)) if claims else None


def claim_text(text: str) -> str:
    claims = G.registry_claims(text)
    tot = own_total(text)
    return f"закрыто {tot[0]} из {tot[1]}" + (f" (записи по кругам: {' + '.join(f'{a} из {b}' for a, b in claims)})" if len(claims) > 1 else "")


def gate_rows(D: Data) -> tuple[list[list[str]], dict]:
    rows, all_gates = [], []
    for sheet, label in SHEETS:
        text = read(D, f"{sheet}/GATES.md")
        gates = G.parse_gates(text)
        all_gates += gates
        s, own = G.summarize(gates), own_total(text)
        own_txt = claim_text(text) if own else D.gap(f"{sheet}/GATES.md", "нет строки реестра")
        same = bool(own) and own == (s["closed"], s["total"])
        rows.append([f"{sheet} — {label}", str(s["total"]), str(s["closed"]), str(s["abandon"]), str(s["pending"]), own_txt, T.yes_no(same)])
    return rows, G.summarize(all_gates)


def gates_block(D: Data) -> list[str]:
    rows, tot = gate_rows(D)
    rows.append(["всего", str(tot["total"]), str(tot["closed"]), str(tot["abandon"]), str(tot["pending"]), "", ""])
    out = [f"**Гейтов закрыто {tot['closed']} из {tot['total']}.** Гейт закрыт, если у него есть EVIDENCE не `pending` и нет незакрытого ABANDON (разбор `GATES.md` листов этим кодом).", ""]
    out += md_table(["лист", "гейтов", "закрыто", "ABANDON не снят", "pending", "запись реестра самого листа", "совпала с разбором"], rows)
    if tot["open"]:
        out += ["", "Не закрыты: " + ", ".join(tot["open"]) + "."]
    for sheet, _ in SHEETS:
        text = read(D, f"{sheet}/GATES.md")
        gates, own = G.parse_gates(text), own_total(text)
        if own and own != (G.summarize(gates)["closed"], len(gates)):
            out += ["", f"Запись реестра листа {sheet} ({claim_text(text)}) не совпала с разбором ({G.summarize(gates)['closed']} из {len(gates)}): в `GATES.md` найдены заголовки "
                    f"гейтов {', '.join(g.gid for g in gates)}; в итог берётся разбор."]
    return out


def verify_block(D: Data) -> list[str]:
    rows, rem = [], []
    for sheet, name in VERIFY:
        text = read(D, f"proverki/{name}")
        rows.append([sheet, f"`proverki/{name}`", G.first_line(text) or D.gap(f"proverki/{name}", "файла нет")])
        rem += [f"- {sheet}: {t}" for t in G.remark_titles(text)]
    out = md_table(["лист", "файл", "вердикт (первая строка файла)"], rows)
    out += ["", "Замечания независимых проверок (заголовки, по убыванию важности у проверяющего; признака «открыто / закрыто» в файлах проверок нет — статус правок смотреть в разделе «Что исправлено» OTCHET.md листа):", ""] + rem
    return out


def pairs(D: Data) -> list[tuple[str, float | None, float | None, float]]:
    out = []
    for spec in ("orig", "cur", "cur_i5"):
        for h in HS:
            it = D.find(SPEC_ITOG, spec=spec, h=h)
            if it:
                out.append((f"цель full h{h}: S2_ITOG ({spec}) против TSELI", D.num(it[0], "target_full"), D.goal("full", h), TOL))
    for r in D.table(SPEC_2019):
        out.append((f"цель 2019 h{r['h']}: S2_2019 ({r['spec']}) против TSELI", D.num(r, "target_test2019"), D.goal("test2019", r["h"]), TOL))
    x5, i5 = D.one(SPEC_ITOG, spec="cur", h=5), D.one(SPEC_ITOG, spec="cur_i5", h=5)
    w = lambda ser: D.one("h5/h5_windows.csv", series=ser, window="full")  # noqa: E731
    out.append(("М17 full h5, ступень: spec и h5", D.num(x5, "M17"), D.num(w("XL6K1"), "m17"), TOL))
    out.append(("М17 full h5, действующая: spec и h5", D.num(i5, "M17"), D.num(w("I5K1"), "m17"), TOL))
    out.append(("М17 full h5, ступень: spec и razl (узел 6, КЛ1)",
                D.num(x5, "M17"), D.num(next(iter(D.find("razl/RAZL_M17.csv", **{"узел": "6", "вариант": "КЛ1", "окно": "full"})), None), "М17 общие"), TOL))
    l6 = D.one(SPEC_ITOG, spec="cur", h=22)
    p1 = D.one("h22/P1_TOCHKA.csv", version=D.txt(l6, "spec_id"), window="osn")
    out.append(("М17 full h22: spec и h22", D.num(l6, "M17"), D.num(p1, "m17"), TOL))
    out.append(("D1 h22: spec и h22", D.num(l6, "D1"), D.num(p1, "d1"), TOL))
    return out


def consistency_block(D: Data) -> list[str]:
    rows, bad = [], 0
    for name, a, b, tol in pairs(D):
        ok = a is not None and b is not None and abs(a - b) <= tol
        bad += not ok
        rows.append([name, dec(a, 6) if a is not None else "нет", dec(b, 6) if b is not None else "нет", T.yes_no(ok)])
    probs = goal_problems(D)
    out = md_table(["сверка между листами", "значение A", "значение B", "совпало"], rows)
    out += ["", f"Цели в `itog/TSELI.csv` против файла-источника (путь:строка): " + ("совпали" if not probs else "; ".join(probs)) + f". Расхождений между листами: {bad}."]
    return out


def section7(D: Data) -> list[str]:
    out = ["## 7. Проверки", "", "### 7.1. Реестр гейтов по листам", ""] + gates_block(D)
    out += ["", "### 7.2. Независимые проверки", ""] + verify_block(D) + [""] + S7B.h22_boot_block(D) + [""] + S7B.analyst_block(D)
    out += ["", "### 7.3. Согласованность цифр между листами", ""] + consistency_block(D)
    out += ["", "### 7.4. Тесты и команды", "", f"Число тестов в отчёт не вписано: его печатает `bash {SCRIPT}` (итог pytest по явному списку файлов); перечень команд — `{CMD}`."]
    return out


def section8(D: Data) -> list[str]:
    out = ["## 8. Отступления и оговорки", "","Дословно из `OTCHET.md` листов (разделы «Отступления»; у листа spec такого раздела нет — взят раздел «Расхождения (первыми)»):"]
    for sheet, _ in SHEETS:
        text = read(D, f"{sheet}/OTCHET.md")
        secs = G.sections(text, r"Отступления")
        if not secs:
            secs = G.sections(text, r"Расхождения")
        if not secs:
            out += ["", f"### Лист {sheet}", "", D.gap(f"{sheet}/OTCHET.md", "нет раздела отступлений")]
        for head, body in secs:
            out += ["", f"### Лист {sheet} — {head}", ""] + [("> " + ln if ln.strip() else ">") for ln in body.splitlines()]
    out += ["", "### Оговорка о числе пар окна full", "", S7B.window_note(D)]
    out += ["", "### Отступления этого отчёта", "",
            "- Признака «открыто / закрыто» у замечаний независимых проверок в csv и в `VERIFY_*.md` нет: в 7.2 показаны все заголовки, статус правок — в OTCHET.md листа.",
            "- Числа берутся только из csv и json листов и из `itog/TSELI.csv`; ничего не пересчитывалось из рядов и не обучалось."]
    return out


def section10(D: Data) -> list[str]:
    out = ["## 10. Места «нет в csv листа …»", ""]
    if not D.gaps:
        return out + ["Нет: каждое число отчёта найдено в csv листов."]
    return out + [f"- лист {sheet}: {rel} — {what}" for sheet, rel, what in D.gaps]
