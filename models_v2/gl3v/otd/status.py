"""Р7-OTD10: статус независимой проверки и ход циклов гибрида C10–C12 — из реестра вердиктов (последняя строка по объекту главнее); статус печати LSTM/GRU — из `STATUSY.csv`.

Статус, «ждёт проверки» и «горизонт завершён» константами не пишутся: нет строк реестра по циклу — «ждёт проверки» выводится из отсутствия строк.
"""
from __future__ import annotations

import re

from .render import Section
from .src import DASH, P, OtdError, Src, fmt, need, num

REG, T4, COV = P + "VERIFY_STATUS_ITOG.csv", P + "T4/", P + "COVERAGE/STATUSY.csv"
CYCLES = (10, 11, 12)
VERDICTS = ("воспроизведено", "не воспроизведено", "расхождение", "не проверено")
COLS = ["Цикл", "h", "Кандидатов", "Прошли R1", "Лучший по преимуществу к базе, % (dev)", "Независимая проверка (реестр вердиктов)", "Источник"]


def is_cycle(n: int, r: dict) -> bool:
    obj, note = r.get("объект") or "", r.get("примечание") or ""
    return bool(re.search(rf"T4C{n}H|^C{n}[A-Z0-9]*_", obj)) or note.startswith(f"VERIFY_C{n}")


def cycle_status(rows: list, n: int) -> tuple:
    """(текст статуса, число объектов): последняя строка по объекту главнее; строк нет — «ждёт проверки»."""
    last: dict = {}
    for r in rows:
        if is_cycle(n, r):
            v = (r.get("вердикт") or "").strip()
            if not v.startswith(VERDICTS):  # хвост примечания с запятой не мешает; запятая в объекте сдвигает вердикт
                raise OtdError(f"{REG}: вердикт строки цикла C{n} не распознан ({(r.get('объект') or '')[:40]!r}: {v[:30]!r}): запятая в объекте без кавычек?")
            last[r["объект"]] = v
    if not last:
        return "в реестре строк нет: ждёт проверки", 0
    rem = [o for o, v in last.items() if v.startswith("воспроизведено с замечани")]
    ok = [o for o, v in last.items() if v == "воспроизведено"]
    bad = sorted(f"{o[:40]}: {v}" for o, v in last.items() if o not in rem and o not in ok)
    txt = f"воспроизведено: {len(ok)}; с замечаниями: {len(rem)}; иной вердикт: {len(bad)}" + (f" ({'; '.join(bad)})" if bad else "")
    return txt, len(last)


def _r1(src: Src, rel: str, default_h: str) -> list:
    rows = src.csv(rel)
    if rows and not {"name", "adv_pct", "pass"} <= set(rows[0]):
        raise OtdError(f"{rel}: нет столбцов name, adv_pct, pass")
    out, hs = [], sorted({r.get("h", default_h) for r in rows}, key=lambda x: (x == DASH, int(x) if x.isdigit() else 0))
    for h in hs:
        g = [r for r in rows if r.get("h", default_h) == h]
        best = max(g, key=lambda r: num(r["adv_pct"]) if num(r["adv_pct"]) is not None else -1e9)
        out.append((h, len(g), sum(1 for r in g if r["pass"].strip().lower() in ("true", "1", "да")), f"{best['name']}: {fmt(num(best['adv_pct']), 2)}"))
    return out


def cycles(src: Src) -> Section:
    reg = src.csv_part(REG, lambda r: any(is_cycle(n, r) for n in CYCLES), "циклы C10–C12")
    rows = []
    for n in CYCLES:
        d = src.root / T4 / f"C{n}"
        if not d.is_dir():
            continue
        st, _ = cycle_status(reg, n)
        files = sorted(d.glob(f"**/C{n}*_R1.csv"))
        if not files:
            rows.append([f"C{n}", DASH, DASH, DASH, "правило R1 ещё не записано: цикл считается", st, f"{T4}C{n}/"])
        for f in files:
            rel = str(f.relative_to(src.root))
            card = next(iter(sorted(f.parent.glob(f"C{n}_CARD_h*.md"))), None)
            dh = re.search(r"_h(\d+)", card.name).group(1) if card is not None and re.search(r"_h(\d+)", card.name) else DASH
            for h, k, p, best in _r1(src, rel, dh):
                rows.append([f"C{n}", h, str(k), str(p), best, st, rel])
    if not rows:
        raise OtdError("нет каталогов циклов гибрида T4/C10–C12")
    return Section("(в3) Ход циклов C10–C12 гибрида: правило R1 против базы B0 (dev) и независимая проверка", COLS, rows, key=2, tag="(в3)",
                   note="Статус проверки — из реестра `VERIFY_STATUS_ITOG.csv`: по объектам цикла берётся последняя строка; нет строк — «ждёт проверки». "
                        "Кандидатов — строк правила R1 в файле цикла; «Прошли R1» — по столбцу `pass`; преимущество — столбец `adv_pct` (плюс — лучше базы). Цикл без файла R1 считается. В манифест выпуска попадают только принятые и проверенные каналы.")


def later_cycles(src: Src, fix: dict) -> list:
    """Циклы гибрида, новее всех, вошедших в манифесты (id канала `T4C<n>H…`): их в выпуск нет, но каталоги идут."""
    used = [int(m.group(1)) for hs in fix.values() if (m := re.match(r"T4C(\d+)H", hs["hybrid"]["id"]))]
    top = max(used) if used else 0
    return [n for n in range(top + 1, top + 6) if next(iter((src.root / T4 / f"C{n}").glob(f"**/C{n}*_R1.csv")), None) is not None]  # цикл идёт, когда есть файл правила R1 (архитектурный разбор без R1 — не цикл)


def print_status(src: Src, model: str, h: int):
    """Статус печати из `COVERAGE/STATUSY.csv` («совпало» … заменено на «…»): текст или None, если в статусе о печати не сказано."""
    r = need(src.csv(COV), "COVERAGE/STATUSY", модель=model, h=h)
    m = re.search(r"заменено на «([^»]+)»", r["основание"])
    return m.group(1) if m else None
