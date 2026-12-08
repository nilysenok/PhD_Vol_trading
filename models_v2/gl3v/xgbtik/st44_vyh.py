"""Лист ЗК-Л3: запрет поправки деревьев по выходным — какие даты он задел. Всё из `zakrytie/VYHODNYE.csv` (лист ЗК-Л1): даты, число бумаг со строкой, пометка, сводка по годам.
Общий для описания 2.2 (`st40_text`, `st40_cav`) и приложения (`st44_part`); чисел в тексте, вписанных руками, нет."""
from __future__ import annotations

import datetime as dt

from .st40_src import num
from .st40_tabl import block, ru

WORK = "рабочая суббота (перенос)"
TRADE = "торги выходного дня"


def dates(rows: list) -> list:
    """[(дата, день, бумаг, строк, пометка)] по возрастанию даты."""
    return sorted((r["data"], r["den"], int(num(r["bumag"])), int(num(r["strok"])), r["pometka"]) for r in rows if r["tip"] == "data")


def years(rows: list) -> list:
    """[(год, дат, строк, строк года на горизонт, доля %)] — строки сводки csv."""
    return [(int(r["god"]), int(num(r["dat"])), int(num(r["strok"])), int(num(r["strok_goda"])), num(r["dolya_pct"])) for r in rows if r["tip"] == "god"]


def lonely_saturdays(rows: list) -> list:
    """Субботы 2025 года и позже, у которых следующего дня (воскресенья) нет среди задетых дат: на них нет воскресной сессии."""
    d = {x[0] for x in dates(rows)}
    return [x[0] for x in dates(rows) if x[1] == "суббота" and x[4] == TRADE and (dt.date.fromisoformat(x[0]) + dt.timedelta(1)).isoformat() not in d]


def totals(rows: list) -> dict:
    ds, ys = dates(rows), years(rows)
    work, trade = [x for x in ds if x[4] == WORK], [x for x in ds if x[4] == TRADE]
    return {"dates": len(ds), "strok": sum(x[3] for x in ds), "per_h": sum(y[2] for y in ys), "all_rows": sum(y[3] for y in ys), "work": work, "trade": trade,
            "work_strok": sum(x[3] for x in work), "trade_strok": sum(x[3] for x in trade),
            "sat": sum(x[1] == "суббота" for x in trade), "sun": sum(x[1] == "воскресенье" for x in trade)}


def ddmm(d: str) -> str:
    y, m, dd = d.split("-")
    return f"{dd}.{m}.{y}"


def prose(rows: list) -> str:
    """Точное описание для текста: сколько дат, какие, на скольких горизонтах, оговорка про одинокую субботу."""
    t, ys = totals(rows), years(rows)
    first, last = t["trade"][0][0], t["trade"][-1][0]
    y25 = next(y for y in ys if y[0] == int(first[:4]))
    zero = ", ".join(str(y[0]) for y in ys if not y[1])
    return (f"Запрет задел даты прогноза в субботу или воскресенье: дат — {t['dates']}, строк — {t['strok']} на каждом из горизонтов 1, 5 и 22 (из {t['all_rows']} строк 2017–2025 на горизонт, {ru(t['strok'] / t['all_rows'] * 100, 2)} %); "
            f"запрет действует на всех трёх горизонтах. Рабочие субботы (по календарю торгов MOEX проекта, до 30.12.2024): дат — {len(t['work'])}, строк — {t['work_strok']}: {work_txt(rows)}. "
            f"Торги выходного дня: дат — {len(t['trade'])} (с {ddmm(first)} по {ddmm(last)}; суббот — {t['sat']}, воскресений — {t['sun']}), строк — {t['trade_strok']}, это {ru(y25[4], 1)} % строк {y25[0]} года.{lone_note(rows)} "
            f"«Задел» значит: прогноз версии на такой строке равен прогнозу опоры в той же форме прогноза (поправка деревьев нулевая); день недели берётся по дате прогноза. В годах {zero} дат нет. "
            "Полный список дат — в приложении.")


def work_txt(rows: list) -> str:
    t = totals(rows)
    return "; ".join(f"{y}: " + ", ".join(ddmm(x[0]) for x in t["work"] if x[0].startswith(str(y))) for y in sorted({int(x[0][:4]) for x in t["work"]}))


def lone_note(rows: list) -> str:
    """Оговорка о субботе без воскресной сессии (в данных проекта — 01.11.2025): внешний факт не вносится."""
    lone, t = lonely_saturdays(rows), totals(rows)
    if len(lone) != 1:
        return ""
    return (f" Суббота {ddmm(lone[0])} — единственная из задетых суббот {lone[0][:4]} года, после которой в данных нет воскресной сессии ({next(x[2] for x in t['trade'] if x[0] == lone[0])} бумаг со строкой): "
            "если по производственному календарю она была переносом рабочего дня, пометка этой даты — «рабочая суббота»; календаря торгов за 2025 год в файлах проекта нет, "
            "пометка по правилу «вне календаря» не менялась, внешний факт не вносился.")


def years_txt(rows: list) -> str:
    """«2018 — 51 из 4318; …» — строки, задетые запретом, и строки года на горизонт; только годы с задетыми датами."""
    return "; ".join(f"{y[0]} — {y[2]} из {y[3]}" for y in years(rows) if y[1])


def year_block(rows: list) -> str:
    ys = years(rows)
    tail = [[str(y[0]), str(y[3]), str(y[1]), str(y[2]), ru(y[4], 1)] for y in ys]
    tail.append(["всего", str(sum(y[3] for y in ys)), str(sum(y[1] for y in ys)), str(sum(y[2] for y in ys)), ru(sum(y[2] for y in ys) / sum(y[3] for y in ys) * 100, 1)])
    return block(["год", "строк года", "дат", "задето", "доля,%"], tail)


def dates_block(rows: list) -> str:
    short = {WORK: "раб.суббота", TRADE: "торги вых.дня"}
    return block(["дата", "день", "бумаг", "пометка"], [[x[0], x[1], str(x[2]), short[x[4]]] for x in dates(rows)], left=2)
