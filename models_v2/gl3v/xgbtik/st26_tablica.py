"""Лист К8-Л2: таблица «старая опора в двух чтениях» — уже открытые пары прежней версии (X-025 и T19u25) в чтении А и чтении Б, справка T18gp_0 в формах версии.

Новых пар не открывается (`sravn_data.check_opened` — отказ на неоткрытой), `POPYTKI.csv` не читается на запись; прогнозы — файлы ячеек плюс строки конца декабря 2025 (`st26_stroki`).
Чтение Б обязано дать «Было» блока (`WAS`, до 4 знаков) — иначе ValueError. Цели — карточка круга 8, п. 5. Строки таблицы: окно full (А и Б), full+ (дополнительная цель h5 / h22), тест 2019.

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st26_tablica      # пишет krug_8/STARAYA_OPORA_DVA_CHTENIYA.{md,csv}
"""
from __future__ import annotations

import csv

from . import sravn_data as SD, st26_metrika as MK, st26_stroki as SK
from .consts import DOC

OUT = DOC / "krug_8"
PAIRS = (("П1", 1, "T12_18gp12", "T2c30"), ("П2", 5, "T12_20v100", "T2c30"), ("П3", 22, "T12_20v100", "T2a"), ("П4", 22, "T19u25", "T2a"),
         ("С1", 1, "T18gp_0", "T2c30"), ("С2", 5, "T18gp_0", "T2c30"), ("С3", 22, "T18gp_0", "T2a"))  # П — пары версии, С — справка «опора без деревьев»
TARGET = {1: (0.390, 0.270), 5: (0.930, 0.385), 22: (1.100, 0.459)}  # full / тест 2019
EXTRA = {5: 0.700, 22: 0.855}  # дополнительные цели full (карточка, п. 1)
WAS = {"П1": 0.3808, "П2": 0.6726, "П4": 0.7795, "П3": 0.7763}  # «Было» блока: чтение Б, full


def status(fact: float, target: float) -> str:
    return "взята" if fact <= target else "нет"


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def build(res: dict) -> list:
    """Строки таблицы (словари) по метрикам пар `res[(ступень, h, форма)]` из `pair_two_readings`."""
    out = []
    for code, h, st, f in PAIRS:
        m = res[(st, h, f)]
        t_full, t19 = TARGET[h]
        rows = [("full", m["full_a"], m["full_b"], t_full), ("2019", m["t19"], m["t19"], t19)]
        if h in EXTRA:
            rows.insert(1, ("full+", m["full_a"], m["full_b"], EXTRA[h]))
        for win, a, b, tgt in rows:
            out.append({"kod": code, "h": h, "stupen": st, "forma": f, "okno": win, "A": a, "B": b, "cel": tgt, "otkl_A_pct": MK.deviation(a, tgt), "status": status(a, tgt)})
    return out


def compute(root=None) -> dict:
    """{(ступень, h, форма): метрики в двух чтениях}; пара обязана быть открыта (`check_opened`)."""
    SD.register_all()
    for _, _, st, f in PAIRS:
        SD.check_opened(st, f)
    extra = SK.build_all(log=lambda s: None)
    res = {}
    for _, h, st, f in PAIRS:
        rows = MK.read_rows_a(st, h, extra=extra[(st, h)])
        res[(st, h, f)] = MK.pair_two_readings(rows, [f])[f]
    for code, h, st, f in PAIRS:
        if code in WAS and round(res[(st, h, f)]["full_b"], 4) != WAS[code]:
            raise ValueError(f"{code}: чтение Б {res[(st, h, f)]['full_b']:.6f} не совпало с «Было» {WAS[code]}")
    return res


def md(rows: list) -> str:
    legend = "\n".join(f"{c} = h{h} {st} · {f}" for c, h, st, f in PAIRS)
    head = "| пара | окно | А | Б | цель | откл,% | статус |\n|---|---|---|---|---|---|---|"
    body = "\n".join(f"| {r['kod']} | {r['okno']} | {fmt(r['A'])} | {fmt(r['B'])} | {fmt(r['cel'], 3)} | {fmt(r['otkl_A_pct'], 1)} | {r['status']} |" for r in rows)
    return ("# Старая опора в двух чтениях (К8-Л2)\n\nА — по году даты прогноза (с концом декабря 2025);\nБ — прежнее чтение (цель не позже 31.12.2025).\n"
            "2019 в чтениях одинаков; откл — по А; новых пар нет.\n\n```\n" + legend + "\n```\n\n" + head + "\n" + body + "\n")


def main() -> None:
    rows = build(compute())
    OUT.mkdir(exist_ok=True)
    (OUT / "STARAYA_OPORA_DVA_CHTENIYA.md").write_text(md(rows), encoding="utf-8")
    with open(OUT / "STARAYA_OPORA_DVA_CHTENIYA.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(md(rows))


if __name__ == "__main__":
    main()
