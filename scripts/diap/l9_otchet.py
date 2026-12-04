"""L9a: итоговый отчёт владельцу по подходу A (S5, S6) одной командой.

    python3 scripts/diap/l9_otchet.py                 # собрать docs/plany/diap/OTCHET_A.md
    python3 scripts/diap/l9_otchet.py --check         # пересобрать в память и сравнить с файлом (расхождение — код 1)
Опции: --fajl <путь> (другой файл отчёта), --tablicy <каталог> (другие входные таблицы).
Ничего не пересчитывает: читает готовые таблицы l6_*.csv и l7_*.csv. Коды: 0 — OK; 1 — расхождение; 2 — отказ.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l9_razdely_a as A  # noqa: E402
import l9_razdely_b as B  # noqa: E402
from l9_format import ROOT, TABL, Otkaz, zagruzit  # noqa: E402

OTCHET = ROOT / "docs/plany/diap/OTCHET_A.md"


def sobrat(papka=None):
    """Текст отчёта целиком из таблиц каталога `papka` (по умолчанию docs/plany/diap/tables)."""
    papka = Path(papka) if papka else TABL
    d = zagruzit(papka)
    p1, p2 = A.period_iz_svoda(d, "P1"), A.period_iz_svoda(d, "P2")
    n = sum(1 for r in d["l6_po_tikeram"] if r["strategiya"] == "S5" and r["period"] == "P1")
    periody = [("P1", "Период 1"), ("P2", "Период 2")]
    t = ["# Подход A: S5 (Pivot Points) и S6 (VWAP) — напечатанное и воспроизведённое", "",
         "Статус: проверка напечатанного, до аудита. Числа получены на одной выборке без честной половины: "
         "потолок, не оценка вне выборки. Дата сборки не пишется.", "",
         f"Период 1: {p1}. Период 2: {p2}. Показатели — в процентах, Шарп — с тремя знаками. "
         "Напечатанные числа показаны так, как они стоят в тексте диссертации.", ""]
    t += ["## 1. Напечатано и воспроизведено, период 1", ""]
    t += A.tablica1(d, "P1", 1, f"Напечатано и воспроизведено, {p1}")
    t += ["## 2. Напечатано и воспроизведено, период 2", ""]
    t += A.tablica1(d, "P2", 2, f"То же на периоде {p2}")
    t += A.opredeleniya(d)
    t += ["## 4. По бумагам", ""]
    t += A.po_bumagam(d, "P1", 3, f"По бумагам, {p1}", n)
    t += A.po_bumagam(d, "P2", "3б", f"По бумагам, {p2}", n)
    t += A.po_godam(d)
    t += ["## 6. Справочные строки рядом с напечатанным", ""]
    for s in ("S5", "S6"):
        for p, nm in periody:
            t += B.tablica5(d, s, p, "5", f"{s}, {nm.lower()}: {p1 if p == 'P1' else p2}", n)
    t += ["В таблицах 6 и 6б «изменение» — разность Шарпа без бумаги и Шарпа со всеми бумагами той же базы.", ""]
    t += B.tablica6(d, "S5", "6", "S5: Шарп без каждой бумаги по очереди, две базы", periody, n)
    t += B.tablica6(d, "S6", "6б", "S6: Шарп без каждой бумаги по очереди", periody, n)
    t += ["## 7. Варианты отбора параметров по годам", ""]
    t += B.tablica7(d)
    t += B.gde_lezhit(papka)
    return "\n".join(t).rstrip("\n") + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="сравнить файл отчёта с пересборкой, ничего не писать")
    ap.add_argument("--fajl", default=str(OTCHET), help="файл отчёта")
    ap.add_argument("--tablicy", default=None, help="каталог входных таблиц")
    a = ap.parse_args(argv)
    fajl = Path(a.fajl)
    try:
        tekst = sobrat(a.tablicy)
    except Otkaz as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    if not a.check:
        fajl.write_text(tekst, encoding="utf-8")
        print(f"записан {fajl}")
        return 0
    if not fajl.is_file():
        print(f"РАСХОЖДЕНИЕ: нет файла {fajl}", file=sys.stderr)
        return 1
    stoit = fajl.read_text(encoding="utf-8")
    if stoit == tekst:
        print("OK")
        return 0
    for i, (x, y) in enumerate(zip(stoit.splitlines(), tekst.splitlines()), 1):
        if x != y:
            print(f"РАСХОЖДЕНИЕ: строка {i}:\n  в файле: {x[:160]}\n  пересборка: {y[:160]}", file=sys.stderr)
            return 1
    print("РАСХОЖДЕНИЕ: разная длина файла", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
