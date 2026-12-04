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
import l9_format as FM  # noqa: E402
import l9_glavnoe as G  # noqa: E402
import l9_konec as K  # noqa: E402
import l9_parametry as P  # noqa: E402
import l9_pravki as PV  # noqa: E402
import l9_prichiny as PR  # noqa: E402
import l9_razdely_a as A  # noqa: E402
import l9_razdely_b as B  # noqa: E402
import l9_stavka as ST  # noqa: E402
from l9_format import ROOT, TABL, Otkaz, chisl, zagruzit  # noqa: E402

OTCHET = ROOT / "docs/plany/diap/OTCHET_A.md"


def sobrat(papka=None):
    """Текст отчёта целиком из таблиц каталога `papka` (по умолчанию docs/plany/diap/tables)."""
    papka = Path(papka) if papka else TABL
    d = zagruzit(papka)
    FM.proverit_napechatano(d, sravnit_s_fajlom=papka == TABL)
    p1, p2 = FM.period_iz_svoda(d, "P1"), FM.period_iz_svoda(d, "P2")
    n = FM.chislo_bumag(d)
    periody = [("P1", "Период 1"), ("P2", "Период 2")]
    dop = chisl(G.dobavleno_dnej(d), "торговый день", "торговых дня", "торговых дней")
    hv = FM.stavki(d)[1]
    hvost = f"{FM.data_slovami(hv['data_nachala'])} — {FM.data_slovami(hv['data_konca'])}"
    god_hvosta = max(r["god"] for r in d["l6_po_godam"])
    t = ["# Подход A: S5 (Pivot Points) и S6 (VWAP) — напечатанное и воспроизведённое", "",
         "Статус: проверка напечатанного, до аудита. Числа получены на одной выборке без честной половины: "
         "потолок, не оценка вне выборки.", "",
         f"Период 1: {p1}. Период 2: {p2}. Показатели — в процентах, Шарп — с тремя знаками. "
         "Напечатанные числа показаны так, как они стоят в тексте диссертации.", ""]
    t += G.glavnoe(d, n)
    t += ["## 1. Таблица 1. Напечатано и воспроизведено, период 1", ""]
    t += A.tablica1(d, "P1", 1, f"Напечатано и воспроизведено, {p1}", n, prichiny=PR.punkty(d, "P1"))
    t += ["## 2. Таблица 2. Напечатано и воспроизведено, период 2", ""]
    t += A.tablica1(d, "P2", 2, f"То же на периоде {p2}", None, [
        f"Период 2 сравнивается с числами, напечатанными для периода 1: он длиннее на {dop} (хвост {hvost}), поэтому "
        "расхождения здесь ожидаемы. Причины — по одному предложению на показатель:"], PR.punkty(d, "P2"))
    t += PV.pravki_teksta(d, n)
    t += ["## 4. Таблицы 3 и 3б. По бумагам", "", *P.legenda(P.chislo_konfiguracij(d))]
    t += P.po_bumagam(d, "P1", 3, f"По бумагам, {p1}", n)
    t += P.po_bumagam(d, "P2", "3б", f"По бумагам, {p2}", n, god_hvosta)
    t += B.po_godam(d, n)
    t += ["## 6. Таблицы 5а–5г. Справочные строки рядом с напечатанным", "",
          "Доходность, экспозиция, сделки в год, просадка и доля прибыльных — средние по бумагам и от схемы весов не зависят; "
          "различается только Шарп. «Сделок в год» — среднее по бумагам входов из нуля, делённых на число лет бумаги (дат / 252); "
          "вход в первую дату ряда бумаги не считается, как в генераторе печати (строка исходного кода — в приложении).", ""]
    for nomer, s, p in (("5а", "S5", "P1"), ("5б", "S5", "P2"), ("5в", "S6", "P1"), ("5г", "S6", "P2")):
        t += B.tablica5(d, s, p, nomer, f"{s}, {'период 1: ' + p1 if p == 'P1' else 'период 2: ' + p2}", n)
    t += [B.SNOSKA, ""]
    t += ["## 7. Таблицы 6 и 6б. Шарп без каждой бумаги", "",
          "«Изменение» — разность Шарпа без бумаги и Шарпа со всеми бумагами той же базы (при исключении одной бумаги "
          "делитель портфеля — на единицу меньше).", ""]
    t += B.tablica6(d, "S5", "6", "S5: Шарп без каждой бумаги по очереди, две базы", periody, n)
    t += B.tablica6(d, "S6", "6б", "S6: Шарп без каждой бумаги по очереди", periody, n)
    t += ["## 8. Таблица 7. Варианты отбора параметров по годам", ""]
    t += B.tablica7(d) + B.tablicy_smen(d)
    t += ST.stavka(d)
    t += K.prilozhenie(d)
    t += K.gde_lezhit(papka, G.konec(d, "P2"))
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
