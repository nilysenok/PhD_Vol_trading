"""M5: отчёт владельцу по честному варианту (S5, S6) одной командой.

    python3 scripts/diap/m_otchet.py                 # собрать docs/plany/diap/OTCHET_CHESTNYJ.md
    python3 scripts/diap/m_otchet.py --check         # пересобрать в память и сравнить с файлом (расхождение — код 1)
Опции: --diap <каталог> (другой каталог входов; по умолчанию docs/plany/diap), --fajl <путь> (другой файл отчёта).
Ничего не считает движком отбора: читает готовые таблицы `tables/m_*.csv`, реестр, цели и журнал. Каждый вывод — сравнение чисел
из таблиц; числа в тексте не вписаны руками. Нет необязательной таблицы — в разделе явная строка «ещё не посчитано».
Коды: 0 — OK; 1 — расхождение (файл отчёта не равен пересборке, либо таблицы не сходятся между собой: строка в stderr);
2 — отказ (нет обязательного входа, таблицы не сходятся с целями или с реестром, пропущен номер круга).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_glavnoe as G  # noqa: E402
import m_otchet_krugi as K  # noqa: E402
import m_otchet_luchshie as L  # noqa: E402
import m_otchet_param as PM  # noqa: E402
import m_otchet_razbor as R  # noqa: E402
import m_otchet_slova as SL  # noqa: E402
from l9_format import Otkaz  # noqa: E402

OTCHET = C.DIAP / "OTCHET_CHESTNYJ.md"


def sobrat(diap=None):
    """Текст отчёта целиком из входов каталога `diap`."""
    SL.PREDUPREZHDENIYA.clear()
    ctx = C.Kontekst(diap)
    t = ["# Честный отбор параметров S5 (Pivot Points) и S6 (VWAP): отчёт по кругам", "",
         "Статус: разработка, период оценки 2022–2025 (после аудита). Параметры каждой бумаги выбираются только по данным до даты "
         "отбора; подбор варианта по близости к цели на тех же годах — подгонка, число — потолок, а не оценка вне выборки "
         "(честная половина — раздел 8). Данные 2026 года в выборе не участвуют. Показатели — в процентах, Шарп — безразмерный; "
         "хэши входных таблиц — в разделе 11.", "", "Термины (один раз):", ""] + [f"- {x}" for x in SL.TERMINY] + [""]
    try:
        for f in (G.glavnoe, G.razdel1, R.razdel2, G.razdel3, K.razdel4, K.razdel5, R.razdel6, L.razdel7, L.razdel8, L.razdel9,
                  R.razdel10, G.razdel11):
            t += f(ctx)
    except PM.NeRazobrano as e:
        raise Otkaz(str(e)) from e
    return "\n".join(t).rstrip("\n") + "\n"


MARKERY = ("РАСХОЖДЕНИЕ", "не совпадает")


def problemy(tekst):
    """Строки отчёта с расхождением таблиц между собой (кроме цитат журнала): при любой — код возврата 1."""
    return [x for x in tekst.splitlines() if not x.startswith(">") and any(m in x for m in MARKERY)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="сравнить файл отчёта с пересборкой, ничего не писать")
    ap.add_argument("--fajl", default=None, help="файл отчёта")
    ap.add_argument("--diap", default=None, help="каталог входов (docs/plany/diap)")
    a = ap.parse_args(argv)
    fajl = Path(a.fajl) if a.fajl else (Path(a.diap) / "OTCHET_CHESTNYJ.md" if a.diap else OTCHET)
    try:
        tekst = sobrat(a.diap)
    except Otkaz as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    for imya in SL.PREDUPREZHDENIYA:
        print(f"ПРЕДУПРЕЖДЕНИЕ: в описании варианта осталось внутреннее имя {imya}: добавьте перевод в m_otchet_slova.py", file=sys.stderr)
    bad = problemy(tekst)
    for x in bad:
        print(f"РАСХОЖДЕНИЕ в таблицах (код 1): {x[:300]}", file=sys.stderr)
    if not a.check:
        fajl.write_text(tekst, encoding="utf-8")
        print(f"записан {fajl}")
        return 1 if bad else 0
    if bad:
        return 1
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
