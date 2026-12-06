"""M5/M8b: отчёты владельцу по честному варианту (S5, S6) одной командой — три файла в `docs/plany/diap/`:
`ITOG_CHESTNYJ.md` (итог на одну страницу, до 60 строк), `OTCHET_CHESTNYJ.md` (основной, до 350 строк), `OTCHET_CHESTNYJ_prilozhenie.md`.

    python3 scripts/diap/m_otchet.py                 # собрать три файла
    python3 scripts/diap/m_otchet.py --check         # пересобрать в память и сравнить со всеми тремя файлами (расхождение — код 1)
Опции: --diap <каталог> (другой каталог входов; по умолчанию docs/plany/diap), --fajl <путь> (другой файл основного отчёта; итог и
приложение лежат рядом с ним).
Ничего не считает движком отбора: читает готовые таблицы `tables/m_*.csv`, реестр, цели и журнал. Каждый вывод — сравнение чисел
из таблиц; числа в тексте не вписаны руками. Нет необязательной таблицы — в разделе явная строка «ещё не посчитано».
Коды: 0 — OK; 1 — расхождение (файл не равен пересборке, либо таблицы не сходятся между собой: строка в stderr);
2 — отказ (нет обязательного входа, таблицы не сходятся с целями или с реестром, пропущен номер круга).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog as I  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_glavnoe as G  # noqa: E402
import m_otchet_pravila as PV  # noqa: E402
import m_otchet_krugi as K  # noqa: E402
import m_otchet_luchshie as L  # noqa: E402
import m_otchet_param as PM  # noqa: E402
import m_otchet_prilozhenie as PR  # noqa: E402
import m_otchet_razbor as R  # noqa: E402
import m_otchet_slova as SL  # noqa: E402
from l9_format import Otkaz  # noqa: E402

OTCHET = C.DIAP / "OTCHET_CHESTNYJ.md"
FAJLY = {"itog": "ITOG_CHESTNYJ.md", "osnovnoj": "OTCHET_CHESTNYJ.md", "prilozhenie": "OTCHET_CHESTNYJ_prilozhenie.md"}


def _tekst(stroki):
    return "\n".join(stroki).rstrip("\n") + "\n"


def _osnovnoj(ctx):
    t = ["# Честный отбор параметров S5 (Pivot Points) и S6 (VWAP): отчёт по кругам", "",
         "Статус: разработка, период оценки 2022–2025 (после аудита). Параметры каждой бумаги выбираются только по данным до даты "
         "отбора; подбор варианта по близости к цели на тех же годах — подгонка: число получено подбором на тех же годах, а не вне "
         "выборки (честная половина — раздел 8). Слово «потолок» в отчёте не используется: «верхняя граница задним числом» — лучшие "
         "параметры, выбранные по самим 2022–2025 (раздел 2.3). Данные 2026 года в выборе не участвуют. Показатели — в процентах, Шарп — безразмерный. "
         "Итог на страницу — `ITOG_CHESTNYJ.md`; большие таблицы и хэши входов — `OTCHET_CHESTNYJ_prilozhenie.md`.", "",
         "Термины (один раз):", ""] + [f"- {x}" for x in SL.TERMINY] + [""]
    for f in (G.glavnoe, G.razdel1, R.razdel2, G.razdel3, K.razdel4, K.razdel5, R.razdel6, L.razdel7, L.razdel8, L.razdel9,
              R.razdel10, G.razdel11, PV.razdel12, PV.razdel13):
        t += f(ctx)
    return _tekst(t)


def sobrat_vse(diap=None):
    """{ключ из FAJLY: текст} — итог, основной отчёт и приложение из входов каталога `diap` (одна общая загрузка таблиц)."""
    SL.PREDUPREZHDENIYA.clear()
    ctx = C.Kontekst(diap)
    try:
        return {"itog": _tekst(I.itog(ctx)), "osnovnoj": _osnovnoj(ctx), "prilozhenie": _tekst(PR.prilozhenie(ctx))}
    except PM.NeRazobrano as e:
        raise Otkaz(str(e)) from e


def sobrat(diap=None):
    """Текст основного отчёта (разделы 0–11) из входов каталога `diap`."""
    return sobrat_vse(diap)["osnovnoj"]


def sobrat_prilozhenie(diap=None):
    return sobrat_vse(diap)["prilozhenie"]


def sobrat_itog(diap=None):
    return sobrat_vse(diap)["itog"]


MARKERY = ("РАСХОЖДЕНИЕ", "не совпадает")


def problemy(tekst):
    """Строки отчёта с расхождением таблиц между собой (кроме цитат журнала): при любой — код возврата 1."""
    return [x for x in tekst.splitlines() if not x.startswith(">") and any(m in x for m in MARKERY)]


def _vokrug_metki(x, polosa=150):
    """Кусок длинной строки вокруг первой метки расхождения (начало строки может быть длинным: метка не должна оказаться за обрезкой)."""
    i = min(x.find(m) for m in MARKERY if m in x)
    return x[max(0, i - polosa): i + 2 * polosa]


def _sverit(fajl, tekst):
    """Код 0 — файл равен пересборке; 1 — расхождение (строка в stderr)."""
    if not fajl.is_file():
        print(f"РАСХОЖДЕНИЕ: нет файла {fajl}", file=sys.stderr)
        return 1
    stoit = fajl.read_text(encoding="utf-8")
    if stoit == tekst:
        return 0
    for i, (x, y) in enumerate(zip(stoit.splitlines(), tekst.splitlines()), 1):
        if x != y:
            print(f"РАСХОЖДЕНИЕ: {fajl.name}, строка {i}:\n  в файле: {x[:160]}\n  пересборка: {y[:160]}", file=sys.stderr)
            return 1
    print(f"РАСХОЖДЕНИЕ: {fajl.name}: разная длина файла", file=sys.stderr)
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="сравнить три файла с пересборкой, ничего не писать")
    ap.add_argument("--fajl", default=None, help="файл основного отчёта (итог и приложение — рядом)")
    ap.add_argument("--diap", default=None, help="каталог входов (docs/plany/diap)")
    a = ap.parse_args(argv)
    osnov = Path(a.fajl) if a.fajl else (Path(a.diap) / FAJLY["osnovnoj"] if a.diap else OTCHET)
    puti = {k: osnov.with_name(v) for k, v in FAJLY.items()}
    puti["osnovnoj"] = osnov
    try:
        teksty = sobrat_vse(a.diap)
    except Otkaz as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    for imya in SL.PREDUPREZHDENIYA:
        print(f"ПРЕДУПРЕЖДЕНИЕ: в отчёте осталось внутреннее имя {imya} (поле варианта или столбец таблицы): оно показано как есть; "
              "перевод словами — в m_otchet_slova.py (поля) или m_otchet_stolbcy.py (столбцы)", file=sys.stderr)
    bad = [x for t in teksty.values() for x in problemy(t)]
    for x in bad:
        print(f"РАСХОЖДЕНИЕ в таблицах (код 1): {_vokrug_metki(x)}", file=sys.stderr)
    if not a.check:
        for k, t in teksty.items():
            puti[k].write_text(t, encoding="utf-8")
            print(f"записан {puti[k]}")
        return 1 if bad else 0
    if bad:
        return 1
    kody = [_sverit(puti[k], t) for k, t in teksty.items()]
    if any(kody):
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
