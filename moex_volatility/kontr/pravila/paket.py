"""K31 (К-032 п. 2): пакет таблиц по лучшему открытому варианту (I06) — `PAKET_<id>.md` и `PAKET_<id>_*.csv` в каталоге `pravila/`.
Только читает готовые csv и JSON этого каталога (цен нет, `krug` и `vorota` не запускаются); повторный запуск даёт те же файлы побайтно.
Разделы 1–4 — `paket_tablicy`, 5–7 — `paket_ustoj`.
Запуск: `python3 -m moex_volatility.kontr.pravila.paket --variant I06 --out docs/plany/kontr/pravila`."""
import argparse
import json
from pathlib import Path

from . import paket_tablicy as pt
from . import paket_ustoj as pu

SHIRINA = 60


def sobrat(D):
    """(текст markdown, {имя csv: таблица}) по всем семи разделам."""
    j = json.loads((D.kat / "varianty" / f"{D.vid}.json").read_text(encoding="utf-8"))
    md = [f"# Пакет по открытому варианту {D.vid} (К-032 п. 2)", "",
          f"Вариант: {j['opisanie']}",
          f"Открыт в круге разработки {D.krug} (`SVOD_OTKRYTIJ.csv`, `VOROTA_REESTR.csv`); разработка 27.03.2015–30.12.2021, ворота 03.01.2022–03.02.2026. "
          "Построено `paket.py` из готовых csv и JSON каталога `pravila/`; ничего не пересчитывалось, цены не читались.", "",
          "Ставка (К-034): основной ряд — ключевая ставка по датам вступления; прежний ряд — рядом, отдельным столбцом или блоком «прежн.» "
          "(`VOROTA_STAVKA.csv`). На разработке 27.03.2015–30.12.2021 ряды совпадают побитно, столбца «прежн.» там нет. "
          "Что осталось на прежнем ряде — названо в своём месте (моменты и блок (2) раздела 6в).", "",
          "Период 2022–03.02.2026 — выборка отбора: лучший из K открытых завышен отбором. Отложенная выборка 02.03–10.11.2026 не открывалась. "
          "Январь–февраль 2026 показан отдельно и «не для выбора». Шкала «в год» — календарная.", ""]
    if D.isp != pt.ZAKR:
        md += [f"Основное исполнение — {D.isp_nazv} (внутридневной вариант: сигнал на баре, вход на следующем); закрытие t — рядом, в тех же таблицах и csv. "
               "Таблицы с одним исполнением (разделы 1, 4, 5а, 6а, 7б) — по основному.", ""]
    if D.predmet == "S2":
        md += ["Предмет пакета — S2: S1 тождественна S1 открытого ранее варианта (показана, но нового не даёт). Устойчивость (раздел 5б, 6) и итоги — по S2; "
               "сдвиги меняют только S2.", ""]
    if D.posle:
        md += ["Вариант открыт после смены ряда ставки: основные столбцы файлов ворот — основной ряд, прежний — столбцы `…_prezhnyaya_stavka` (Шарп, мера, планка; "
               "годовые Шарпы 2022–2025 на прежнем ряде не считались). Правила словами для раздела 2.3 — отдельный файл.", ""]
    csvs = {}
    for razdel in (pt.razdel1, pt.razdel2, pt.razdel3, pt.razdel4, pu.razdel5, pu.razdel6, pu.razdel7):
        m, c = razdel(D)
        md += m
        csvs.update(c)
    return "\n".join(md) + "\n", csvs


def proverit_shirinu(tekst):
    """Строки внутри блоков кода не шире 60 знаков; иначе ошибка с номером строки."""
    vnutri = False
    for i, s in enumerate(tekst.splitlines(), 1):
        if s.startswith("```"):
            vnutri = not vnutri
        elif vnutri and len(s) > SHIRINA:
            raise ValueError(f"строка {i} в блоке кода {len(s)} знаков > {SHIRINA}: {s!r}")


def postroit(vhod, out, vid):
    D = pt.Dannye(vhod, vid)
    tekst, csvs = sobrat(D)
    proverit_shirinu(tekst)
    out = Path(out)
    (out / f"PAKET_{vid}.md").write_text(tekst, encoding="utf-8")
    for imya, t in csvs.items():
        t.to_csv(out / f"{imya.replace('I06', vid)}.csv", index=False)
    return tekst, csvs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default="I06")
    ap.add_argument("--out", default="docs/plany/kontr/pravila")
    ap.add_argument("--vhod", default=None, help="каталог входов (по умолчанию — --out)")
    a = ap.parse_args(argv)
    postroit(a.vhod or a.out, a.out, a.variant)


if __name__ == "__main__":
    main()
