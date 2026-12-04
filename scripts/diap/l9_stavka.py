"""L9: ставка — пункт «Ставка» раздела «Главное» и раздел 9. Все числа — из таблиц l6_stavka, l6_stavka_rashozhdeniya, l6_spravochnye."""
import re

from l9_format import (chisl, data_slovami, fmt, fmt_stavka, gody_perioda, md_table, ochistit, stavki, stroka)

SKHEMY = (("S5, равные веса", "S5", "ravnye_vesa_W1_EW"), ("S5, схема печати", "S5", "pechat_W2_InvVol"),
          ("S6, равные веса (= схема печати)", "S6", "ravnye_vesa_W1_EW"))
KLYUCH = "stavka_vstuplenie_ves_period"
DATY = ("торговая дата", "торговые даты", "торговых дат")


def _kod(t):
    """Имена файлов и полей (со знаком «_») — в обратные кавычки."""
    return re.sub(r"[\w./\-]*_[\w./\-]*\w", lambda m: f"`{m[0]}`", t)


def istochnik(t):
    m = re.match(r"ряд печати из (.+)$", t)
    return f"ряд печати диссертации, {_kod(m[1])}" if m else _kod(t)


def otrezki_tekst(dannye):
    """Все отрезки, где ряд печати не равен ключевой ставке: даты, ставка ряда, ключевая, число дат (из l6_stavka_rashozhdeniya)."""
    rows = dannye["l6_stavka_rashozhdeniya"]
    if not rows:
        return " Ряд печати равен ключевой ставке по датам вступления в силу на всех датах расчёта."
    vsego = sum(int(r["chislo_dat"]) for r in dannye["l6_stavka"])
    chast = "; ".join(f"{data_slovami(r['data_nachala'])} — {data_slovami(r['data_konca'])}: в ряду {fmt_stavka(r['stavka_pechati_pct'])}, "
                      f"ключевая {fmt_stavka(r['klyuchevaya_stavka_pct'])} ({chisl(r['chislo_dat'], *DATY)})" for r in rows)
    return (f" Ряд печати не равен ключевой ставке по датам вступления в силу (ряд владельца в ветке) в "
            f"{chisl(len(rows), 'отрезке', 'отрезках', 'отрезках')}, всего {chisl(sum(int(r['chislo_dat']) for r in rows), *DATY)} из "
            f"{vsego}: {chast}.")


def sharpe_klyuch(dannye, period, tip=KLYUCH):
    """Шарп при ставке по датам вступления на всём периоде против Шарпа при ряде печати — по строкам справочной таблицы."""
    ch = []
    for imya, s, sk in SKHEMY:
        r = stroka(dannye["l6_spravochnye"], tip=tip, period=period, strategiya=s, skhema=sk)
        ch.append(f"{imya} — {fmt(r['sharpe_stavka'], 3)} против {fmt(r['bazovyj_sharpe_stavka'], 3)} ({fmt(r['delta'], 3, False, True)})")
    return "; ".join(ch)


def punkt_stavka(dannye):
    pech, hv = stavki(dannye)
    return (f"**Ставка.** Исходного файла `cbr_key_rate.parquet` нет; в `docs/plany/trend/` ветки трендовых стратегий файла владельца "
            f"пока нет. За {gody_perioda(dannye, 'P1')} в расчёте печати стоит ряд, сохранённый в файле позиций диссертации (в нём "
            f"{fmt_stavka(pech['stavka_pct_godovyh'])} держится до {data_slovami(pech['data_konca'])}); за хвост "
            f"({data_slovami(hv['data_nachala'])} — {data_slovami(hv['data_konca'])}) — {fmt_stavka(hv['stavka_pct_godovyh'])} по датам "
            f"вступления в силу.{otrezki_tekst(dannye)} Шарп при ставке по датам вступления в силу на всём периоде (против ряда печати): "
            f"период 1: {sharpe_klyuch(dannye, 'P1')}; период 2: {sharpe_klyuch(dannye, 'P2')}. Пересчёт с другим файлом ставки — те "
            "же команды с ключом ставки (раздел 11).")


def _tablica_shara(dannye, tip, period, zag):
    st = []
    for imya, s, sk in SKHEMY:
        r = stroka(dannye["l6_spravochnye"], tip=tip, period=period, strategiya=s, skhema=sk)
        st.append([imya, fmt(r["bazovyj_sharpe_stavka"], 3), fmt(r["sharpe_stavka"], 3), fmt(r["delta"], 3, False, True)])
    return md_table(["Строка", *zag], st)


def stavka(dannye):
    """Раздел 9: отрезки ряда ставки с ключевой ставкой, где они расходятся, Шарп при ставке по датам вступления."""
    pech, hv = stavki(dannye)
    a, b = fmt_stavka(hv["stavka_pct_godovyh"]), fmt_stavka(pech["stavka_pct_godovyh"])
    out = ["## 9. Ставка", "",
           f"{gody_perioda(dannye, 'P1')}: ряд, по которому считалась диссертация (ряд печати, сохранённый в файле позиций). Исходного файла "
           "`cbr_key_rate.parquet` нет. Ключевая ставка по датам вступления в силу — ряд владельца в ветке (`fastbt/rates/"
           "key_rate_cbr_vladelec.csv`), после его последней даты — файл `docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv`; "
           "на общих датах файлы совпадают (расхождение — отказ), строки позже 3 февраля 2026 не применяются. В `docs/plany/trend/` "
           f"ветки трендовых стратегий файла владельца пока нет.{otrezki_tekst(dannye)} Хвост: {a} по датам вступления в силу, с "
           f"{data_slovami(hv['data_nachala'])} ({chisl(hv['chislo_dat'], *DATY)}).", ""]
    out += md_table(["С", "По", "Ставка, % годовых", "Торговых дат", "Источник", "Ключевая ставка по датам вступления в силу",
                     "Ряд равен ключевой", "Пометка"],
                    [[data_slovami(r["data_nachala"]), data_slovami(r["data_konca"]), fmt_stavka(r["stavka_pct_godovyh"]),
                      r["chislo_dat"], istochnik(r["istochnik"]), ochistit(r["klyuchevaya_stavka_po_datam_vstupleniya"]) or "—",
                      r["ryad_raven_klyuchevoj"] or "—", ochistit(r["klyuchevaya_pometka"]) or "—"] for r in dannye["l6_stavka"]])
    out += ["", "### Таблица 8. Период 1: ставка 2025 года по датам вступления вместо ряда печати", "",
            *_tablica_shara(dannye, "diagnostika_stavka_vstuplenie", "P1",
                            ["Шарп при ряде печати", "Шарп при ставке по датам вступления", "Изменение"])]
    out += ["", f"### Таблица 9. Период 2: ставка последнего дня ряда печати ({b}) вместо ставки хвоста ({a})", "",
            *_tablica_shara(dannye, "p2_stavka_hvosta_kak_2025", "P2", [f"Шарп при ставке хвоста {a}", f"Шарп при {b}", "Изменение"])]
    out += ["", "### Таблица 9а. Где ряд печати не равен ключевой ставке по датам вступления в силу", ""]
    out += md_table(["С", "По", "Ставка ряда печати", "Ключевая ставка", "Разность, п. п.", "Торговых дат"],
                    [[data_slovami(r["data_nachala"]), data_slovami(r["data_konca"]), fmt_stavka(r["stavka_pechati_pct"]),
                      fmt_stavka(r["klyuchevaya_stavka_pct"]), fmt(r["raznost_pp"], 2, False, True), r["chislo_dat"]]
                     for r in dannye["l6_stavka_rashozhdeniya"]])
    out += ["", "### Таблица 9б. Шарп при ставке по датам вступления в силу на всём периоде", ""]
    for p, pn in (("P1", "Период 1"), ("P2", "Период 2")):
        out += [f"{pn}:", "", *_tablica_shara(dannye, KLYUCH, p, ["Шарп при ряде печати", "Шарп при ставке по датам вступления",
                                                                    "Изменение"]), ""]
    return out + ["Шарп одного хвоста при обеих ставках — таблица 4б.", ""]
