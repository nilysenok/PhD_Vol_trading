"""L9: ставка — пункт «Ставка» раздела «Главное» и раздел 9. Все числа — из таблиц l6_stavka_osnovnaya, l6_stavka, l6_stavka_rashozhdeniya,
l6_spravochnye. Основной ряд (Д-008) — ключевая ставка по датам вступления в силу; ряд диссертации — справочный."""
import csv
import re

from l9_format import (ROOT, chisl, data_slovami, fmt, fmt_stavka, gody_perioda, md_table, ochistit, stavki, stroka)

SKHEMY = (("S5, равные веса", "S5", "ravnye_vesa_W1_EW"), ("S5, схема печати", "S5", "pechat_W2_InvVol"),
          ("S6, равные веса (= схема печати)", "S6", "ravnye_vesa_W1_EW"))
KLYUCH = "stavka_vstuplenie_ves_period"
DATY = ("торговая дата", "торговые даты", "торговых дат")
POLYA_OSN = ("bazovyj_sharpe_stavka", "sharpe_stavka", "delta")  # строки KLYUCH: ряд диссертации (база), основной ряд, их разность
POLYA_DIS = ("bazovyj_sharpe_ryad_dissertacii", "sharpe_stavka_ryad_dissertacii", "delta_ryad_dissertacii")  # то же при ряде диссертации
OSNOVNOJ_FAJL = "docs/plany/diap/stavka_klyuchevaya.csv"
PODTVERZHDENIYA = ROOT / "docs/plany/diap/issledovaniya/2026-12-04_klyuchevaya_stavka_fevral_2022.csv"


def _kod(t):
    """Имена файлов и полей (со знаком «_») — в обратные кавычки."""
    return re.sub(r"[\w./\-]*_[\w./\-]*\w", lambda m: f"`{m[0]}`", t)


def istochnik(t):
    m = re.match(r"ряд печати из (.+)$", t)
    return f"ряд диссертации, {_kod(m[1])}" if m else _kod(t)


def ist_osnovnogo(t):
    """Источник шага основного ряда словами: «первоисточник cbr.ru, решение 11 февраля 2022: ссылка»; файлы — в обратных кавычках."""
    m = re.match(r"первоисточник cbr\.ru, решение (\d{4}-\d{2}-\d{2}): (\S+)$", t)
    return f"первоисточник cbr.ru, решение {data_slovami(m[1])}: {m[2]}" if m else _kod(t)


def _podtverzhdeniya():
    """Шаги, проверенные по первоисточнику (`PODTVERZHDENIYA`): {дата вступления: (ставка, дата решения, ссылка)}; нет файла — пусто."""
    if not PODTVERZHDENIYA.is_file():
        return {}
    with PODTVERZHDENIYA.open(encoding="utf-8") as f:
        return {r["data_vstupleniya"]: (float(r["stavka_pct"]), r["data_resheniya"], r["source_url"].split(" ; ")[0]) for r in csv.DictReader(f)}


def ist_shaga(r):
    """Подпись шага основного ряда: источник из таблицы; если шаг из ряда владельца совпал с первоисточником (cbr.ru) по дате вступления
    и ставке — «подтверждено по первоисточнику (cbr.ru), решение …: ссылка». Расхождение не молчит: «ряд владельца и первоисточник не совпали»."""
    t = ist_osnovnogo(r["istochnik"])
    p = _podtverzhdeniya().get(r["data_vstupleniya"])
    if p is None or r["istochnik"].startswith("первоисточник"):
        return t
    if abs(p[0] - float(r["stavka_pct"])) > 1e-9:
        return f"{t}; ряд владельца и первоисточник не совпали ({fmt_stavka(p[0])})"
    return f"{t}; подтверждено по первоисточнику (cbr.ru), решение {data_slovami(p[1])}: {p[2]}"


def pervoistochnik(dannye):
    """Шаги основного ряда, взятые из первоисточника (поправки), текстом: «14 февраля 2022 — 9,5 % (источник)»."""
    rows = [r for r in dannye["l6_stavka_osnovnaya"] if r["istochnik"].startswith("первоисточник")]
    return "; ".join(f"{data_slovami(r['data_vstupleniya'])} — {fmt_stavka(r['stavka_pct'])} ({ist_osnovnogo(r['istochnik'])})" for r in rows)


def otrezki_tekst(dannye):
    """Все отрезки, где ряд диссертации не равен основному: даты, ставка ряда диссертации, основная, число дат (l6_stavka_rashozhdeniya)."""
    rows = dannye["l6_stavka_rashozhdeniya"]
    if not rows:
        return " Ряд диссертации равен основному на всех датах расчёта."
    vsego = sum(int(r["chislo_dat"]) for r in dannye["l6_stavka"])
    chast = "; ".join(f"{data_slovami(r['data_nachala'])} — {data_slovami(r['data_konca'])}: в ряду диссертации "
                      f"{fmt_stavka(r['stavka_pechati_pct'])}, в основном {fmt_stavka(r['klyuchevaya_stavka_pct'])} "
                      f"({chisl(r['chislo_dat'], *DATY)})" for r in rows)
    return (f" Ряд диссертации не равен основному в {chisl(len(rows), 'отрезке', 'отрезках', 'отрезках')}, всего "
            f"{chisl(sum(int(r['chislo_dat']) for r in rows), *DATY)} из {vsego}: {chast}.")


def sharpe_klyuch(dannye, period, tip=KLYUCH):
    """Шарп при основном ряду против Шарпа при ряде диссертации (разность) — по строкам справочной таблицы."""
    ch = []
    for imya, s, sk in SKHEMY:
        r = stroka(dannye["l6_spravochnye"], tip=tip, period=period, strategiya=s, skhema=sk)
        ch.append(f"{imya} — {fmt(r['sharpe_stavka'], 3)} против {fmt(r['bazovyj_sharpe_stavka'], 3)} ({fmt(r['delta'], 3, False, True)})")
    return "; ".join(ch)


def punkt_stavka(dannye):
    pech, hv = stavki(dannye)
    return (f"**Ставка.** Основной ряд — ключевая ставка Банка России по датам вступления в силу (`{OSNOVNOJ_FAJL}`: ряд владельца, "
            f"дальше файл 2025–2026; шаги из первоисточника — {pervoistochnik(dannye)}). Шарп в таблицах считается по нему; рядом — Шарп при ряде "
            f"ставки диссертации (сохранён в файле позиций диссертации; {fmt_stavka(pech['stavka_pct_godovyh'])} держится до "
            f"{data_slovami(pech['data_konca'])}, за хвост ({data_slovami(hv['data_nachala'])} — {data_slovami(hv['data_konca'])}) — "
            f"{fmt_stavka(hv['stavka_pct_godovyh'])} по основному ряду).{otrezki_tekst(dannye)} Шарп при основном ряду против ряда диссертации: "
            f"период 1: {sharpe_klyuch(dannye, 'P1')}; период 2: {sharpe_klyuch(dannye, 'P2')}. Исходного файла `cbr_key_rate.parquet` нет; "
            "в `docs/plany/trend/` ветки трендовых стратегий файла владельца пока нет. Пересчёт с другим файлом ставки — те же команды с ключом ставки (раздел 11).")


def _tablica_shara(dannye, tip, period, zag, polya=POLYA_DIS):
    st = []
    for imya, s, sk in SKHEMY:
        r = stroka(dannye["l6_spravochnye"], tip=tip, period=period, strategiya=s, skhema=sk)
        st.append([imya, fmt(r[polya[0]], 3), fmt(r[polya[1]], 3), fmt(r[polya[2]], 3, False, True)])
    return md_table(["Строка", *zag], st)


def stavka(dannye):
    """Раздел 9: основной ряд и его источники, отрезки ряда диссертации, где он расходится с основным, Шарп при обоих рядах."""
    pech, hv = stavki(dannye)
    a, b = fmt_stavka(hv["stavka_pct_godovyh"]), fmt_stavka(pech["stavka_pct_godovyh"])
    out = ["## 9. Ставка", "",
           f"{gody_perioda(dannye, 'P1')}. ОСНОВНОЙ ряд (решение владельца): ключевая ставка Банка России по датам вступления в силу — `{OSNOVNOJ_FAJL}`. "
           "Собран командой `scripts/diap/l7_stavka.py` из ряда владельца (`fastbt/rates/key_rate_cbr_vladelec.csv`), файла "
           "`docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv` (после последней даты ряда владельца) и поправок по первоисточнику "
           "(`docs/plany/diap/issledovaniya/2026-12-04_klyuchevaya_stavka_fevral_2022.csv`; поправка добавляется, если такой даты вступления "
           "нет, а при другом значении на той же дате сборка отказывает). Строки позже 3 февраля 2026 не применяются. "
           f"Шаги из первоисточника: {pervoistochnik(dannye)}. СПРАВОЧНЫЙ ряд диссертации: сохранённый в файле позиций диссертации (ряд печати, "
           f"`msp_positions.parquet`); исходного файла `cbr_key_rate.parquet` нет.{otrezki_tekst(dannye)} Хвост: {a} по основному ряду, с "
           f"{data_slovami(hv['data_nachala'])} ({chisl(hv['chislo_dat'], *DATY)}).", "",
           "### Таблица 8а. Основной ряд: шаги ключевой ставки, действующие на периоде расчёта", ""]
    out += md_table(["Вступление в силу", "Ставка, % годовых", "Источник шага"],
                    [[data_slovami(r["data_vstupleniya"]), fmt_stavka(r["stavka_pct"]), ist_shaga(r)]
                     for r in dannye["l6_stavka_osnovnaya"]])
    out += ["", "### Отрезки ряда диссертации", ""]
    out += md_table(["С", "По", "Ставка, % годовых", "Торговых дат", "Источник", "Основной ряд (по датам вступления в силу)",
                     "Ряд диссертации равен основному", "Пометка"],
                    [[data_slovami(r["data_nachala"]), data_slovami(r["data_konca"]), fmt_stavka(r["stavka_pct_godovyh"]),
                      r["chislo_dat"], istochnik(r["istochnik"]), ochistit(r["klyuchevaya_stavka_po_datam_vstupleniya"]) or "—",
                      r["ryad_raven_klyuchevoj"] or "—", ochistit(r["klyuchevaya_pometka"]) or "—"] for r in dannye["l6_stavka"]])
    out += ["", "### Таблица 8. Период 1: ряд диссертации, ставка 2025 года по датам вступления вместо ряда печати", "",
            *_tablica_shara(dannye, "diagnostika_stavka_vstuplenie", "P1",
                            ["Шарп при ряде диссертации", "Шарп при ставке 2025 по датам вступления", "Изменение"])]
    out += ["", f"### Таблица 9. Период 2: ряд диссертации, ставка последнего дня периода 1 ({b}) вместо ставки хвоста ({a})", "",
            *_tablica_shara(dannye, "p2_stavka_hvosta_kak_2025", "P2", [f"Шарп при ставке хвоста {a}", f"Шарп при {b}", "Изменение"])]
    out += ["", "### Таблица 9а. Где ряд диссертации не равен основному ряду (ключевой ставке по датам вступления в силу)", ""]
    out += md_table(["С", "По", "Ставка ряда диссертации", "Основной ряд", "Разность, п. п.", "Торговых дат"],
                    [[data_slovami(r["data_nachala"]), data_slovami(r["data_konca"]), fmt_stavka(r["stavka_pechati_pct"]),
                      fmt_stavka(r["klyuchevaya_stavka_pct"]), fmt(r["raznost_pp"], 2, False, True), r["chislo_dat"]]
                     for r in dannye["l6_stavka_rashozhdeniya"]])
    out += ["", "### Таблица 9б. Шарп: основной ряд (ключевая ставка по датам вступления в силу) и ряд диссертации", ""]
    for p, pn in (("P1", "Период 1"), ("P2", "Период 2")):
        out += [f"{pn}:", "", *_tablica_shara(dannye, KLYUCH, p, ["Шарп при ряде диссертации", "Шарп при основном ряду (ключевая ставка)",
                                                                    "Разность (основной − ряд диссертации)"], POLYA_OSN), ""]
    return out + ["Шарп одного хвоста при обеих ставках — таблица 4б.", ""]
