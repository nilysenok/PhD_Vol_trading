"""L9: раздел «Главное» (в начале отчёта). Каждое число и каждый вывод — из таблиц и их флагов, руками ничего не вписано."""
import re
from decimal import Decimal

from l9_format import (KOLICHESTVO, ZNAKOV, chisl, data_slovami, fmt, fmt_kak_est, fmt_kratko, fmt_stavka, gody_perioda,
                       komissiya, period_iz_svoda, stavki, stroka, znakov_v_pechati)
from l9_razdely_a import NAZV, dopusk, imya_pokazatelya, kak_schitaetsya


def konec(dannye, period):
    """Последняя дата периода словами — из диапазона в l7_svod."""
    r = stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=period)
    return data_slovami(r["diapazon"].split("..")[1])


def dobavleno_dnej(dannye):
    """Число торговых дней, добавленных периодом 2 к периоду 1."""
    d = [int(stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=p)["dnej"]) for p in ("P1", "P2")]
    return d[1] - d[0]


def svod(dannye, period, strat, pokazatel):
    return stroka(dannye["l6_svod"], period=period, strategiya=strat, pokazatel=pokazatel)


def opr(dannye, pokazatel, osnova, delitel, usrednenie):
    return stroka(dannye["l6_opredeleniya"], pokazatel=pokazatel, osnova=osnova, delitel=delitel, usrednenie=usrednenie)


def vne_dopuska(dannye, period="P1"):
    return [r for r in dannye["l6_svod"] if r["period"] == period and r["v_predelah_5pct"] != "да"]


def _popadayut(dannye, r):
    """Определения «сделок в год» (все строки l6_opredeleniya) для стратегии строки r: (значение, число в допуске, ближайшее)."""
    op = [x for x in dannye["l6_opredeleniya"] if x["pokazatel"] == r["pokazatel"]]
    lo, hi = float(r["dopusk_min"]), float(r["dopusk_max"])
    zn = [(float(x[r["strategiya"]]), x) for x in op]
    return op, [x for v, x in zn if lo <= v <= hi], min(zn, key=lambda t: max(lo - t[0], t[0] - hi, 0))


def punkt_dopusk(dannye):
    rows = [r for r in dannye["l6_svod"] if r["period"] == "P1"]
    v = sum(r["v_predelah_5pct"] == "да" for r in rows)
    vne = vne_dopuska(dannye)
    t = (f"**Воспроизведение.** За период печати ({period_iz_svoda(dannye, 'P1')}) в пределах ±5 % от напечатанного {v} из "
         f"{len(rows)} показателей. ")
    if not vne:
        return t + "Вне допуска — ни одного."
    chasti = []
    for r in vne:
        _, nd, pct = NAZV[r["pokazatel"]]
        chasti.append(f"{imya_pokazatelya(r)}: расчётное {fmt(r['vosproizvedeno'], nd, pct)}, напечатано "
                      f"{fmt_kak_est(r['napechatano'], pct)}, допуск {dopusk(r, pct)}")
    return t + f"Вне допуска {KOLICHESTVO.get(len(vne), len(vne))} — " + "; ".join(chasti) + "."


def _o_sdelkah(dannye, r):
    """Что показывает перебор определений для строки r (сделок в год): число проверенных, попадающие в допуск."""
    op, vnutri, (blizh, _) = _popadayut(dannye, r)
    st = r["strategiya"]
    t = (f"Проверено {chisl(len(op), 'определение', 'определения', 'определений')} сделок в год (приложение, таблица П1); "
         f"для {st} ")
    if not vnutri:
        vse_vyshe = all(float(x[st]) > float(r["dopusk_max"]) for x in op)
        t += (f"ни одно не попадает в допуск, {'наименьшее' if vse_vyshe else 'ближайшее к допуску'} — {fmt(blizh, 2)}.")
        if r["sovpadaet_pri_okruglenii"] == "да":
            t += (f" Напечатанное {fmt_kak_est(r['napechatano'])} получается из того же расчёта ({fmt(r['vosproizvedeno'], 3)}) "
                  f"округлением до {ZNAKOV[znakov_v_pechati(r['napechatano'])]}.")
        return t + " Попасть в допуск можно только подбором определения под ответ; этого не делали. Предложение — раздел 3."
    spisok = "; ".join(f"«{kak_schitaetsya(x)}» — {fmt(x[st], 2)}" for x in vnutri)
    return (t + f"в допуск попадают {len(vnutri)}: {spisok}. Какое из них считать верным — решение владельца; генератор печати "
            "считал по определению из таблицы П1 (столбец «Так считал генератор печати»). Предложение — раздел 3.")


def punkt_pochemu(dannye):
    vne = [r for r in vne_dopuska(dannye) if r["pokazatel"] == "sdelok_v_god"]
    t = "**Почему его не «довести».** "
    if vne:
        return t + " ".join(_o_sdelkah(dannye, r) for r in vne)
    if vne_dopuska(dannye):
        return t + "Для показателей вне допуска перебора определений в таблицах нет."
    return t + "Показателей вне допуска нет, подбирать определение не требуется."


def _sh(dannye, v, s, p="P1", pole="sharpe_ew"):
    return stroka(dannye["l7_svod"], variant=v, strategiya=s, period=p)[pole]


def punkt_otbor(dannye):
    g = gody_perioda(dannye, "P1")
    nap = {s: svod(dannye, "P1", s, "sharpe_skhema_pechati")["napechatano"] for s in ("S5", "S6")}
    return (f"**Отбор параметров.** В коде диссертации параметры года выбираются на окне данных, которое включает сам этот "
            f"год, при комиссии отбора {komissiya('COMM_ISHODNAYA')} % (результат оценивается при {komissiya('COMM', 'l2_yadro.py')} %). "
            f"Если выбирать параметры года только по данным до этого года, Шарп за {g}: S5 — {fmt(_sh(dannye, 'V1', 'S5', pole='sharpe_pechat'), 3)} "
            f"по схеме печати и {fmt(_sh(dannye, 'V1', 'S5'), 3)} при равных весах; S6 — {fmt(_sh(dannye, 'V1', 'S6'), 3)}. "
            f"Против напечатанных {fmt_kak_est(nap['S5'])} и {fmt_kak_est(nap['S6'])}. Что из этого писать в диссертации — "
            "решение владельца.")


def punkt_komissiya(dannye):
    return (f"**Отбор при комиссии {komissiya('COMM_SNIZHENNAYA')} % (окно как в диссертации).** Шарп при равных весах: "
            f"S5 {fmt(_sh(dannye, 'V2', 'S5'), 3)}, S6 {fmt(_sh(dannye, 'V2', 'S6'), 3)}; сделок в год "
            f"{fmt(_sh(dannye, 'V2', 'S5', pole='sdelok_vhodov_v_god'), 2)} и {fmt(_sh(dannye, 'V2', 'S6', pole='sdelok_vhodov_v_god'), 2)} "
            f"против {fmt(_sh(dannye, 'V0', 'S5', pole='sdelok_vhodov_v_god'), 2)} и {fmt(_sh(dannye, 'V0', 'S6', pole='sdelok_vhodov_v_god'), 2)}.")


def nulevye_gody(dannye):
    """Годы S5 (кроме хвоста), в которых ни одна бумага с весом не торгует: [(год, бумаг с весом, Шарп схемы)]."""
    g = [r for r in dannye["l6_po_godam"] if r["strategiya"] == "S5"]
    hvost = max(r["god"] for r in g)
    return [(r["god"], r["bumag_s_vesom"], r["sharpe_skhema_pechati"]) for r in g
            if r["god"] != hvost and r["bumag_s_vesom_torguyut"] == "0"]


def punkt_vesa(dannye, n):
    s5 = svod(dannye, "P1", "S5", "sharpe_skhema_pechati")
    t = (f"**Веса S5.** Напечатанный Шарп S5 ({fmt_kak_est(s5['napechatano'])}; воспроизведено {fmt(s5['vosproizvedeno'], 3)}) "
         "получен по схеме весов, обратных волатильности бумаги на обучающем окне")
    nul = nulevye_gody(dannye)
    if nul:
        t += ": " + ", ".join(f"в {g} году из {b} бумаг с весом не торгует ни одна (Шарп года {fmt(sh, 3)} по построению)"
                              for g, b, sh in nul)
    return t + f". При равных весах по всем {n} бумагам Шарп S5 — {fmt(_sh(dannye, 'V0', 'S5'), 3)}."


def god_s_vyhodnymi(dannye):
    """Строка S5 года (не хвоста) с наибольшим числом дат на субботу и воскресенье."""
    hvost = max(r["god"] for r in dannye["l6_po_godam"])
    return max((r for r in dannye["l6_po_godam"] if r["strategiya"] == "S5" and r["god"] != hvost),
               key=lambda r: int(r["dat_v_vyhodnye"]))


def punkt_dati(dannye):
    def ch(tip):
        return stroka(dannye["l6_spravochnye"], tip=tip, period="P1", strategiya="S5")

    god = god_s_vyhodnymi(dannye)
    return (f"**Число торговых дат.** В {god['god']} году в данных {chisl(god['dnej'], 'дата', 'даты', 'дат')}, из них "
            f"{god['dat_v_vyhodnye']} — выходные дни (торги выходного дня). Поэтому период 1 — это "
            f"{chisl(float(ch('chislo_dat_perioda')['chislo']), 'дата', 'даты', 'дат')}, или {fmt(ch('let_po_delitelyu_generatora')['chislo'], 2)} "
            f"«года» по делителю 252, при {fmt(ch('let_kalendarnyh')['chislo'], 2)} календарного года периода; от этого "
            "зависят «сделок в год» и годовые величины.")


def gody_rashozhdeniya(r):
    """Годы, в которых ряд печати отличается от ключевой ставки: от первой ступени с другой ставкой до конца отрезка."""
    stupeni = re.findall(r"([\d.]+) % \(с \d{2}\.\d{2}\.(\d{4})\)", r["klyuchevaya_stavka_po_datam_vstupleniya"])
    drugie = [g for s, g in stupeni if Decimal(s) != Decimal(r["stavka_pct_godovyh"])]
    if not drugie:
        return r["data_konca"][:4]
    a, b = drugie[0], r["data_konca"][:4]
    return a if a == b else f"{a}–{b}"


def rashozhdenie_stavki(dannye):
    """Где ряд печати расходится с ключевой ставкой (по флагам l6_stavka) и где источника для сверки в ветке нет."""
    st = dannye["l6_stavka"]
    t = ""
    for r in (x for x in st if x["ryad_raven_klyuchevoj"] == "нет"):
        m = re.search(r"до ([\d.]+) п\. п\.", r["klyuchevaya_pometka"])
        god = gody_rashozhdeniya(r)
        t += (f" Ряд печати расходится с ключевой ставкой в {god} {'году' if len(god) == 4 else 'годах'}"
              + (f" (до {fmt_kratko(m[1])} п. п.)" if m else "") + ".")
    bez = [x for x in st if x["klyuchevaya_pometka"] == "нет источника в ветке"]
    if bez:
        t += f" Для {bez[0]['data_nachala'][:4]}–{bez[-1]['data_konca'][:4]} источника для сверки в ветке нет."
    return t


def punkt_stavka(dannye):
    pech, hv = stavki(dannye)
    t = (f"**Ставка.** За {gody_perioda(dannye, 'P1')} взят ряд, по которому считалась диссертация (в нём "
         f"{fmt_stavka(pech['stavka_pct_godovyh'])} держится до {data_slovami(pech['data_konca'])}); за хвост "
         f"({data_slovami(hv['data_nachala'])} — {data_slovami(hv['data_konca'])}) — {fmt_stavka(hv['stavka_pct_godovyh'])} "
         "по датам вступления в силу.")
    return t + rashozhdenie_stavki(dannye) + (" Файла ставки владельца в ветке трендовых стратегий пока нет; пересчёт с ним — "
                                              "те же команды с ключом ставки (раздел 11).")


def punkt_risunok(dannye, n):
    fs = dannye["l6_fig41_sverka"]
    ok = sum(r["sovpadaet"] == "да" for r in fs)
    return ("**Скрипт рисунка.** Сделки в год и доля прибыльных в скрипте рисунка вписаны числами вручную; они равны "
            f"округлённым средним по {n} бумагам из файла показателей по бумагам ({ok} значений из {len(fs)}; в эти значения "
            "входят и доходность, экспозиция, просадка).")


def punkt_period(dannye):
    return (f"**Период до {konec(dannye, 'P2')}** сравнивается с числами, напечатанными для {gody_perioda(dannye, 'P1')}; "
            f"расхождения там — от {chisl(dobavleno_dnej(dannye), 'добавленного дня', 'добавленных дней', 'добавленных дней')}, причины по каждому "
            "показателю — под таблицей 2.")


def glavnoe(dannye, n):
    """Раздел 0: восемь пунктов и скрипт рисунка."""
    pt = [punkt_dopusk(dannye), punkt_pochemu(dannye), punkt_otbor(dannye), punkt_komissiya(dannye), punkt_vesa(dannye, n),
          punkt_dati(dannye), punkt_stavka(dannye), punkt_period(dannye), punkt_risunok(dannye, n)]
    return ["## 0. Главное", "", *[f"- {p}" for p in pt], ""]
