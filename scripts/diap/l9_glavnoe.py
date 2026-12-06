"""L9: раздел «Главное» (в начале отчёта). Каждое число и каждый вывод — из таблиц и их флагов, руками ничего не вписано."""
import re

from l9_format import (KOLICHESTVO, ZNAKOV, chisl, data_slovami, fmt, fmt_kak_est, gody_perioda, komissiya, ochistit, period_iz_svoda,
                       stroka, znakov_v_pechati)
from l9_razdely_a import NAZV, dopusk, imya_pokazatelya, kak_schitaetsya
from l9_stavka import punkt_stavka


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


def _itog_resheniya(r):
    """Конец пункта о «сделок в год»: решение владельца из строки l6_svod («расчётное принято владельцем 04.12.2026; …» →
    «Решение владельца 04.12.2026: расчётное принято; …») или, если решения нет, «Предложение — раздел 3.»."""
    tekst = r.get("resheno_vladelcem", "")
    m = re.search(r"\d\d\.\d\d\.\d{4}", tekst)
    if not m:
        return "Предложение — раздел 3."
    return ochistit(f"Решение владельца {m[0]}: {tekst.replace(' владельцем ' + m[0], '')} (раздел 3).")  # даты в отчёте — словами


def _popadayut(dannye, r):
    """Определения «сделок в год» (все строки l6_opredeleniya) для стратегии строки r: (значение, число в допуске, ближайшее)."""
    op = [x for x in dannye["l6_opredeleniya"] if x["pokazatel"] == r["pokazatel"]]
    lo, hi = float(r["dopusk_min"]), float(r["dopusk_max"])
    zn = [(float(x[r["strategiya"]]), x) for x in op]
    return op, [x for v, x in zn if lo <= v <= hi], min(zn, key=lambda t: max(lo - t[0], t[0] - hi, 0))


def punkt_dopusk(dannye):
    rows = [r for r in dannye["l6_svod"] if r["period"] == "P1"]
    v = sum(r["v_predelah_5pct"] == "да" for r in rows)
    v2 = sum(r["v_predelah_5pct_ryad_dissertacii"] == "да" for r in rows)
    vne = vne_dopuska(dannye)
    t = (f"**Воспроизведение.** За период печати ({period_iz_svoda(dannye, 'P1')}) в пределах ±5 % от напечатанного {v} из "
         f"{len(rows)} показателей (Шарп — по ключевой ставке; при ряде ставки диссертации — {v2} из {len(rows)}). ")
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
        return t + " Попасть в допуск можно только подбором определения под ответ; этого не делали. " + _itog_resheniya(r)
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


def _dva(dannye, v, s, pole, p="P1"):
    """«X (Y)»: Шарп при основном ряду ставки и в скобках при ряде диссертации (поле `<pole>_ryad_dissertacii` l7_svod)."""
    return f"{fmt(_sh(dannye, v, s, p, pole), 3)} ({fmt(_sh(dannye, v, s, p, pole + '_ryad_dissertacii'), 3)})"


def punkt_otbor(dannye):
    g = gody_perioda(dannye, "P1")
    nap = {s: svod(dannye, "P1", s, "sharpe_skhema_pechati")["napechatano"] for s in ("S5", "S6")}
    return (f"**Отбор параметров.** В коде диссертации параметры года выбираются на окне данных, которое включает сам этот "
            f"год, при комиссии отбора {komissiya('COMM_ISHODNAYA')} % (результат оценивается при {komissiya('COMM', 'l2_yadro.py')} %). "
            f"Если выбирать параметры года только по данным до этого года, Шарп за {g} (ключевая ставка; в скобках — ряд ставки диссертации): "
            f"S5 — {_dva(dannye, 'V1', 'S5', 'sharpe_pechat')} по схеме печати и {_dva(dannye, 'V1', 'S5', 'sharpe_ew')} при равных весах; "
            f"S6 — {_dva(dannye, 'V1', 'S6', 'sharpe_ew')}. "
            f"Против напечатанных {fmt_kak_est(nap['S5'])} и {fmt_kak_est(nap['S6'])}. Что из этого писать в диссертации — "
            "решение владельца.")


def punkt_komissiya(dannye):
    return (f"**Отбор при комиссии {komissiya('COMM_SNIZHENNAYA')} % (окно как в диссертации).** Шарп при равных весах (ключевая ставка; "
            f"в скобках — ряд диссертации): S5 {_dva(dannye, 'V2', 'S5', 'sharpe_ew')}, S6 {_dva(dannye, 'V2', 'S6', 'sharpe_ew')}; сделок в год "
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
    t = (f"**Веса S5.** Напечатанный Шарп S5 ({fmt_kak_est(s5['napechatano'])}; воспроизведено {fmt(s5['vosproizvedeno'], 3)} при ключевой "
         f"ставке и {fmt(s5['vosproizvedeno_ryad_dissertacii'], 3)} при ряде ставки диссертации) "
         "получен по схеме весов, обратных волатильности бумаги на обучающем окне")
    nul = nulevye_gody(dannye)
    if nul:
        t += ": " + ", ".join(f"в {g} году из {b} бумаг с весом не торгует ни одна (Шарп года {fmt(sh, 3)} по построению)"
                              for g, b, sh in nul)
    return t + f". При равных весах по всем {n} бумагам Шарп S5 — {_dva(dannye, 'V0', 'S5', 'sharpe_ew')} (в скобках — ряд диссертации)."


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
