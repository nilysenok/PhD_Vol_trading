"""M5: разделы 7 («Лучший вариант по 17 тикерам»), 8 («Проверка на годах до теста») и 9 («Второй период и хвост; устойчивость»)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_param as PM  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_stolbcy as ST  # noqa: E402
import m_otchet_vyvody as V  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

MAKS_STROK = 80


def _parametry_bumagi(ctx, s, krug, nomer):
    """{бумага: строки m_luchshij_parametry.csv} для варианта; нет файла или строк — None."""
    rows = ctx.csv("m_luchshij_parametry.csv")
    if rows is None:
        return None
    z = [r for r in rows if r["strategiya"] == s and int(r["krug"]) == krug and int(r["nomer"]) == nomer]
    res = {}
    for r in z:
        res.setdefault(r["ticker"], []).append(r)
    return res or None


def _yacheyka_parametrov(parametry, tiker):
    """Текст ячейки «параметры первой конфигурации ансамбля» для бумаги (по `m_luchshij_parametry.csv`)."""
    if parametry is None:
        return f"{ESHCHE}: нет строк в `tables/m_luchshij_parametry.csv`"
    if tiker not in parametry:
        return f"{ESHCHE}: бумаги нет в `tables/m_luchshij_parametry.csv`"
    tekst, ostalo = PM.parametry_po_datam(parametry[tiker])
    ost = sorted(ostalo - {0})
    if ost:
        chislo = str(ost[0]) if len(ost) == 1 else f"от {ost[0]} до {ost[-1]}"
        tekst += f" В ансамбле ещё конфигураций: {chislo} (полный состав — `tables/m_luchshij_parametry.csv`)."
    return tekst


def _tablica_varianta(ctx, zagolovok, v, rows):
    """Подзаголовок + таблица по 17 тикерам для одного варианта (строки `m_luchshij_po_tikeram.csv` с тем же кругом, номером и
    стратегией; одна строка на бумагу — последняя)."""
    t = [f"**{zagolovok}**", ""]
    z = {}
    for r in rows:
        if r["strategiya"] == v["strategiya"] and int(r["krug"]) == v["krug"] and int(r["nomer"]) == v["nomer"]:
            z[r["ticker"]] = r
    if not z:
        return t + [f"{ESHCHE}: в `tables/m_luchshij_po_tikeram.csv` нет строк варианта ({F.metka(v)}); таблица дополняется "
                    "вместе с кругом.", ""]
    parametry = _parametry_bumagi(ctx, v["strategiya"], v["krug"], v["nomer"])
    st = [[tk, F.fmt(r["sharpe_torgovyj"], 3), F.fmt(r["dohodnost_pct"], 2), F.fmt(r["ekspoziciya_pct"], 2),
           F.fmt(r["vhodov_za_period"], 0), F.fmt(r["dnej_v_pozicii"], 0), _yacheyka_parametrov(parametry, tk)]
          for tk, r in sorted(z.items())]
    return t + F.tablica(["бумага", "торговый Шарп", "доходность, %", "экспозиция, %", "входов", "дней в позиции",
                          "параметры первой по рангу конфигурации ансамбля на каждую дату переотбора"], st)


def razdel7(ctx):
    t = ["## 7. Лучший вариант по 17 тикерам", ""]
    rows = ctx.csv("m_luchshij_po_tikeram.csv")
    if rows is None:
        return t + [f"Таблицы `tables/m_luchshij_po_tikeram.csv` нет: {ESHCHE}.", ""]
    vs = C.varianty(ctx)
    p = P.para(vs)
    vyb = P.vybor_po_validacii(ctx)
    t += ["Четыре таблицы: по две на стратегию — лучший по мере (выбран по самому тестовому периоду, подгонка) и выбранный по "
          "2018–2021 (без взгляда на тест). Пустые варианты (ни одного входа) лучшими не показываются (Д-010). Торговый Шарп "
          "бумаги — без вычета ставки; доходность — в процентах годовых. Параметры — первая по рангу конфигурация ансамбля на "
          "каждую дату переотбора словами по легенде `OTCHET_A.md`; одинаковые подряд даты слиты («с даты по дату»); сколько ещё "
          "конфигураций в ансамбле — в той же ячейке; полный состав — в файле `tables/m_luchshij_parametry.csv`.", ""]
    for rol, kak in (("лучший по мере", p), ("выбран по 2018–2021", vyb)):
        for s in C.STRATEGII:
            v = kak[s] if kak else None
            if v is None:
                t += [f"**{s}, {rol}**: {ESHCHE if rol != 'лучший по мере' else 'нет честного непустого варианта'}.", ""]
                continue
            t += _tablica_varianta(ctx, f"{s}, {rol} ({F.metka(v)})", v, rows)
    return t


def _stroka_vybora(v, vs):
    return [v["strategiya"], F.metka(v), F.opisanie(v), F.fmt(v["val_sharpe"], 3), F.fmt(v["val_vhodov"], 0)] + \
        F.stroki_pokazatelej(v) + [F.pct(v["mera"]), F.da(P.uluchshil_bazu(vs, v))]


def _sverka_fajla(ctx, vyb):
    """Сверка с tables/m_vybor_po_validacii.csv (если есть): выбранные там номера равны пересчитанным здесь."""
    rows = ctx.csv("m_vybor_po_validacii.csv")
    if rows is None:
        return f"Файла `tables/m_vybor_po_validacii.csv` ещё нет: сверка выбора {ESHCHE}."
    if not rows or not {"strategiya", "krug", "nomer"} <= set(rows[0]):
        return "Файл `tables/m_vybor_po_validacii.csv` есть, но без столбцов «strategiya, krug, nomer»: сверка выбора не выполнена."
    fajl = {r["strategiya"]: (int(r["krug"]), int(r["nomer"])) for r in rows if r["strategiya"] in C.STRATEGII}
    sobr = {s: (vyb[s]["krug"], vyb[s]["nomer"]) for s in C.STRATEGII if vyb[s]}
    if fajl == sobr:
        return "Выбор в `tables/m_vybor_po_validacii.csv` совпал с пересчётом по `m_validaciya.csv`."
    return f"РАСХОЖДЕНИЕ: в `tables/m_vybor_po_validacii.csv` выбраны {fajl}, пересчёт даёт {sobr}."


def razdel8(ctx):
    t = ["## 8. Проверка на годах до теста (2018–2021)", ""]
    vs = C.varianty(ctx)
    vyb = P.vybor_po_validacii(ctx)
    if vyb is None:
        return t + [f"Таблицы `tables/m_validaciya.csv` нет: {ESHCHE} (Д-010, уточнение 4).", ""]
    t += ["Каждый вариант считается тем же способом на 2018–2021: переотбор с 1 января 2018, оценка 2018–2021, данные после 2021 года "
          "в этом режиме недоступны. Это проверка, а не новая попытка на тестовом периоде. Вариант, выбранный здесь, выбран без "
          f"взгляда на 2022–2025: наибольший Шарп 2018–2021 среди имеющих там не менее {P.MIN_VHODOV_VAL} входов "
          "(в среднем один на бумагу). Его результат на 2022–2025 — оценка ближе к честной, но не чистая (оговорки ниже); лучший "
          "по мере выбран по самому тестовому периоду и является подгонкой.", ""]
    if not all(vyb[s] for s in C.STRATEGII):
        net = [s for s in C.STRATEGII if not vyb[s]]
        return t + [f"У стратегий {', '.join(net)} нет ни одного варианта с {P.MIN_VHODOV_VAL} и более входами за 2018–2021: "
                    "вариант по проверке не выбран.", ""]
    t += F.tablica(["стратегия", "вариант", "чем отличается", "Шарп 2018–2021", "входов 2018–2021"] + F.zagolovok_pokazatelej()
                   + ["мера на 2022–2025", "улучшил базу"], [_stroka_vybora(vyb[s], vs) for s in C.STRATEGII])
    t += [f"Пара из выбранных по 2018–2021: мера {F.pct(vyb['mera'])}, "
          f"{P.tekst_planki(vyb['planka'], vyb['S5'], vyb['S6'])}.", ""]
    t += V.ogovorka_vybora(ctx, vs, vyb) + [_sverka_fajla(ctx, vyb), ""]
    return t


def _tablica_fajla(ctx, imya):
    rows = ctx.csv(imya)
    if rows is None:
        return None
    if not rows:
        return [f"Таблица `tables/{imya}` пуста.", ""]
    imena = [k for k in rows[0] if k not in ST.SKRYTYE]
    st = [[_yacheyka(ST.znachenie(k, r[k])) for k in imena] for r in rows[:MAKS_STROK]]
    t = [f"`tables/{imya}`:", ""] + F.tablica([ST.zagolovok(k) for k in imena], st)
    return t + ([f"Показаны первые {MAKS_STROK} строк из {len(rows)}; остальное — в файле.", ""] if len(rows) > MAKS_STROK else [])


def _yacheyka(x):
    """Число с точкой — три знака; остальное как есть (столбцы этих таблиц задаёт другой лист)."""
    try:
        float(x)
    except (TypeError, ValueError):
        return str(x)
    return F.fmt(x, 3) if "." in str(x) else str(x)


PODRAZDELY_9 = [
    ("Второй период: 2022 — 03.02.2026", ["m_period2.csv"]),
    ("Хвост: 05.01–03.02.2026 (27 сессий): только смотреть, по нему ничего не выбиралось", ["m_hvost.csv"]),
    ("Устойчивость: Шарп по годам 2022–2025", ["m_ustojch_gody.csv"]),
    ("Устойчивость: без каждой бумаги по очереди", ["m_ustojch_bez_bumagi.csv"]),
    ("Устойчивость: сдвиг параметров на один шаг сетки", ["m_ustojch_sdvig.csv"]),
    ("Устойчивость: бутстрап по дням", ["m_ustojch_butstrap.csv"]),
    ("Устойчивость: исполнение сигнала дня d по закрытию дня d+1", ["m_ustojch_ispolnenie.csv"]),
]


def razdel9(ctx):
    """Пункты 4 и 5 блока владельца. Нет таблицы — «ещё не посчитано»; таблицы устойчивости с другими именами (неизвестные
    листу файлы `m_ustojch_*.csv`) выводятся отдельным подразделом, а не теряются."""
    t = ["## 9. Второй период, хвост и устойчивость", ""]
    izvestnye = {f for _, fajly in PODRAZDELY_9 for f in fajly}
    for imya, fajly in PODRAZDELY_9:
        t += [f"### {imya}", ""]
        chasti = [x for x in (_tablica_fajla(ctx, f) for f in fajly) if x is not None]
        t += [y for x in chasti for y in x] if chasti else [f"{ESHCHE}.", ""]
    drugie = [f for f in ctx.spisok_tablic("m_ustojch_*.csv") if f not in izvestnye]
    if drugie:
        t += ["### Устойчивость: другие таблицы", ""]
        t += [y for f in drugie for y in (_tablica_fajla(ctx, f) or [])]
    return t
