"""M5: разделы 7 («Лучший вариант по 17 тикерам»), 8 («Проверка на годах до теста») и 9 («Второй период и хвост; устойчивость»)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_param as PM  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

MAKS_STROK = 80


def razdel7(ctx):
    t = ["## 7. Лучший вариант по 17 тикерам", ""]
    rows = ctx.csv("m_luchshij_po_tikeram.csv")
    if rows is None:
        return t + [f"Таблицы `tables/m_luchshij_po_tikeram.csv` нет: {ESHCHE}.", ""]
    p = P.para(C.varianty(ctx))
    est_sostav = ctx.csv("m_luchshij_parametry.csv") is not None
    t += ["Торговый Шарп бумаги — без вычета ставки; доходность — в процентах годовых; параметры — первая (лучшая по отбору) "
          "конфигурация ансамбля по годам словами, как в легенде `OTCHET_A.md`.", ""]
    for s in C.STRATEGII:
        z = [r for r in rows if r["strategiya"] == s]
        if not z:
            t += [f"**{s}**: нет строк в таблице.", ""]
            continue
        metki = {(r["krug"], r["nomer"]) for r in z}
        zagl = ", ".join(f"круг {k}, № {C.nomer_str(n)}" for k, n in sorted(metki))
        t += [f"**{s}** ({zagl})", ""]
        if p and (str(p[s]["krug"]), str(p[s]["nomer"])) not in metki:
            t += [f"Внимание: лучший по мере вариант стратегии сейчас — {F.metka(p[s])}, таблица построена для другого варианта "
                  "(она обновляется отдельным листом вместе с кругом).", ""]
        st = [[r["ticker"], F.fmt(r["sharpe_torgovyj"], 3), F.fmt(r["dohodnost_pct"], 2), F.fmt(r["ekspoziciya_pct"], 2),
               F.fmt(r["vhodov_za_period"], 0), F.fmt(r["dnej_v_pozicii"], 0), PM.slovami(r["parametry_po_periodam"], est_sostav)]
              for r in z]
        t += F.tablica(["бумага", "торговый Шарп", "доходность, %", "экспозиция, %", "входов", "дней в позиции",
                        "параметры первой конфигурации ансамбля"], st)
    if est_sostav:
        t += ["Полный состав ансамблей (все конфигурации) — `tables/m_luchshij_parametry.csv`.", ""]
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
          "(в среднем один на бумагу). Его результат на 2022–2025 — честная оценка; лучший по мере выбран по самому "
          "тестовому периоду и является подгонкой.", ""]
    if not all(vyb[s] for s in C.STRATEGII):
        net = [s for s in C.STRATEGII if not vyb[s]]
        return t + [f"У стратегий {', '.join(net)} нет ни одного варианта с {P.MIN_VHODOV_VAL} и более входами за 2018–2021: "
                    "вариант по проверке не выбран.", ""]
    t += F.tablica(["стратегия", "вариант", "чем отличается", "Шарп 2018–2021", "входов 2018–2021"] + F.zagolovok_pokazatelej()
                   + ["мера на 2022–2025", "улучшил базу"], [_stroka_vybora(vyb[s], vs) for s in C.STRATEGII])
    t += [f"Пара из выбранных по 2018–2021: мера {F.pct(vyb['mera'])}, планка — {P.PODPIS[vyb['planka']]}.", "", _sverka_fajla(ctx, vyb), ""]
    return t


def _tablica_fajla(ctx, imya):
    rows = ctx.csv(imya)
    if rows is None:
        return None
    if not rows:
        return [f"Таблица `tables/{imya}` пуста.", ""]
    zag = list(rows[0])
    st = [[_yacheyka(x) for x in r.values()] for r in rows[:MAKS_STROK]]
    t = [f"`tables/{imya}`:", ""] + F.tablica(zag, st)
    return t + ([f"Показаны первые {MAKS_STROK} строк из {len(rows)}; остальное — в файле.", ""] if len(rows) > MAKS_STROK else [])


def _yacheyka(x):
    """Число с точкой — три знака; остальное как есть (столбцы этих таблиц задаёт другой лист)."""
    try:
        float(x)
    except (TypeError, ValueError):
        return str(x)
    return F.fmt(x, 3) if "." in str(x) else str(x)


def razdel9(ctx):
    t = ["## 9. Второй период, хвост и устойчивость", ""]
    ozh = "считается после остановки кругов (правило Д-008, п. 1: данные 2026 года в выборе не участвуют)."
    gruppy = [("Второй период (после 2025 года)", ["m_period2.csv"]), ("Хвост (только смотреть, ничего не выбирать)", ["m_hvost.csv"]),
              ("Устойчивость лучшего варианта", ctx.spisok_tablic("m_ustojch_*.csv"))]
    for imya, fajly in gruppy:
        t += [f"### {imya}", ""]
        chasti = [x for x in (_tablica_fajla(ctx, f) for f in fajly) if x is not None]
        t += [y for x in chasti for y in x] if chasti else [f"Сейчас — {ESHCHE}: {ozh}", ""]
    return t
