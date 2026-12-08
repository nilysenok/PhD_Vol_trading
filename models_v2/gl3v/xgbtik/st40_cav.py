"""Лист ИТ-Л4: раздел 6 описания итоговой модели — честные оговорки без смягчения. Все числа — из csv и меты ячеек (`st40_src`, `st40_res.load`); текст не содержит чисел, вписанных руками."""
from __future__ import annotations

from .consts import HORIZONS, NS
from .st40_src import attempts, num, targets
from .st40_tabl import g, pv, ru, sg
from .st44_vyh import lone_note, work_txt, years_txt as vy_years
from . import tabl_gp

P05 = 0.05
WINS = (("full", "full А"), ("bez2022", "без 2022"), ("2019", "2019"))


def hh(hs: list) -> str:
    return ", ".join(f"h{h}" for h in hs) if hs else "ни на одном горизонте"


def trees(C: dict, R) -> str:
    L, goals = C["L"], C["goals"]
    full = {h: (num(L["vu"][(h, "опора", "full")]["m17"]), num(L["vu"][(h, "версия", "full")]["m17"])) for h in HORIZONS}
    better = [h for h in HORIZONS if full[h][1] < full[h][0]]
    nums = " / ".join(ru(full[h][0], 4) for h in HORIZONS), " / ".join(ru(full[h][1], 4) for h in HORIZONS), " / ".join(sg((full[h][1] / full[h][0] - 1) * 100) for h in HORIZONS)
    fail = [h for h in HORIZONS if num(L["vu"][(h, "опора", "2019")]["m17"]) > goals[("test2019", h)]]
    ftxt = "; ".join(f"h{h}: {ru(num(L['vu'][(h, 'опора', '2019')]['m17']), 4)} при цели {ru(goals[('test2019', h)], 3)}" for h in fail)
    verdict = "На full (чтение А) деревья не улучшают опору ни на одном горизонте" if not better else f"На full (чтение А) деревья улучшают опору только на горизонтах {hh(better)}"
    return (f"**Основную точность даёт опора, а не деревья.** {verdict}. M17 опоры без деревьев (в той же форме прогноза, что у версии) — {nums[0]}, версии — {nums[1]} (h1 / h5 / h22; "
            f"разность версии к опоре, %: {nums[2]}). Деревья нужны для теста 2019: без них цель теста 2019 не берётся на горизонтах {hh(fail)} ({ftxt}); на остальных берётся и без деревьев. "
            "Это значит, что преимущество версии над HAR-J K14 на full даёт опора (логарифмическая связь, собственные регрессоры, общие наклоны), а не деревья.")


def pairs(C: dict, R) -> str:
    n = attempts(C["src"])
    return (f"**Выбор среди {n} открытых пар.** Версия выбрана среди многих пар (ступень, форма), открытых на full и тесте 2019 (круги 1–11, `POPYTKI.csv`); правило допуска записано до счёта (факт full и теста 2019 не выше целей {R('k11_rule')}), но число пар велико: "
            f"числа full и теста 2019 — потолок, а не оценка будущей точности {R('k11_many')}. Тест 2019 — один год.")


def margins(C: dict, R) -> str:
    t = targets(C["src"])
    thin = [x for x in t if x[4] < 2.0]
    h1 = next(x for x in t if x[0] == "h1 тест 2019")
    others = "; ".join(f"{x[0]} — {ru(x[4], 2)} %" for x in thin if x[0] != h1[0])
    return (f"**Тонкие запасы по целям.** Запас по тесту 2019 на h1 — {ru(h1[4], 2)} % цели: факт {ru(h1[3], 6)} при цели {ru(h1[2], 3)}, то есть цель взята почти вплотную. "
            + (f"Тоньше 2 % также: {others}." if others else "Других запасов тоньше 2 % нет."))


def years_txt(C: dict, R) -> str:
    L = C["L"]
    worse = {h: [(y, num(r["versiya_k14_pct"])) for (hh_, y), r in sorted(L["go"].items()) if hh_ == h and num(r["versiya_k14_pct"]) > 0] for h in HORIZONS}
    wtxt = "; ".join(f"h{h}: " + (", ".join(f"{y} ({sg(p)} %)" for y, p in worse[h]) or "нет") for h in HORIZONS)
    y22 = {h: num(L["go"][(h, 2022)]["versiya_k14_pct"]) for h in HORIZONS}
    fa, bz = [num(L["sr"][(h, "full")]["razn_pct"]) for h in HORIZONS], [num(L["sr"][(h, "bez2022")]["razn_pct"]) for h in HORIZONS]
    return (f"**Версия хуже K14 в отдельные годы.** Годы, в которых M17 версии выше, чем у K14 (разность, %): {wtxt}. Выигрыш на full держится на 2022 годе: разность в 2022 году — "
            f"{' / '.join(sg(y22[h]) for h in HORIZONS)} % (h1 / h5 / h22); без 2022 разность на full — {' / '.join(sg(x) for x in bz)} % против {' / '.join(sg(x) for x in fa)} % с 2022 {R('v_years')}.")


def late(C: dict, R) -> str:
    return ("**Правила круга 11 придуманы после просмотра full.** Ограничение скачков обучающим максимумом, запрет поправки деревьев на выходных, набор долей поправки и общие наклоны опоры введены уже после просмотра "
            f"результатов full круга 10; числа круга 11 — потолок вдвойне {R('k11_late')}. Каждое из правил использует только данные, известные на дату прогноза, но выбор правил подогнан под просмотренный full.")


def pvals(C: dict, R) -> str:
    L, out = C["L"], []
    for h in HORIZONS:
        cells = []
        for o, lab in WINS:
            r = L["sr"][(h, o)]
            raw = [(n, num(r[k])) for n, k in (("p_NW", "p_nw"), ("p_пр", "p_proekt")) if num(r[k]) >= P05]
            holm = [(n + " Холм", num(r[k + "_holm"])) for n, k in (("p_NW", "p_nw"), ("p_пр", "p_proekt")) if num(r[k]) < P05 <= num(r[k + "_holm"])]
            if raw or holm:
                cells.append(f"{lab}: " + ", ".join(f"{n} {pv(v)}" for n, v in raw + holm))
        out.append(f"h{h} — " + ("; ".join(cells) if cells else "все p < 0,05"))
    h22 = [num(L["sr"][(22, o)][k]) for o, _ in WINS for k in ("p_nw", "p_proekt")]
    sure = "не подтверждено ни в одном окне и ни одним из двух тестов" if min(h22) >= P05 else "подтверждено не везде"
    return (f"**Превосходство над K14 на уровне 5 % подтверждено не везде.** На h22 превосходство над K14 на уровне 5 % {sure} (наименьшее p на h22 — {pv(min(h22))}). Значения p ≥ 0,05 по горизонтам и окнам: "
            f"без поправки, а у тех p, что были ниже 0,05, — после поправки Холма по трём горизонтам (окно: тест и значение): {'; '.join(out)}. Двусторонние p вычислены по d_t, с поправкой на автокорреляцию, но выбор версии среди многих пар их не учитывает.")


def departures(C: dict, R) -> str:
    return ("**Отступления опоры от HAR-J K14.** Логарифмическая связь вместо степени у цели и RV (У12) и общие для бумаг наклоны (У14) — отступления от HAR-J K14; исполнитель принял их по умолчанию "
            f"{R('u12')}{R('u14')}, а решением владельца 08.12.2026 (блок X-032) они приняты вместе с регрессорами прежней опоры (У1): умолчания У12, У14 и У1 — решение владельца, правила У13 владелец оставил как есть {R('x032')}. "
            "Опора в этом смысле не равна HAR-J K14 (раздел 2).")


def hyper_txt(C: dict, R) -> str:
    hy = C["hy"]
    n, c = len(hy), tabl_gp.corner()
    cn = sum(all(x["params"][k] == v for k, v in c.items()) for x in hy)
    nm = sum(x["params"]["n_estimators"] == NS[0] for x in hy)
    return (f"**Гиперпараметры не настраивались по якорям.** Точка сетки задана заранее; на валидации выбиралось лишь число деревьев, и оно равно {NS[0]} в {nm} из {n} пар; в {cn} из {n} пар остальные параметры стоят в углу диапазонов "
            "в сторону сильной регуляризации. Попадание «внутри диапазонов таблицы 2.6» — свойство этой точки (раздел 3.3).")


def tickers(C: dict, R) -> str:
    parts = []
    for h in HORIZONS:
        w = [r["bumaga"] for r in C["L"]["tk"][h] if num(r["full_pct"]) > 0]
        parts.append(f"h{h} — " + (", ".join(w) if w else "нет"))
    return f"**По бумагам.** По собственному M17 бумаги на full версия хуже K14 у: {'; '.join(parts)} (`TIKERY.csv`). Версия лучше K14 не у всех бумаг."


def weekend(C: dict, R) -> str:
    vy = C["L"]["vy"]
    return (f"**Запрет поправки на выходных задел и рабочие субботы.** Строки прогноза в субботу или воскресенье (число из числа строк года на горизонт; одинаково на h1, h5, h22): {vy_years(vy)}. "
            f"В годах до 2025 это рабочие субботы по календарю торгов ({work_txt(vy)}); с 2025 года — торги выходного дня. Правило исполнено по тексту карточки {R('x030')}; даты — в разделе 3.4 и приложении.{lone_note(vy)} "
            "Это механизм, а не доказанная польза.")


def unchecked(C: dict, R) -> str:
    return ("**Что не проверено.** (1) Определения самих признаков (RV по сессиям, `jump`, полудисперсии) и фраза о вечерней сессии — слова блока владельца, в коде расчёта панели не проверялись. "
            f"(2) Независимая проверка своим кодом не пересчитывала выбор 12 признаков по total_gain, точку и число деревьев (читались из файлов ячеек), а определения компонент опоры взяла из текстов пакета, "
            f"поэтому ошибка в самом определении не была бы ею поймана {R('v_limits')}. (3) Смысл поправки s²/2 в коде не объяснён; описана формула.")


def sec6(C: dict, R) -> str:
    items = [trees, pairs, margins, years_txt, late, pvals, departures, hyper_txt, tickers, weekend, unchecked]
    return "## 6. Честные оговорки\n\nНиже — без смягчения; числа взяты из тех же файлов, что таблицы раздела 5.\n\n" + "\n\n".join("- " + f(C, R) for f in items)
