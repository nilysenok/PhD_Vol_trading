"""Тексты листа В21-ITOG: раздел 15 `ITOG.md` («Устойчивость h22») и примечание к таблице владельца (раздел 11). Все числа берутся из расчёта `ustoj.compute`."""
from __future__ import annotations

from . import calc, itogovye as it


LABEL = {"H22-11.ENS.K": "без сигнала", "H22-18.ENSK1.K": "с дивидендным сигналом"}


def pct(x: float, n: int = 2) -> str:
    return f"{x:+.{n}f}".replace(".", ",")


def six(x: float) -> str:
    return it.pc(x, 6)


def level_table(pairs: list) -> str:
    rows = []
    for p in pairs:
        rows.append([f"`{p['cand']}`", "устойчивая оценка (среднее по 16 наборам без 2 % дат), справочно", six(p["m17_stable"])] + [six(p["stab"][y]) for y in calc.YEARS])
        rows.append([f"`{p['kid']}`", "итоговая версия (одна реализация)", six(p["m17_k"])] + [six(p["k"][y]) for y in calc.YEARS])
    return it.table(["версия", "что это", "М17 full"] + [str(y) for y in calc.YEARS], rows)


def diff_table(pairs: list) -> str:
    rows = []
    for p in pairs:
        d = [p["stab"][y] - p["k"][y] for y in calc.YEARS] + [p["m17_stable"] - p["m17_k"]]
        r = [p["stab"][y] / p["k"][y] - 1 for y in calc.YEARS] + [p["m17_stable"] / p["m17_k"] - 1]
        rows.append([f"`{p['cand']}` − `{p['kid']}`", "М17 года, разность"] + [pct(x, 6) for x in d])
        rows.append(["", "то же, % к `.K`"] + [pct(100 * x) for x in r])
    return it.table(["пара", "величина"] + [str(y) for y in calc.YEARS] + ["М17 full"], rows)


def contrib_table(pairs: list) -> str:
    rows = []
    for p in pairs:
        tot = p["m17_stable"] - p["m17_k"]
        rows.append([f"`{p['cand']}` − `{p['kid']}`", "вклад года в разность М17"] + [pct(p["contrib"][y], 6) for y in calc.YEARS] + [pct(sum(p["contrib"].values()), 6)])
        rows.append(["", "доля разности, %"] + [pct(100 * p["contrib"][y] / tot) for y in calc.YEARS] + [pct(100 * sum(p["contrib"].values()) / tot)])
    return it.table(["пара", "величина"] + [str(y) for y in calc.YEARS] + ["сумма = М17 full"], rows)


def biggest(pairs: list) -> str:
    out = []
    for p in pairs:
        tot = p["m17_stable"] - p["m17_k"]
        top = sorted(calc.YEARS, key=lambda v: -abs(p["contrib"][v]))[:3]
        out.append(f"`{p['cand']}` − `{p['kid']}`: " + ", ".join(f"{y} год {pct(100 * p['contrib'][y] / tot)} %" for y in top))
    return "; ".join(out)


def openings_text(ops: list) -> str:
    n = {h: sum(1 for o in ops if o[2] == h) for h in (1, 5, 22)}
    rows = [[f"№ {o[0]}", f"`{o[1]}`", f"h{o[2]}", o[3], o[4], six(o[5]), it.pc(o[6])] for o in ops]
    head = (f"Открытий full за сессию — **{len(ops)}** (h1 — {n[1]}, h5 — {n[5]}, h22 — {n[22]}); список — `docs/plany/lgbm/VOROTA.csv` (строки «разрешено»), результаты — `vorota/*/VOROTA_REZULTAT.csv`. "
            "Каждая строка — одно открытие версии, не выбор между версиями.")
    return head + "\n\n" + it.table(["открытие", "версия", "h", "дата разрешения", "ворота", "М17 full", "цель М17 full"], rows)


def caveat(pairs: list) -> str:
    return "\n".join([
        "- Действующие версии (`H22-11.ENS.K`, `H22-18.ENSK1.K`) — **одна реализация** обучения: один набор обучающих строк на каждом шаге. Справочные `H22-60.BAG` и `H22-60.BAGK1` — **среднее по 16 наборам** "
        "без 2 % дат обучения (по три зерна на набор): оценка «типичной» реализации той же конструкции.",
        "- Схема «без 2 % дат» **сама ухудшает модель** (проверка `docs/plany/lgbm/proverka/BAG/VERIFY_BAG.md`, п. 6: доли 0,25 / 1 / 2 / 5 % дат; чем больше доля, тем чаще модель «плохая»; те же 2 % случайных строк дают то же). "
        "Поэтому число BAG и BAGK1 **консервативное**: типичный уровень рецепта лучше (ниже), чем в таблице; насколько — этим листом не измерялось.",
        "- Ворота № 9 (`H22-60.BAG`) и № 10 (`H22-60.BAGK1`) **не пройдены**: М17 full выше цели; итоговые версии не меняются (`H1-5.OBA`, `H5-7.SREZ`, `H22-11.ENS.K`, `H22-18.ENSK1.K`).",
        "- Версии по full между собой **не отбираются**: разность «устойчивая оценка − одна реализация» не выбирает версию, а показывает, как далеко число одной реализации от среднего по наборам и в каких годах; причины по годам этим листом не разбирались. "
        f"Три наибольших вклада по модулю, в долях разности М17 full — {biggest(pairs)}. Одиночные реализации b на full не строились и не читались.",
        "- Знак: разность = устойчивая оценка − `.K`; плюс — устойчивая оценка хуже (QLIKE выше). Вклад года: М17 = среднее по 17 бумагам от среднего потерь бумаги за все годы, поэтому вклады годов "
        "(строки года, делённые на число строк бумаги за весь период) складываются в разность М17 без остатка; доля — вклад к разности."])


def section(ust: dict) -> str:
    pairs, ops = ust["pairs"], ust["openings"]
    return "\n\n".join([
        "## 15. Устойчивость h22: справочные строки BAG и BAGK1 (итоговые версии не меняются)\n\n"
        "Статус: разработка, вывод из рядов, уже открытых воротами № 9 и № 10 (`data/regen/gl3v_lgbm/h22bag/vorota/`, sha и годы сверены с `VOROTA_REZULTAT.csv`); обучений нет, новых открытий нет; "
        "строки с датой ≥ 2026-03-02 не читались (предикат при чтении). QLIKE шкалы О, М17 года — среднее по 17 бумагам. Таблицы — `ITOG_USTOJ.csv`, сверка — `ITOG_USTOJ_SVERKA.csv`.",
        "### 15.1. М17 full и по годам 2017–2025\n\n" + level_table(pairs),
        "### 15.2. Разности по годам\n\n" + diff_table(pairs),
        "### 15.3. Вклад каждого года в разность М17 full\n\n" + contrib_table(pairs),
        "### 15.4. Открытия full\n\n" + openings_text(ops),
        "### 15.5. Оговорка\n\n" + caveat(pairs)])


def note11(ust: dict) -> str:
    """Примечание к строкам h22 таблицы владельца: «Сейчас» не меняется, устойчивая оценка — рядом."""
    parts = []
    for p in ust["pairs"]:
        goal = p["res"]["goal"]
        up = f"{100 * (p['m17_stable'] / p['m17_k'] - 1):.2f}".replace(".", ",")
        parts.append(f"{LABEL[p['kid']]} (`{p['kid']}`): «Сейчас» {six(p['m17_k'])}; устойчивая оценка `{p['cand']}` {six(p['m17_stable'])} "
                     f"({pct(it.to_goal_pct(p['m17_stable'], goal))} % к цели {it.pc(goal)}), на {up} % выше «Сейчас»")
    return ("**Примечание к строкам h22.** Столбец «Сейчас» — итоговая версия (одна реализация обучения), он не меняется. Устойчивая оценка той же конструкции — среднее по 16 наборам без 2 % дат: "
            + "; ".join(parts) + ". Схема «без 2 % дат» сама ухудшает модель, поэтому устойчивая оценка консервативная; ворота № 9 и № 10 по ней не пройдены, итоговые версии не меняются. Подробно — раздел 15.")
