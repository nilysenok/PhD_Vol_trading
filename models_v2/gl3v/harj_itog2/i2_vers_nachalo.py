"""HARJ-ITOG2: начало `ITOG.md` пакета версии — первая строка (роль версии) и оговорки полностью (блок 8, К7б п. 1–2). Все числа берутся из таблиц сборки `tabs`, из файлов базовой (`ITOG2/PERIOD_*.csv`), из таблицы теста Дибольда — Мариано
(`i2_dm`) и из файлов `CENTR/` (`i2_vers_info`, только чтение); руками не вписываются. Версия `K11.Jl15` (копия базовой) начала не имеет; неизвестная версия — общая пометка «не базовая» без сведений об отборе."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import i2_dm as DM, i2_spec as S, i2_vers_info as VI

H = S.HORIZONS
A, B26, GOD = "чтение А, до 2025", "чтение А, до 03.02.2026", "среднее по годам (9 лет)"
CENTR_REL = "docs/plany/harj/CENTR"


def base_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name, comment="#")


def f4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def sg(x: float, n: int = 2) -> str:
    return f"{x:+.{n}f}".replace(".", ",").replace("-", "−")


def plank(v) -> str:
    return "планки нет" if str(v) == "нет" else f"планка {v}"


def first_line(vid: str, tabs: dict) -> str:
    """Первая строка пакета: кто эта версия, D — потолок; сведения об отборе — из `CENTR/`, если файлы есть."""
    role, d = VI.role(vid), tabs["PERIOD_D.csv"].set_index("чтение_период")
    c, nb = VI.counters(), VI.neighbours_of(vid)
    base = "базовая HAR-J — K11.Jl15 до решения владельца"
    if role == "кандидат":
        tail = f" отбор шёл по этим же шести числам ({c['cells_selection']} клеток кругов 12–14, просмотров full нарастающим итогом {c['full_14']} после круга 14)." if c else ""
        return f"Кандидат, не базовая: {base}; D кандидата ({VI.pc(d.loc[A, 'D_%'])} %) — потолок:{tail}"
    if role == "вторая клетка":
        return (f"Вторая клетка {'без планки' if str(d.loc[A, 'планка']) == 'нет' else 'с планкой ' + str(d.loc[A, 'планка'])} — не кандидат по правилу и не базовая: {base}; найдена кругом 15 (соседи кандидата, без выбора); "
                f"соседи {VI.share(nb)}; D второй клетки ({VI.pc(d.loc[A, 'D_%'])} %) — потолок: клетка найдена по тем же шести числам.")
    return f"Версия `{vid}` — не базовая: {base}."


def d_item(vid: str, tabs: dict) -> str:
    d, bd = tabs["PERIOD_D.csv"].set_index("чтение_период"), base_csv("PERIOD_D.csv").set_index("чтение_период")
    one = lambda k: f"{VI.pc(d.loc[k, 'D_%'])} % ({plank(d.loc[k, 'планка'])})"  # noqa: E731
    return (f"D в периоде до 2025 — {one(A)}; до 03.02.2026 — {one(B26)}; по среднему девяти годовых — {VI.pc(d.loc[GOD, 'D_%'])} % (у базовой {VI.pc(bd.loc[A, 'D_%'])} %, {VI.pc(bd.loc[B26, 'D_%'])} % и {VI.pc(bd.loc[GOD, 'D_%'])} %); отбор шёл по чтению А до 2025.")


def filter_item(tabs: dict) -> str:
    f, b = tabs["PERIOD_FILTR.csv"], base_csv("PERIOD_FILTR.csv")
    sel = lambda d: d[(d["h"] == 1) & (d["период"] == "до 2025")].iloc[0]  # noqa: E731
    v, w = sel(f), sel(b)
    goal = f"{S.FULL_GOAL[1]:.3f}".replace(".", ",")
    return (f"Число full на h1 держится на заменах фильтра: с фильтром {f4(v['М17_с_фильтром'])}, без замен {f4(v['М17_без_замен_А'])} (+{100 * (v['М17_без_замен_А'] / S.FULL_GOAL[1] - 1):.0f} % к цели {goal}); "
            f"заменено строк h1: {int(v['замен'])} из {int(v['прогнозов'])} ({VI.pc(v['доля_замен_%'])} %). У базовой — {f4(w['М17_с_фильтром'])} с фильтром и {f4(w['М17_без_замен_А'])} без замен.")


def jan_item(tabs: dict) -> str:
    f, b = tabs["PERIOD_FILTR.csv"], base_csv("PERIOD_FILTR.csv")
    g = tabs["PERIOD_GODA.csv"]
    val = lambda d, h: float(d[(d["h"] == h) & (d["период"] == "янв–фев 2026")]["М17_с_фильтром"].iloc[0])  # noqa: E731
    nd = [int(g[(g["h"] == h) & (g["строка"] == "янв–фев 2026")]["дат"].iloc[0]) for h in H]
    rel = [100 * (val(f, h) / val(b, h) - 1) for h in H]
    same = all(x > 0 for x in rel) or all(x < 0 for x in rel)
    word = "выше (хуже) на" if all(x > 0 for x in rel) else "ниже (лучше) на" if all(x < 0 for x in rel) else "отличие от базовой (знак «+» — версия хуже):"
    delta = " / ".join((f"{abs(x):.1f}" if same else sg(x, 1)).replace(".", ",") for x in rel)
    return (f"Январь–февраль 2026 — единственные строки, которых не было в мере отбора ({nd[0]} / {nd[1]} / {nd[2]} дат прогноза на h1 / h5 / h22 — мало): QLIKE версии {' / '.join(f4(val(f, h)) for h in H)} против базовой "
            f"{' / '.join(f4(val(b, h)) for h in H)} — {word} {delta} %.")


def dm_item(dm: pd.DataFrame) -> str:
    full = dm[dm["окно"].str.startswith("full")]
    cell = lambda v, h, c: full[(full["вариант"] == v) & (full["h"] == h)][c].iloc[0]  # noqa: E731
    pv = lambda v: ", ".join(f"h{h}: {sg(cell(v, h, 'DM_HLN'))} (p {cell(v, h, 'p'):.3f})".replace(".", ",") if np.isfinite(cell(v, h, "p")) else f"h{h}: —" for h in H)
    yb = full[full["вариант"] == "проект"]
    yrs = " / ".join(f"{int(x)}" for x in yb["версия_лучше_в_годах"]) + f" из {int(yb['лет'].iloc[0])}"
    sig = [f"{v} h{h} — версия {'лучше' if cell(v, h, 'DM_HLN') > 0 else 'хуже'}" for v in DM.VARIANTS for h in H if np.isfinite(cell(v, h, "p")) and cell(v, h, "p") < DM.ALPHA]
    ans = ("На уровне 5 % различие значимо: " + "; ".join(sig)) if sig else "На уровне 5 % по потерям версия от базовой статистически не отличима ни на одном горизонте ни в одном варианте"
    return (f"Отличие от базовой по потерям — тест Дибольда — Мариано по файлам дневных потерь (full 2017–2025, чтение А; статистика с поправкой HLN, «+» — версия лучше базовой; p двусторонний; без поправки на множественность). "
            f"Вариант проекта (`stat/core.py`): {pv('проект')}. Вариант карточки окон (`OKNO/OKNO.md`, раздел 6): {pv('карточка')}. {ans}. Версия лучше базовой по М17 года в {yrs} годах (h1 / h5 / h22). Таблица — раздел «Отличие от базовой».")


def selection_item(vid: str) -> str:
    c, s = VI.counters(), VI.stupeni(VI.SECOND)
    if VI.role(vid) == "кандидат":
        x = (f"Среди {c['cells_selection']} клеток кругов отбора 12–14 клеток с D ≤ 1,5 % — {c['le_1_5']}; " if c.get("le_1_5") is not None else "") + "кандидат по правилу — наименьшая D (карточки кругов 12 и 14). "
        if s:
            x += (f"Сосед «плюс лаг 1» (вторая клетка, `docs/plany/harj/KANDIDAT2/`) имеет почти ту же D ({VI.pc(s['D_%'], 4)} %) при меньших отклонениях full ({' / '.join(sg(s[f'otkl_full_h{h}_%']) for h in H)} %).")
        return x
    if VI.role(vid) == "вторая клетка":
        return (f"Круг 15 не отбор (карточки кругов 15 и 16, раздел «Правило»): кандидат по правилу остаётся `{VI.CANDIDATE}`; эта клетка — справочная. Какая клетка идёт дальше — решает владелец.")
    return ""


def nachalo(vid: str, tabs: dict, dm: pd.DataFrame) -> str:
    """Первая строка и абзац «Оговорки» (пункты нумерованы); для копии базовой — пусто."""
    if VI.role(vid) == "базовая":
        return ""
    nb, bnb = VI.neighbours_of(vid), VI.neighbours_of(S.SEL_ID)
    items = [f"Шесть чисел версии — не оценка вне выборки: клетка найдена по близости к тем же целям, включая тест 2019; честной половины у этого числа нет, D — потолок.", d_item(vid, tabs)]
    if nb:
        items.append(f"Соседи (шесть чисел в пределах): {VI.share(nb)}" + (f"; у базовой — {VI.share(bnb)}" if bnb else "") + f" (`{CENTR_REL}/SOSEDI_*.md`).")
    items += [filter_item(tabs), jan_item(tabs), dm_item(dm)] + [x for x in [selection_item(vid)] if x]
    items += [f"Независимая проверка кругов 14–15 и кандидата — `{CENTR_REL}/PROVERKA_K14_K15.md`; сводка центрирования — `{CENTR_REL}/ITOG_CENTR.md`; период до 03.02.2026 — `{CENTR_REL}/PERIOD_B.md`.",
              "Отложенная выборка (с 02.03.2026) не открывалась; ряды января–февраля 2026 лежат в `ryady_2026/`."]
    text = "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))
    return f"{first_line(vid, tabs)}\n\n**Оговорки.**\n\n{text}\n\n"
