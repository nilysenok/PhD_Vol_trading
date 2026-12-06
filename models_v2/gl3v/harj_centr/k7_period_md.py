"""HARJ-CENTR: `CENTR/PERIOD_B.md` модулем (`--period-md`): период 2017 — 03.02.2026 для трёх версий рядом — базовая K14, K11.Jl15, вторая клетка (`k7_versii`). Числа читаются из csv и рядов, тексты не набираются руками;
таблицы — не шире 60 знаков (`ct_vyhody.table`). Буква «Б» — только чтение Б; столбцы — «баз.» (K14), «K11» (прежняя базовая), «2-я». Строки таблиц (`tables`) использует и `k7_itog` (сводка `ITOG_CENTR.md`)."""
from __future__ import annotations

import json

from . import ct_spec as S, ct_vyhody as VY, k7_legenda as LG, k7_versii as VS

FILE = "PERIOD_B.md"
H = S.HORIZONS


def num(x: float) -> str:
    return f"{x:.6f}"


def dnum(x: float) -> str:
    """D, %, три знака (пять, если три округлили бы число до границы планки: 1.99996, а не 2.000), точка как в остальных таблицах файла."""
    return LG.fd(x, 3).replace(",", ".")


def pct(x: float) -> str:
    return f"{x:+.2f}"


def _names() -> list:
    return [f"h{h} full" for h in H] + [f"h{h} т2019" for h in H]


def _goals() -> list:
    return [f"{S.FULL_GOAL[h]:.3f}" for h in H] + [f"{S.TEST_GOAL[h]:.3f}" for h in H]


def six(v: dict, reading: str) -> list:
    return [v[reading][h] for h in H] + [v["T"][h] for h in H]


def devs(v: dict, reading: str) -> list:
    d = VS.deviations(v, reading)
    return [d[("F", h)] for h in H] + [d[("T", h)] for h in H]


def tables(vs: list) -> dict:
    """{имя: строки таблицы} для трёх версий `vs` = [(подпись, данные)]: числа, отклонения в двух периодах и по среднему годовых, январь–февраль 2026, D и планки."""
    labs, tb = [a for a, _ in vs], {}
    tb["числа_B"] = VY.table(["число", "цель"] + labs, [[n, g] + [num(six(v, "B")[i]) for _, v in vs] for i, (n, g) in enumerate(zip(_names(), _goals()))])
    for key, name in (("A", "до 2025"), ("B", "до 03.02.2026")):
        tb[f"откл_{key}"] = VY.table(["число"] + labs, [[n] + [pct(devs(v, key)[i]) for _, v in vs] for i, n in enumerate(_names())])
    full = _names()[:3]
    tb["среднее_9"] = VY.table(["число", "цель"] + labs, [[n, g] + [num(v["G"][H[i]]) for _, v in vs] for i, (n, g) in enumerate(zip(full, _goals()))])
    tb["откл_G"] = VY.table(["число"] + labs, [[n] + [pct(devs(v, "G")[i]) for _, v in vs] for i, n in enumerate(full)])
    tb["янв_строки"] = VY.table(["h", "дат", "строк"] + [f"замен {a}" for a in labs], [[str(h), str(vs[0][1]["jf"][h][0]), str(vs[0][1]["jf"][h][1])] + [str(v["jf"][h][2]) for _, v in vs] for h in H])
    tb["янв_М17"] = VY.table(["h"] + [f"М17 {a}" for a in labs], [[str(h)] + [num(v["jf"][h][3]) for _, v in vs] for h in H])
    rd = [(name, key) for name, key in VS.READINGS]
    tb["D"] = VY.table(["чтение, период"] + [f"D {a}, %" for a in labs], [[name] + [dnum(VS.dist(v, key)) for _, v in vs] for name, key in rd])
    tb["планки"] = VY.table(["чтение, период"] + [f"пл. {a}" for a in labs], [[name] + [plank_text(VS.dist(v, key)) for _, v in vs] for name, key in rd])
    return tb


def plank_text(d: float) -> str:
    p = VS.plank_d(d)
    return "нет" if p is None else str(p)


def period_b_md() -> str:
    vs = VS.versions()
    tb = tables(vs)
    sch = json.loads((S.DOCS / "SCHET.json").read_text(encoding="utf-8"))["krugi"]
    last = sch[str(max(int(k) for k in sch))]
    ids = {a: v["id"] for a, v in vs}
    L = ["# Период 2017 — 03.02.2026: базовая, K11 и вторая клетка рядом", "",
         f"Это не отбор и не просмотр шести чисел ворот; в счётчик отбора (full {last['full_nakopl']} / тест 2019 {last['t2019_nakopl']}) период не идёт. Версии: баз. — {ids['баз.']} (базовая HAR-J с 06.12.2026, решение владельца, блок 11); "
         f"K11 — {ids['K11']} (прежняя базовая, строка сравнения); 2-я — {ids['2-я']} (вторая клетка с планкой 1: найдена кругом 15 — карточки кругов 15 и 16). Буква «Б» в этом файле — только чтение Б (чат XGBoost).", "",
         "Период для базовой и второй клетки посчитан командами `python3 -m models_v2.gl3v.harj_centr --period-b " + ids["баз."] + "` и `… --period-b " + ids["2-я"] + "` (результат — `K14/PERIOD_B.csv`, `K15/PERIOD_B.csv`); "
         "якорь 2026 — по правилу `g3_god2026.py` (обучение: дата пары ≤ 31.12.2024, цель закрыта до 01.01.2026, окно клетки); панель основная, до 03.02.2026; даты с 02.03.2026 не открывались (охрана дат движка). "
         "Контроль: М17 2017–2025 на этой панели равно записанному в реестре (до 1e-12). Базовая — числа `ITOG2/PERIOD_CHISLA.csv`, `ITOG2/PERIOD_GODA.csv`; K11 — `SRAVN_K11/PERIOD_CHISLA.csv`, `SRAVN_K11/PERIOD_GODA.csv`; вторая клетка — числа чтений А, Б и теста 2019 по её рядам без округления до шести знаков, среднее девяти годовых — по рядам full (`pd_metr.m17_years`, годы 2017–2025). "
         "Этот файл собирает модуль: `python3 -m models_v2.gl3v.harj_centr --period-md`. Отклонения — в процентах от целей.", ""]
    for title, key, note in (("Шесть чисел, период 2017 — 03.02.2026 (чтение А)", "числа_B", "Тест 2019 от периода не зависит."), ("Отклонения, %, период до 2025", "откл_A", "Даты прогноза 2017–2025, на них заданы цели."),
                             ("Отклонения, %, период до 03.02.2026", "откл_B", "Те же строки плюс прогнозы 2026 года с датой цели не позже 03.02.2026."),
                             ("Среднее девяти годовых (2017–2025)", "среднее_9", "Неполный 2026 год в среднее не входит."), ("Отклонения, %, по среднему девяти годовых", "откл_G", None),
                             ("Январь–февраль 2026: строки и замены фильтра", "янв_строки", "Дат и строк поровну (одна панель); цели на 2026 нет, отклонений нет."), ("Январь–февраль 2026: М17", "янв_М17", None),
                             ("D и планки: D, %", "D", "D — наибольшее по модулю из шести отклонений в этом чтении и периоде."), ("D и планки: планка", "планки", "Планка 0 — D ≤ 2 %; 1 — D ≤ 1,5 %; 2 — D ≤ 1 %; «нет» — выше 2 %.")):
        L += [f"## {title}", ""] + ([note, ""] if note else []) + tb[key] + [""]
    return "\n".join(L)


def cmd_period_md() -> list:
    text = period_b_md()
    (S.DOCS / FILE).write_text(text, encoding="utf-8")
    return [f"записано {S.DOCS / FILE}; строк {len(text.splitlines())}; наибольшая ширина строки таблицы {max((len(x) for x in text.splitlines() if x.startswith('|')), default=0)}"]
