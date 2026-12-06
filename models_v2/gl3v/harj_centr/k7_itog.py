"""HARJ-CENTR: сводка центрирования `CENTR/ITOG_CENTR.md` модулем (`--itog`): правило выбора, круги 12–16 (клеток, планки 0 / 1 / 2, наименьшая D), счётчики нарастающим итогом, три версии рядом (базовая K14, K11.Jl15, вторая клетка),
ссылки и оговорки. Числа читаются из `K<N>/STUPENI.csv`, `SCHET.json`, `PERIOD_B.csv` и рядов (`k7_versii`, `k7_period_md.tables`); таблицы — не шире 60 знаков. Не счётный модуль: счёта и записи в реестр нет."""
from __future__ import annotations

import json

import pandas as pd

from . import ct_sosedi as N, ct_spec as S, ct_vybor as V, ct_vyhody as VY, k7_legenda as LG, k7_period_md as PM, k7_versii as VS

FILE = "ITOG_CENTR.md"
CARD = "CENTR/K12/KARTOCHKA.md"


def circles_table(df: pd.DataFrame) -> list:
    rows = []
    for n in sorted(df["krug"].unique()):
        c, pl = df[df["krug"] == n], df[df["krug"] == n]["planka"].astype(str)
        rows.append([str(n), "соседи" if n in V.BEZ_VYBORA else "отбор", str(len(c)), str(int((pl != "нет").sum())), str(int(pl.isin(["1", "2"]).sum())), str(int((pl == "2").sum())), f"{c['D_%'].min():.3f}"])
    return VY.table(["круг", "тип", "клеток", "пл. 0", "пл. 1", "пл. 2", "мин. D, %"], rows)


def schet_table(sch: dict) -> list:
    rows = [["начало", "", str(sch["nachalo"]["full"]), "", str(sch["nachalo"]["t2019"]), ""]]
    for n, k in sorted(sch["krugi"].items(), key=lambda x: int(x[0])):
        rows.append([n, str(k["full_v_kruge"]), str(k["full_nakopl"]), str(k["t2019_v_kruge"]), str(k["t2019_nakopl"]), str(k["t2019_bez_novoj_informacii_nakopl"])])
    return VY.table(["круг", "full", "нак.", "т2019", "нак.", "без н."], rows)


def shares_table(vs: list) -> list:
    rows = []
    for lab, v in vs:
        s = VS.neighbors(v)
        rows.append([lab, str(s["vsego"]), str(s["poschitano"]), f"{s['v2']} ({100 * s['dolya2']:.0f} %)", f"{s['v3']} ({100 * s['dolya3']:.0f} %)"])
    return VY.table(["версия", "соседей", "посчит.", "в ±2 %", "в ±3 %"], rows)


def itog_md() -> str:
    df, sch = N.load_circles(), json.loads((S.DOCS / "SCHET.json").read_text(encoding="utf-8"))
    comp, vs = N.computed(df), VS.versions()
    ot = df[df["krug"].isin(V.OTBOR)]
    tb, ids = PM.tables(vs), {a: v["id"] for a, v in vs}
    sel = V.for_circle(V.BEZ_VYBORA[0], df, comp)
    k, last = sel["kand"], sch["krugi"][str(max(int(x) for x in sch["krugi"]))]
    dd = {a: [LG.fd(VS.dist(v, r), 3) for r in ("A", "B", "G")] for a, v in vs}
    n15 = int((ot["D_%"] <= 1.5 + 1e-9).sum())
    L = ["# Центрирование HAR-J, круги 12–16: сводка", "",
         f"Правило выбора (одной фразой): клетка кругов отбора 12–14 с планкой 0 и наименьшей D, при разнице D меньше 0,10 п.п. — с большей долей соседей в ±2 % (затем в ±3 %), затем с меньшим числом лагов, затем ближе к K11.Jl15; карточка — `{CARD}`, раздел «Правило выбора». "
         f"Правило назвало {k['id']}; с 06.12.2026 это базовая версия HAR-J (решение владельца, блок 11: отбор закончен, новых кругов нет). Круги 15 и 16 — соседи, не отбор.", "",
         f"Версии: баз. — {ids['баз.']} (базовая с 06.12.2026); K11 — {ids['K11']} (прежняя базовая, строка сравнения); 2-я — {ids['2-я']} (вторая клетка с планкой 1, найдена кругом 15; строка сравнения). "
         "Подпись «канд.» в выпусках до 06.12.2026 означала ту же клетку, что теперь «баз.»; прежняя «баз.» теперь «K11». "
         "Буква «Б» — только чтение Б (чат XGBoost). Файл собирает модуль: `python3 -m models_v2.gl3v.harj_centr --itog`.", "",
         "## Круги", "", "Столбцы «пл. 0», «пл. 1», «пл. 2» — клеток, взявших планку (накопительно: клетка с планкой 2 есть и в «пл. 1», «пл. 0»); «мин. D» — наименьшая D клеток круга.", ""] + circles_table(df) + [""]
    L += [f"Кругов отбора {len(V.OTBOR)} (клеток {len(ot)}), кругов соседей {len(V.BEZ_VYBORA)}; кругов центрирования {df['krug'].nunique()} (12–{int(df['krug'].max())}), клеток {len(df)}.", "",
          "## Счётчики нарастающим итогом", "", f"Просмотров full {last['full_nakopl']}, актов теста 2019 — {last['t2019_nakopl']} (без новой информации {last['t2019_bez_novoj_informacii_nakopl']}); начало — {sch['nachalo']['full']} и {sch['nachalo']['t2019']}.", "",
          "Столбцы: «full» и «т2019» — просмотров full и актов теста 2019 в круге; «нак.» — нарастающим итогом (после каждого из двух предыдущих столбцов); «без н.» — актов теста без новой информации, нарастающим итогом.", ""] + schet_table(sch) + [""]
    L += ["## Три версии рядом", "", "### Отклонения от целей, %, до 2025", ""] + tb["откл_A"] + ["", "### Отклонения от целей, %, до 03.02.2026", ""] + tb["откл_B"] + ["", "### Отклонения, %, по среднему девяти годовых", ""] + tb["откл_G"]
    L += ["", "### D, %, в чтениях и периодах", ""] + tb["D"] + ["", "### Планка по D", ""] + tb["планки"] + ["", "### Соседи (доли по посчитанным)", ""] + shares_table(vs) + [""]
    L += ["Полные таблицы по периоду — `CENTR/PERIOD_B.md`.", "", "## Ссылки", "",
          "- соседи: `CENTR/SOSEDI_BAZOVAYA.md`, `CENTR/SOSEDI_KANDIDAT.md`, `CENTR/SOSEDI_KANDIDAT2.md`;", "- проверки: `CENTR/PROVERKA_K12_K13.md`, `CENTR/PROVERKA_K14_K15.md`;", "- тексты кругов: `CENTR/K12…K16/VYBOR.md`, `REZULTAT.md`; карточки — `CENTR/K12…K16/KARTOCHKA.md`.", "",
          "## Оговорки", "",
          "1. Отбор шёл по тем же шести числам, по которым проверяется результат (full 2017–2025 и тест 2019): D базовой и второй клетки — потолок, не оценка вне выборки; отложенная выборка не открывалась.",
          f"2. В кругах отбора из {len(ot)} клеток с D ≤ 1,5 % — {n15}. Вторая клетка найдена не отбором, а кругом соседей (круг 15).",
          f"3. У базовой D {dd['баз.'][0]} % до 2025, {dd['баз.'][1]} % до 03.02.2026, {dd['баз.'][2]} % по среднему девяти годовых; у K11 — {dd['K11'][0]}, {dd['K11'][1]} и {dd['K11'][2]} %; у второй клетки — {dd['2-я'][0]}, {dd['2-я'][1]} и {dd['2-я'][2]} %.",
          "4. Базовая — K14.L6250.J5-6-8-10-12.W62.U125 (решение владельца 06.12.2026); K11.Jl15 и вторая клетка — строки сравнения; тексты кругов 12–16 — история отбора и не меняются.", ""]
    return "\n".join(L)


def cmd_itog() -> list:
    text = itog_md()
    (S.DOCS / FILE).write_text(text, encoding="utf-8")
    return [f"записано {S.DOCS / FILE}; строк {len(text.splitlines())}; наибольшая ширина строки таблицы {max((len(x) for x in text.splitlines() if x.startswith('|')), default=0)}"]
