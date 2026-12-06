"""HARJ-PRIL, `P_e_sravnenie.md`: строки сравнения — новая базовая, K11.Jl15, вторая клетка, формула 2.6 диссертации (K3.S1), точная версия пакета: шесть чисел, D, число параметров; имя точной версии в пакете и в выпуске R14.
Источники — `ITOG2/PERIOD_SRAVNENIE.csv`, `ITOG/SVOD.csv` (параметры формулы 2.6 и точных версий), `harj_itog.it_spec.EXACT_ID`, `docs/otchety/gl3v/OTCHET_R14.md`."""
from __future__ import annotations

import re

from models_v2.gl3v.harj_centr import ct_spec as CS
from models_v2.gl3v.harj_itog import it_spec as IS

from . import pr_fmt as F, pr_src as R

FILE = "P_e_sravnenie.md"
R14 = "docs/otchety/gl3v/OTCHET_R14.md"
ROWS = (("K14.W62 (база)", 0), ("K11.Jl15", 1), ("K15 (2-я)", 2), ("ф. 2.6", 3), ("точные", 4))


def src():
    return R.csv("ITOG2/PERIOD_SRAVNENIE.csv")


def pl(x) -> str:
    return str(x) if str(x) in ("0", "1", "2", "нет") else "—"


def cell_or_dash(v, nd: int = 4) -> str:
    return "—" if v != v else F.num(v, nd)


def table_a(s) -> list:
    return [[lab, *(F.num(s.iloc[i][f"F{h}_до_2025"]) for h in R.H), F.dnum(s.iloc[i]["D_до_2025_%"]), pl(s.iloc[i]["планка_до_2025"])] for lab, i in ROWS]


def table_b(s) -> list:
    return [[lab, *(cell_or_dash(s.iloc[i][f"F{h}_до_03.02.2026"]) for h in R.H), "—" if s.iloc[i]["D_до_03.02.2026_%"] != s.iloc[i]["D_до_03.02.2026_%"] else F.dnum(s.iloc[i]["D_до_03.02.2026_%"])] for lab, i in ROWS]


def table_t(s) -> list:
    return [[lab, *(cell_or_dash(s.iloc[i][f"T{h}"]) for h in R.H)] for lab, i in ROWS]


def params() -> list:
    """[(версия, на бумагу, на якорь, оценок full)]: клетки — константа + три RV + J_t + лаги (×17 бумаг); формула 2.6 и точные — `ITOG/SVOD.csv` (строки «N на тикер (M на якорь)» и «N на якорь»); оценок full — на горизонт."""
    out = []
    for lab, cid in (("K14.W62 (база)", R.BASE), ("K11.Jl15", "K11.Jl15"), ("K15 (2-я)", "K15.L6250.J1-5-6-8-10-12.W62.U125")):
        lagi = CS.key_of_id(cid)[1]
        n = 5 + len(lagi)
        out.append((lab, str(n), str(17 * n), str(9 * 17 * n)))
    sv = R.csv("ITOG/SVOD.csv")
    g = sv[sv["id"] == "K3.S1"].iloc[0]
    a, b = (int(x) for x in re.findall(r"\d+", g["параметров"])[:2])
    out.append(("ф. 2.6", str(a), str(b), str(int(g["оценок_full"]))))
    ex = sv[sv["версия"] == "точная версия"]
    out.append(("точные", "—", "/".join(str(int(re.findall(r"\d+", x)[0])) for x in ex["параметров"]), "/".join(str(int(x)) for x in ex["оценок_full"])))
    return out


def r14_lines() -> dict:
    """{h: (строка таблицы «Итог», версия в R14, слой калибровки, строка раздела «(а)»)}: HAR-J, столбец «Версия» — имя в R14; слой — «Лучшая версия» раздела «(а)» («имя: М17 (KL1, входов N)»)."""
    L, out = R.ROOT.joinpath(R14).read_text(encoding="utf-8").splitlines(), {}
    for h in R.H:
        want = IS.EXACT_ID[h].replace("+КЛ1", "")
        i = next((k for k, x in enumerate(L) if x.startswith(f"| HAR-J | {h} | {want} |")), None)
        j = next((k for k, x in enumerate(L) if x.startswith(f"| HAR-J | {h} | ") and f" {want}: " in x), None)
        if i is None or j is None:
            raise KeyError(f"{R14}: нет строки HAR-J h{h} с версией {want}")
        out[h] = (i + 1, want, re.search(rf"{re.escape(want)}: [\d,]+ \((KL\d)", L[j]).group(1), j + 1)
    return out


def names_rows(r: dict) -> list:
    return [[f"h{h}", IS.EXACT_ID[h], r[h][1], r[h][2]] for h in R.H]


def names_concl(r: dict) -> str:
    diff = [h for h in R.H if IS.EXACT_ID[h] != r[h][1]]
    only = all(IS.EXACT_ID[h].replace("+КЛ1", "") == r[h][1] for h in diff)
    lay = ", ".join(f"h{h} — {r[h][2]}" for h in R.H)
    return f"Имя в пакете отличается от имени в R14 на {', '.join(f'h{h}' for h in diff)}" + (" только суффиксом «+КЛ1»" if only else "") + f"; слой калибровки в R14 указан отдельно ({lay})."


def build() -> str:
    d = F.Doc("е", "Приложение (е): строки сравнения", [R.STATUS, "Источники: `docs/plany/harj/ITOG2/PERIOD_SRAVNENIE.csv` (шесть чисел, D, планки), `docs/plany/harj/ITOG/SVOD.csv` (параметры формулы 2.6 и точных версий), `models_v2/gl3v/harj_itog/it_spec.py` (имена точных версий). "
              "K14.W62 — базовая; K11.Jl15 — прежняя базовая; K15 (2-я) — вторая клетка; ф. 2.6 — формула 2.6 диссертации (K3.S1); точные — по горизонтам, готовые ряды проекта. D — наибольшее по модулю из шести отклонений (у точных — из трёх full), %; планка: 0 — D ≤ 2 %, 1 — ≤ 1,5 %, 2 — ≤ 1 %. «—» — ряда нет.", R.BUILD])
    s = src()
    d.table("М17 full и D, период 2017–2025", ["версия", "F1", "F5", "F22", "D, %", "пл."], table_a(s),
            f"D до 2025: {F.dnum(s.iloc[0]['D_до_2025_%'])} % у базовой, {F.dnum(s.iloc[1]['D_до_2025_%'])} % у K11.Jl15, {F.dnum(s.iloc[2]['D_до_2025_%'])} % у второй клетки, {F.plain(s.iloc[3]['D_до_2025_%'], 1)} % у формулы 2.6.")
    d.table("М17 full и D, период 2017 — 03.02.2026", ["версия", "F1", "F5", "F22", "D, %"], table_b(s),
            f"До 03.02.2026 D равна {F.dnum(s.iloc[0]['D_до_03.02.2026_%'])} % у базовой, {F.dnum(s.iloc[1]['D_до_03.02.2026_%'])} % у K11.Jl15 и {F.dnum(s.iloc[2]['D_до_03.02.2026_%'])} % у второй клетки; у формулы 2.6 и точных рядов 2026 нет.")
    d.table("Тест 2019 (отдельный прогон)", ["версия", "T1", "T5", "T22"], table_t(s),
            f"Тест 2019 у базовой {' / '.join(F.num(s.iloc[0][f'T{h}']) for h in R.H)} при целях 0,297 / 0,413 / 0,456.")
    p = params()
    d.table("Число параметров (на бумагу, на якорь; оценок full на горизонт)", ["версия", "на бум.", "на якорь", "оценок"], [list(x) for x in p],
            f"У базовой {p[0][1]} параметров на бумагу против {p[1][1]} у K11.Jl15 и {p[3][1]} у формулы 2.6.")
    r = r14_lines()
    d.para(f"Имя точной версии сверено с выпуском R14: `{R14}`, таблица «Итог: целей достигнуто…», столбец «Версия», строки {', '.join(str(r[h][0]) for h in R.H)} (HAR-J); слой калибровки (KL1 / KL0) — раздел «(а)», столбец «Лучшая версия», строки {', '.join(str(r[h][3]) for h in R.H)}. Имя в пакете — `harj_itog.it_spec.EXACT_ID`.")
    d.table("Имя точной версии: в пакете и в выпуске R14", ["h", "в пакете", "в R14", "слой"], names_rows(r), names_concl(r))
    return d.text()
