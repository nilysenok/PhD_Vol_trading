"""HARJ-PRIL, `P_d_ustojchivost.md`: устойчивость — 15 соседних вариантов базовой (ось, шесть отклонений, доли в ±2 % и ±3 %; `CENTR/SOSEDI_KANDIDAT.csv`) и результат без каждой бумаги
(17 строк, два периода; `ITOG2/USTOJCH_DO2025.csv` — до 2025, `ITOG2/PERIOD_USTOJCH.csv` — до 03.02.2026; строка «с фильтром»)."""
from __future__ import annotations

from . import pr_fmt as F, pr_src as R

FILE = "P_d_ustojchivost.md"
FULL, TEST = [f"otkl_full_h{h}_%" for h in R.H], [f"otkl_test2019_h{h}_%" for h in R.H]
YN = {True: "да", False: "нет"}
VERSIONS = (("K14.W62 (база)", "SOSEDI_KANDIDAT.csv"), ("K11.Jl15", "SOSEDI_BAZOVAYA.csv"), ("K15 (2-я)", "SOSEDI_KANDIDAT2.csv"))


def neighbors(csv: str):
    """(центр, соседи) по таблице соседей; соседи — строки с номером > 0."""
    s = R.csv(f"CENTR/{csv}")
    return s[s["nomer"] == 0], s[s["nomer"] > 0]


def shares(csv: str) -> tuple:
    _, n = neighbors(csv)
    return len(n), int(n["poschitano"].sum()), int(n["v_2"].sum()), int(n["v_3"].sum())


def nb_rows(s, cols: list, flags: bool) -> list:
    return [[str(int(r["nomer"])), r["os"]] + [F.pct(r[c], 2) for c in cols] + ([YN[bool(r["v_2"])], YN[bool(r["v_3"])]] if flags else []) for _, r in s.iterrows()]


def share_text(csv: str) -> str:
    n, p, v2, v3 = shares(csv)
    return f"в ±2 % — {v2} из {p} ({F.plain(100 * v2 / p, 1)} %), в ±3 % — {v3} из {p} ({F.plain(100 * v3 / p, 1)} %)"


def drop_rows(u, whole: dict) -> list:
    s = u[(u["фильтр"] == "с фильтром") & (u["вид"] == "бумага")]
    rows = [["все 17", F.num(whole["F1"]), F.num(whole["F5"]), F.num(whole["F22"]), F.dnum(whole["D"])]]
    return rows + [[r["исключено"], F.num(r["F1"]), F.num(r["F5"]), F.num(r["F22"]), F.dnum(r["D_%"])] for _, r in s.iterrows()]


def drop_concl(u, name: str) -> str:
    s = u[(u["фильтр"] == "с фильтром") & (u["вид"] == "бумага")]
    w = s.loc[s["D_%"].idxmax()]
    k = {lim: int((s["D_%"] <= lim).sum()) for lim in (2, 3)}
    return f"Период {name}: D без бумаги не выше 2 % у {k[2]} из {len(s)}, не выше 3 % у {k[3]}; наибольшая D — без {w['исключено']} ({F.dnum(w['D_%'])} %)."


def build() -> str:
    d = F.Doc("д", "Приложение (д): устойчивость", [R.STATUS, "Источники: `docs/plany/harj/CENTR/SOSEDI_KANDIDAT.csv`,`SOSEDI_BAZOVAYA.csv`, `SOSEDI_KANDIDAT2.csv`; `docs/plany/harj/ITOG2/USTOJCH_DO2025.csv`, `PERIOD_USTOJCH.csv`. Соседи — по определению карточки круга 12, п. 6: степень ± 0,0125; окно ± 3 мес.; порог фильтра — соседнее значение ряда; один добавленный лаг из {1, 2, 3, 5, 10, 22} или один удалённый свой. Отклонения от целей, %, чтение А; F — full, T — тест 2019, цифра — горизонт; «±2», «±3» — все шесть чисел в пределах 2 и 3 %. Без бумаги: full — среднее по 16 бумагам, тест 2019 — по тем же 16; строка «с фильтром».", R.BUILD])
    c, n = neighbors("SOSEDI_KANDIDAT.csv")
    d.table("Соседние варианты базовой: отклонения full, %, и флаги", ["№", "ось", "F1", "F5", "F22", "±2", "±3"], nb_rows(c, FULL, True) + nb_rows(n, FULL, True),
            f"Из {len(n)} соседей {share_text('SOSEDI_KANDIDAT.csv')}.")
    t = max(n[TEST].abs().max(axis=1))
    d.table("Соседние варианты базовой: отклонения теста 2019, %", ["№", "ось", "T1", "T5", "T22"], nb_rows(c, TEST, False) + nb_rows(n, TEST, False),
            f"Тест 2019 у соседей не выходит за ±{F.plain(t, 2)} %.")
    d.table("Доли соседей в ±2 % и ±3 % у трёх версий", ["версия", "соседей", "посчит.", "в ±2 %", "в ±3 %"], [[v, *map(str, shares(f))] for v, f in VERSIONS],
            f"У базовой {share_text('SOSEDI_KANDIDAT.csv')}; у K11.Jl15 — {share_text('SOSEDI_BAZOVAYA.csv')}.")
    for per, f, name in (("A", "ITOG2/USTOJCH_DO2025.csv", "2017–2025"), ("B", "ITOG2/PERIOD_USTOJCH.csv", "2017 — 03.02.2026")):
        u = R.csv(f)
        whole = _whole(per)
        d.table(f"Результат без каждой бумаги, период {name}", ["без бумаги", "F1", "F5", "F22", "D, %"], drop_rows(u, whole), drop_concl(u, name))
    return d.text()


def _whole(per: str) -> dict:
    """Числа на всей выборке (с фильтром): F1, F5, F22 из `PERIOD_CHISLA.csv` и D из `PERIOD_D.csv` для периода A (до 2025) или B (до 03.02.2026)."""
    c, dd = R.csv("ITOG2/PERIOD_CHISLA.csv"), R.csv("ITOG2/PERIOD_D.csv")
    col = "до_2025" if per == "A" else "до_03.02.2026"
    f = c[c["число"] == "full"].set_index("h")
    row = dd[dd["чтение_период"] == ("чтение А, до 2025" if per == "A" else "чтение А, до 03.02.2026")].iloc[0]
    return {"F1": f.loc[1, col], "F5": f.loc[5, col], "F22": f.loc[22, col], "D": row["D_%"]}
