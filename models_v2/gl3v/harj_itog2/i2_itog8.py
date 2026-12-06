"""HARJ-ITOG2: итог блока 8 для трёх версий в `ITOG2/ITOG.md` — базовая K11.Jl15, кандидат, вторая клетка (К7б п. 3). Числа версий — из csv их пакетов (`KANDIDAT/`, `KANDIDAT2/`: `PERIOD_CHISLA`, `PERIOD_D`, `PERIOD_USTOJCH`,
`USTOJCH_DO2025`), числа кругов и просмотров — из `CENTR/SCHET.json`, доли соседей — из `CENTR/SOSEDI_*.csv` (`i2_vers_info`, только чтение). Пакета версии нет (каталога нет) — строка «пакет не собран», а не пустые числа.
Устойчивость считается без строки «без 2026» (`i2_vers_tab.counts`); таблицы — не шире 60 знаков (`i2_md`)."""
from __future__ import annotations

import pandas as pd

from . import i2_md as MD, i2_spec as S, i2_vers_info as VI, i2_vers_tab as VT

DOCS = S.ROOT / "docs/plany/harj"
PACKS = (("канд.", VI.CANDIDATE, "KANDIDAT"), ("2-я", VI.SECOND, "KANDIDAT2"))
READ = ("PERIOD_CHISLA.csv", "PERIOD_D.csv", "PERIOD_USTOJCH.csv", "USTOJCH_DO2025.csv")
A, B26, GOD, BB = "чтение А, до 2025", "чтение А, до 03.02.2026", "среднее по годам (9 лет)", "чтение Б (оба периода)"


def load_pack(folder: str):
    """{имя csv: кадр} пакета версии или None (нет каталога или файла)."""
    d = DOCS / folder
    if not all((d / n).exists() for n in READ):
        return None
    return {n: pd.read_csv(d / n, comment="#") for n in READ}


def load_base(tabs: dict) -> dict:
    """Те же четыре таблицы базовой: из сборки `tabs` (период до 2025 — `USTOJCH_GOD.csv` и `USTOJCH_BUMAGA.csv`)."""
    return {"PERIOD_CHISLA.csv": tabs["PERIOD_CHISLA.csv"], "PERIOD_D.csv": tabs["PERIOD_D.csv"], "PERIOD_USTOJCH.csv": tabs["PERIOD_USTOJCH.csv"],
            "USTOJCH_DO2025.csv": pd.concat([tabs["USTOJCH_GOD.csv"], tabs["USTOJCH_BUMAGA.csv"]], ignore_index=True)}


def cnt(u: pd.DataFrame, kind: str, band: int) -> str:
    """«k из n» — исключений вида `kind` (год | бумага), оставляющих D ≤ band % при строке «с фильтром»; строка «без 2026» не считается."""
    c = VT.counts(u[u["фильтр"] == S.FILTERS[0]])
    r = c[c["исключения"] == kind].iloc[0]
    return f"{int(r[f'D_не_выше_{band}%'])} из {int(r['всего'])}"


def dcell(d: pd.DataFrame, key: str) -> str:
    r = d.set_index("чтение_период").loc[key]
    return f"{r['D_%']:.2f}; " + ("—" if str(r["планка"]) == "нет" else str(r["планка"]))


def neigh(vid: str) -> str:
    nb = VI.neighbours_of(vid)
    return "—" if not nb else f"{nb['v2']}/{nb['poschitano']}; {nb['v3']}/{nb['poschitano']}"


def versions(tabs: dict) -> dict:
    """{метка: (id, таблицы или None)}: базовая, кандидат, вторая клетка."""
    return {"баз.": (S.SEL_ID, load_base(tabs)), **{lab: (vid, load_pack(folder)) for lab, vid, folder in PACKS}}


def d_table(V: dict) -> str:
    """D (%; планка) по чтениям и периодам, доли соседей «в ±2 %; в ±3 %» (k/n)."""
    rows = [(lab_, *[("пакет не собран" if t is None else dcell(t["PERIOD_D.csv"], key)) for _, t in V.values()]) for lab_, key in (("А, до 2025", A), ("А, до 03.02.2026", B26), ("Б (оба периода)", BB), ("среднее 9 годовых", GOD))]
    rows.append(("соседи ±2; ±3", *[neigh(vid) for vid, _ in V.values()]))
    return MD.md(pd.DataFrame(rows, columns=["D, %; планка", *V.keys()]), 4)


def stab_table(V: dict) -> str:
    """Устойчивость в двух периодах: без бумаги (из 17) в ±2 и ±3 %, без года (из 9) в ±5 %; «с фильтром»."""
    rows = []
    for per, key in (("до 2025", "USTOJCH_DO2025.csv"), ("до 03.02.26", "PERIOD_USTOJCH.csv")):
        for kind, band in (("бумага", 2), ("бумага", 3), ("год", 5)):
            rows.append((f"{kind} ≤{band} %, {per}", *["—" if t is None else cnt(t[key], kind, band) for _, t in V.values()]))
    return MD.md(pd.DataFrame(rows, columns=["без …, D", *V.keys()]), 4)


def status_tables(V: dict, status) -> str:
    """Таблицы «цель / факт / отклонение / статус» (`status(tabs, col, dev)` — функция `i2_tekst5.status_table`) кандидата и второй клетки в двух периодах."""
    out = []
    for lab, (vid, t) in list(V.items())[1:]:
        if t is None:
            out.append(f"{lab} — `{vid}`: пакет не собран.")
            continue
        for per, col, dev in (("до 2025", "до_2025", "откл_до_2025_%"), ("2017 — 03.02.2026 (числа full)", "до_03.02.2026", "откл_до_03.02.2026_%")):
            c = t["PERIOD_CHISLA.csv"]
            c = c if per == "до 2025" else c[c["число"] == "full"]
            out.append(f"`{vid}`, чтение А, период {per}:\n\n" + MD.md(status({"PERIOD_CHISLA.csv": c}, col, dev), 4))
    return "\n\n".join(out)


def rounds_text() -> str:
    c = VI.counters()
    if not c:
        return "Сведений о кругах нет (`CENTR/SCHET.json` не найден)."
    sel, nb = len(VI.SELECTION_ROUNDS), len(VI.NEIGHBOUR_ROUNDS)
    return (f"Кругов {c['rounds']}: {S.KRUG} прежних + {sel} круга отбора ({VI.SELECTION_ROUNDS[0]}–{VI.SELECTION_ROUNDS[-1]}) + {nb} круга «соседи, без выбора» ({', '.join(map(str, VI.NEIGHBOUR_ROUNDS))}; не отбор, кандидата не меняют). "
            f"Просмотров full нарастающим итогом — {c['full']} (к моменту выбора базовой было {_start()['full']}); актов теста 2019 — {c['t2019']} (было {_start()['t2019']}; без новой информации по хэшам рядов — {c['t2019_no_info']}). "
            f"Клеток кругов отбора — {c['cells_selection']}; после круга 14 просмотров full было {c['full_14']}, актов теста 2019 — {c['t2019_14']}.")


def _start() -> dict:
    import json  # noqa: PLC0415

    return json.loads((VI.CENTR / "SCHET.json").read_text(encoding="utf-8"))["nachalo"]


def paths_text() -> str:
    return ("Результаты проверяющих: круги 12–13 — `docs/plany/harj/CENTR/PROVERKA_K12_K13.md`; круги 14–15 и кандидат — `docs/plany/harj/CENTR/PROVERKA_K14_K15.md` (круг 16 посчитан после неё). "
            "Соседи — `docs/plany/harj/CENTR/SOSEDI_{BAZOVAYA,KANDIDAT,KANDIDAT2}.md`; период до 03.02.2026 и сводка — `docs/plany/harj/CENTR/PERIOD_B.md`, `ITOG_CENTR.md`.\n\n"
            "Пакет кандидата (не базовая) — `docs/plany/harj/KANDIDAT/` (`ITOG.md`, `GLAVA3.md`); ряды full, тест 2019, потери — `KANDIDAT/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_*`, ряды 2026 — `KANDIDAT/ryady_2026/`. "
            "Пакет второй клетки (не кандидат по правилу, не базовая) — `docs/plany/harj/KANDIDAT2/`; ряды — `KANDIDAT2/ryady/HARJ_K15.L6250.J1-5-6-8-10-12.W62.U125_*`, ряды 2026 — `KANDIDAT2/ryady_2026/`. "
            "Ряды 2026 базовой — `docs/plany/harj/ITOG2/ryady_2026/`.\n")


def block(tabs: dict, status) -> str:
    """Три версии рядом: метки, таблицы статуса кандидата и второй клетки, D и соседи, устойчивость, круги и просмотры, проверяющие и пути."""
    V = versions(tabs)
    ids = "; ".join(f"{lab} — `{vid}`" for lab, (vid, _) in V.items())
    return (f"**Три версии в блоке 8.** {ids}. Базовая — K11.Jl15 до решения владельца; кандидат (наименьшая D среди клеток кругов отбора) базовую не заменяет; вторая клетка (сосед кандидата «плюс лаг 1», найдена кругом 15 без выбора) кандидатом по правилу не становится. "
            f"Буква «Б» в столбцах — только чтение Б (чат XGBoost).\n\n{status_tables(V, status)}\n\nD (наибольшее из шести отклонений, %), планка и доли соседей (k/n — посчитанных; «±2; ±3»):\n\n{d_table(V)}\n\n"
            f"Устойчивость, строка «с фильтром» (сколько исключений оставляют D не выше порога: «бумага» — без каждой бумаги, из 17; «год» — без каждого года, из девяти; строка «без 2026» в счёт не входит):\n\n{stab_table(V)}\n\n{rounds_text()}\n\n{paths_text()}")
