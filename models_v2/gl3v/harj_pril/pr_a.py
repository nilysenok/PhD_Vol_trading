"""HARJ-PRIL, `P_a_okna.md`: таблица по окнам новой базовой (замечание Пересецкого; справочный счёт `OKNO2/`, не отбор). Числа — `OKNO2/OKNO2_M17.csv`, `OKNO2_T2019.csv`, `OKNO2_DM.csv`, `OKNO2_RAS.csv`."""
from __future__ import annotations

from models_v2.gl3v.harj_okno2.o2_sverka import ras_phrase

from . import pr_fmt as F, pr_src as R

FILE = "P_a_okna.md"
IDS = ("O2.W12", "O2.W18", "O2.W24", "O2.W36", "O2.W48", "O2.W62", "O2.RAS")
LAB = {"O2.W12": "1 год", "O2.W18": "1,5 года", "O2.W24": "2 года", "O2.W36": "3 года", "O2.W48": "4 года", "O2.W62": "62 мес.*", "O2.RAS": "расшир."}
BASE_ID = "O2.W62"
HEAD = ["окно", "h1", "h5", "h22"]
PER = {"A": "2017–2025", "B": "2017 — 03.02.2026", "2026": "январь–февраль 2026"}


def cells(m, col: str, ref: str) -> list:
    """Строки по окнам: «М17 ±откл.%» на трёх горизонтах; m — таблица со столбцами okno, h, `col` (число), `ref` (отклонение от базовой, %)."""
    rows = []
    for w in IDS:
        s = m[m["okno"] == w].set_index("h")
        rows.append([LAB[w]] + [f"{F.num(s.loc[h, col])} {F.pct(s.loc[h, ref])}" for h in R.H])
    return rows


def best(m, col: str) -> dict:
    return {h: min(IDS, key=lambda w: m[(m["okno"] == w) & (m["h"] == h)][col].iloc[0]) for h in R.H}


def concl_m17(m, col: str, ref: str, what: str) -> str:
    b = best(m, col)
    worse = sum(int(m[(m["okno"] == w) & (m["h"] == h)][ref].iloc[0] > 0) for w in IDS[:3] for h in R.H)
    best_txt = ", ".join(f"h{h} — {LAB[b[h]]}" for h in R.H)
    return f"{what}: наименьший QLIKE у окна ({best_txt}); короткие окна (1; 1,5; 2 года) хуже базовой в {worse} из 9 пар окно × горизонт."


def m17_tables(d: F.Doc) -> None:
    m, dm = R.csv("OKNO2/OKNO2_M17.csv"), R.csv("OKNO2/OKNO2_DM.csv")
    for per, name in (("A", "2017–2025"), ("B", "2017 — 03.02.2026")):
        s = m[m["period"] == per]
        c = concl_m17(s, "m17", "otkl_ot_bazy_pct", f"Период {name}")
        if per == "A":  # вывод о коротких окнах + о расширяющемся — одной фразой (правило формы: ровно одна фраза вывода)
            ph = ras_phrase(m[m["period"] == per], dm[dm["period"] == per])
            c = c.rstrip(".") + "; " + ph[0].lower() + ph[1:]
        d.table(f"QLIKE (М17) по окнам и отклонение от базовой, %, период {name}", HEAD, cells(s, "m17", "otkl_ot_bazy_pct"), c)
    t = R.csv("OKNO2/OKNO2_T2019.csv")
    d.table("QLIKE (М17) по окнам и отклонение от базовой, %, тест 2019", HEAD, cells(t, "m17_test2019", "otkl_ot_bazy_pct"), concl_m17(t, "m17_test2019", "otkl_ot_bazy_pct", "Тест 2019"))
    s = m[m["period"] == "2026"]
    nd = " / ".join(str(int(s[(s["okno"] == BASE_ID) & (s["h"] == h)]["n_dat"].iloc[0])) for h in R.H)
    d.table("QLIKE (М17) по окнам и отклонение от базовой, %, январь–февраль 2026", HEAD, cells(s, "m17", "otkl_ot_bazy_pct"), concl_m17(s, "m17", "otkl_ot_bazy_pct", f"Январь–февраль 2026 ({nd} дат)"))


def dm_rows(dm, per: str, var: str) -> list:
    rows = []
    for w in IDS:
        if w == BASE_ID:
            rows.append([LAB[w]] + ["—"] * 3)
            continue
        s = dm[(dm["okno"] == w) & (dm["period"] == per) & (dm["variant"] == var)].set_index("h")
        rows.append([LAB[w]] + [f"{F.pct(s.loc[h, 'dm_hln'], 2)} {F.num(s.loc[h, 'p2_holm'])}" for h in R.H])
    return rows


def dm_tables(d: F.Doc) -> None:
    dm = R.csv("OKNO2/OKNO2_DM.csv")
    for per, name in (("A", "2017–2025"), ("B", "2017 — 03.02.2026")):
        for var in ("карточка", "проект"):
            s = dm[(dm["period"] == per) & (dm["variant"] == var)]
            n = {k: int((s["znachimo_holm"] == k).sum()) for k in ("хуже", "лучше", "нет")}
            cap = f"Тест Дибольда — Мариано против 62 мес. (HLN, p Холма), вариант «{var}», период {name}"
            d.table(cap, ["окно", "h1 DM p", "h5 DM p", "h22 DM p"], dm_rows(dm, per, var),
                    f"При p Холма ниже 0,05 окно хуже базовой в {n['хуже']} из {len(s)} пар окно × горизонт, лучше — в {n['лучше']}, различия нет — в {n['нет']}.")


def years_rows(ras) -> tuple:
    rows, diff = [], []
    for y in sorted(ras["god"].unique()):
        s = ras[ras["god"] == y].set_index("h")
        eq = bool(s["ryady_ravny"].all())
        rows.append([("янв–фев 26" if y == 2026 else str(y))] + [f"{int(s.loc[h, 'n_par_med_okno62'])}/{int(s.loc[h, 'n_par_med_rasshir'])}" for h in R.H] + ["да" if eq else "нет"])
        if not eq:
            diff.append(int(y))
    return rows, diff


def span(years: list) -> str:
    """[2021, 2022, 2023] → «2021–2023»; одиночные — через запятую."""
    out, i = [], 0
    while i < len(years):
        j = i
        while j + 1 < len(years) and years[j + 1] == years[j] + 1:
            j += 1
        out.append(str(years[i]) if i == j else f"{years[i]}–{years[j]}")
        i = j + 1
    return ", ".join(out)


def build() -> str:
    d = F.Doc("а", "Приложение (а): таблица по окнам оценки", [R.STATUS, "Источник: `docs/plany/harj/OKNO2/` (`OKNO2.md`, `KARTOCHKA.md`, csv); справочный счёт, не отбор: версия по таблице не меняется. «*» — базовая (окно 62 мес.). Ячейка «число ±%» — QLIKE и отклонение от базовой, %; DM — статистика Дибольда — Мариано с поправкой HLN (> 0 — окно лучше базовой), p — по Холму.", R.BUILD])
    m17_tables(d)
    dm_tables(d)
    ras = R.csv("OKNO2/OKNO2_RAS.csv")
    rows, diff = years_rows(ras)
    same = [int(y) for y in sorted(ras["god"].unique()) if y not in diff]
    d.table("Число пар на регрессию (медиана по бумагам): окно 62 мес. / расширяющееся; равенство рядов прогнозов", ["год", "h1", "h5", "h22", "равны"], rows,
            f"Окно 62 месяца отличается от расширяющегося в годы {span(diff)} (последний — якорь 2026) и совпадает в {span(same)}.")
    return d.text()
