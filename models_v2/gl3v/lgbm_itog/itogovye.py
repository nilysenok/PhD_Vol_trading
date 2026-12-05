"""Итоговые версии сессии LightGBM (лист В14-ITOG): таблица владельца, итоговые версии строкой рядом, тест 2019 отдельным прогоном, сверка.

Только вывод из сохранённых рядов и документов; обучений нет. Формулы — `calc` (М17, годы), `refs` (ворота, T19K.csv, `lgbm_h5a`).
Не импортирует `tables` / `render` (их импорт `final` — без цикла). Знак «К цели, %» = 100·(Сейчас / Цель − 1): минус — лучше цели.
Планки (слова владельца 04.12, п. 5): не хуже цели более чем на 5 %, затем на 2 %, затем не хуже цели.
"""
from __future__ import annotations

import csv
import io

import pandas as pd

from . import calc, refs

FINAL = (  # (итоговая, h, роль, строкой рядом)
    ("H1-5.OBA", 1, "итоговая h1", "H1-5.VOL"),
    ("H5-7.SREZ", 5, "итоговая h5", "UPR8.LG5.GF175"),
    ("H22-11.ENS.K", 22, "итоговая h22 без сигнала (базовая)", "H22-11.ENS"),
    ("H22-18.ENSK1.K", 22, "итоговая h22 с дивидендным сигналом", "H22-18.ENSK1"),
)
BASE = {1: "T3c5.F2f", 5: "UPR8.LG5.GF175", 22: "T3c3.F3"}
T19_VARIANT = {"H1-5.OBA": "а", "H1-5.VOL": "а", "UPR8.LG5.GF175": "КЛ1", "H22-11.ENS.K": "слои", "H22-18.ENSK1.K": "слои", "H22-11.ENS": "слои", "H22-18.ENSK1": "слои"}
T19_DEF = "D: тест 2019 отдельным прогоном (обучение t⁺ ≤ 2017, валидация 2018, заморозка 2018-12-31; T19K.csv / T19.csv / lgbm_h5a)"
PRE, POST = (2017, 2018, 2019, 2020, 2021), (2022, 2023, 2024, 2025)
SIGNAL = "H22-18.ENSK1.K"
TOL_T19 = 6e-7  # известные ответы теста 2019 версии h5 записаны с шестью знаками (lgbm_h5a.spec)
TOL_COMMON = 5e-9  # строки 2019 общего ряда против размороженного прогона T19: допуск листа T19 (5e-10) с запасом на порядок суммирования


def f9(x) -> str:
    return "" if x is None or pd.isna(x) else f"{float(x):.9f}"


def pc(x: float, n: int = 4) -> str:
    """Число с десятичной запятой (текст владельцу)."""
    return f"{x:.{n}f}".replace(".", ",")


def csv_text(head: list, rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


def table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def to_goal_pct(now: float, goal: float) -> float:
    return 100.0 * (now / goal - 1.0)


def plank(now: float, goal: float) -> str:
    """Какая планка выполнена: цель; +2 % (≤ 1,02·цель); +5 % (≤ 1,05·цель); иначе вне +5 %."""
    b2, b5 = goal * 1.02, goal * 1.05
    if now <= goal:
        return f"цель выполнена (≤ {pc(goal)})"
    if now <= b2:
        return f"+2 % выполнена (≤ {pc(b2)}); цель (≤ {pc(goal)}) — нет"
    if now <= b5:
        return f"+5 % выполнена (≤ {pc(b5)}); +2 % (≤ {pc(b2)}) и цель (≤ {pc(goal)}) — нет"
    return f"вне +5 % (> {pc(b5)})"


def t19_values(root) -> dict:
    """Тест 2019 отдельным прогоном: {id: М17}, {id: источник} и числа пакета `lgbm_h5a` (версия, база, dev). Источник у H5-7.SREZ — вызов `lgbm_h5a`, у остальных — T19K.csv / T19.csv."""
    vals = {vid: refs.t19_separate(vid, pre) for vid, pre in T19_VARIANT.items()}
    src = {vid: ("T19K.csv" if vid.endswith(".K") or vid in ("H1-5.OBA", "H1-5.VOL", "UPR8.LG5.GF175") else "T19.csv") for vid in vals}
    h5 = refs.t19_h5a(root)
    vals["H5-7.SREZ"], src["H5-7.SREZ"] = h5["t19"], "lgbm_h5a.dev.run (замороженный протокол)"
    return {"vals": vals, "src": src, "h5": h5}


def compute(rs: list, root) -> dict:
    """Всё, что нужно таблицам итоговых версий: тест 2019 отдельным прогоном и по-версионные числа из `rs`."""
    return t19_values(root) | {"by": {r["ver"]["id"]: r for r in rs}}


def t19_rows(rs: list, fin: dict) -> list:
    """Строки (Г) файла ITOG_2019.csv: тест 2019 отдельным прогоном итоговых версий и строкой рядом (вид (а) М17; пул в источнике не записан — пусто)."""
    tg, rows = refs.targets2019(), []
    ids = [vid for f in FINAL for vid in (f[0], f[3])]
    for vid in dict.fromkeys(ids):
        h = fin["by"][vid]["h"]
        rows.append([vid, h, T19_DEF, f9(fin["vals"][vid]), "", 4284, 17, f9(tg[h][1])])
    return rows


def owner_rows(fin: dict) -> list:
    """Таблица владельца: шесть чисел (три full, три теста 2019) итоговых версий h1, h5, h22 без сигнала + два числа h22 с сигналом."""
    by, vals, tg = fin["by"], fin["vals"], refs.targets2019()
    out = []
    for scope in ("full", "2019"):
        for vid, h, _role, _ in FINAL[:3]:
            now = by[vid]["sum"]["m17"] if scope == "full" else vals[vid]
            goal = refs.tseli_target(h) if scope == "full" else tg[h][1]
            out.append([f"h{h}, {'М17 full 2017–2025' if scope == 'full' else 'тест 2019 отдельным прогоном'}", vid, goal, now])
    for scope in ("full", "2019"):
        now = by[SIGNAL]["sum"]["m17"] if scope == "full" else vals[SIGNAL]
        goal = refs.tseli_target(22) if scope == "full" else tg[22][1]
        out.append([f"h22 с дивидендным сигналом, {'М17 full 2017–2025' if scope == 'full' else 'тест 2019 отдельным прогоном'}", SIGNAL, goal, now])
    return out


def owner_csv(fin: dict) -> str:
    rows = [[n, vid, f9(goal), f9(now), f"{to_goal_pct(now, goal):+.2f}", f9(goal * 1.02), f9(goal * 1.05), plank(now, goal)] for n, vid, goal, now in owner_rows(fin)]
    return csv_text(["number", "version", "goal", "now", "to_goal_pct", "bar_plus2", "bar_plus5", "level"], rows)


def owner_md(fin: dict) -> str:
    rows = [[f"{n} (`{vid}`)", pc(goal), pc(now), f"{to_goal_pct(now, goal):+.2f}".replace(".", ","), plank(now, goal)] for n, vid, goal, now in owner_rows(fin)]
    return table(["Число", "Цель", "Сейчас", "К цели, %", "Планка"], rows)


def final_ids() -> list:
    """Порядок строк таблицы итоговых версий: по горизонтам — итоговая, строка рядом, база (повтор базы не пишется)."""
    out = []
    for h in (1, 5, 22):
        out += [f[0] for f in FINAL if f[1] == h] + [f[3] for f in FINAL if f[1] == h] + [BASE[h]]
    return list(dict.fromkeys(out))


def role_of(vid: str) -> str:
    roles = {f[0]: f[2] for f in FINAL} | {f[3]: "строкой рядом (прежняя версия)" for f in FINAL}
    return roles.get(vid, "база")


def final_rows(fin: dict) -> list:
    """Строки итоговых версий: ворота, цель, М17 full и по подпериодам, по годам (а), 2019 (А и отдельным прогоном), М17 dev."""
    by, tg, rows = fin["by"], refs.targets2019(), []
    for vid in final_ids():
        r = by[vid]
        h, L, s = r["h"], r["L"], r["sum"]
        goal = refs.tseli_target(h)
        if r["ver"]["src"] in ("session", "session_seeds"):
            gate, no = refs.gate_status(vid), refs.gate_no(vid)
        else:
            gate, no = ("цель пройдена ранее, в сессии не открывалась" if vid.startswith("UPR8") else "база: ворот нет"), ""
        rows.append([vid, h, role_of(vid), gate, no, goal, s["m17"], to_goal_pct(s["m17"], goal), calc.m17_period(L, PRE), calc.m17_period(L, POST), s["years_a"],
                     calc.year_pair(L, 2019)["view_a"], fin["vals"].get(vid), tg[h][1], r["dev_m17"]])
    return rows


FINAL_HEAD = ["version", "h", "role", "gate", "open_no", "goal_m17_full", "m17_full", "to_goal_pct", "m17_2017_2021", "m17_2022_2025", "by_years_a", "y2019_rows_of_full_series",
              "t2019_separate", "goal_t2019", "m17_dev"]


def final_csv(fin: dict) -> str:
    rows = [[x[0], x[1], x[2], x[3], x[4], f9(x[5]), f9(x[6]), f"{x[7]:+.2f}", f9(x[8]), f9(x[9]), f9(x[10]), f9(x[11]), f9(x[12]), f9(x[13]), f9(x[14])] for x in final_rows(fin)]
    return csv_text(FINAL_HEAD, rows)


def final_md(fin: dict) -> str:
    rows = [[f"`{x[0]}`", x[1], x[2], x[3], f"№ {x[4]}" if x[4] != "" else "—", pc(x[5]), pc(x[6]), f"{x[7]:+.2f}".replace(".", ","), pc(x[8]), pc(x[9]), pc(x[10]), pc(x[11]),
             "—" if x[12] is None else pc(x[12]), pc(x[13]), pc(x[14])] for x in final_rows(fin)]
    return table(["версия", "h", "роль", "ворота", "открытие", "цель М17 full", "М17 full", "к цели, %", "М17 2017–2021", "М17 2022–2025", "по годам (а)", "2019 (А, вид а)",
                  "тест 2019 отдельным прогоном", "цель теста 2019", "М17 dev"], rows)


def years_md(fin: dict) -> str:
    """QLIKE по годам итоговых версий: вид (а) — М17 года, вид (б) — пул года; плюс среднее девяти годов (а) и подпериоды (М17 окна)."""
    out = []
    for col, name in (("view_a", "вид (а): М17 года"), ("view_b", "вид (б): пул года")):
        rows = []
        for vid, h, _r, _n in FINAL:
            r = fin["by"][vid]
            rows.append([f"`{vid}`", h] + [pc(getattr(y, col)) for y in r["yearly"].itertuples()] + ([pc(r["sum"]["years_a"]), pc(calc.m17_period(r["L"], PRE)), pc(calc.m17_period(r["L"], POST))]
                                                                                                         if col == "view_a" else [pc(r["sum"]["years_b"]), pc(r["sum"]["rows"])]))
        tail = ["по годам (а)", "М17 2017–2021", "М17 2022–2025"] if col == "view_a" else ["по годам (б)", "по строкам"]
        out.append(f"{name}\n\n" + table(["версия", "h"] + [str(y) for y in calc.YEARS] + tail, rows))
    return "\n\n".join(out)


def complexity_md(t: dict) -> str:
    """Сложность итоговых версий и h1 строкой рядом: строки раздела 5 (`ITOG_SLOZHNOST.csv`) + деревья и листья по видам из `LISTYA.csv` (измерено по журналу обучения)."""
    rd = {r[0]: r for r in csv.reader(io.StringIO(t["ITOG_SLOZHNOST.csv"]))}
    ids = [f[0] for f in FINAL] + ["H1-5.VOL"]
    tab = table(["версия", "h", "П", "вх.", "Д", "Л", "О dev / full", "переоц."], [[f"`{i}`"] + [rd[i][k] for k in (1, 2, 3, 4, 5, 6, 7)] for i in ids])
    lines = []
    for cand in ("H1-5.OBA", "H1-5.VOL"):
        m = refs.listya_means(cand)
        lines.append(f"- `{cand}` (`vorota/{cand}/LISTYA.csv`, моделей {m['models']}): деревья на модель — цепочка {pc(m['chain']['trees'], 1)}, TR первая {pc(m['tr_first']['trees'], 1)}, "
                     f"TR итоговая {pc(m['tr_final']['trees'], 1)}; листья — {pc(m['chain']['leaves'], 1)} / {pc(m['tr_first']['leaves'], 1)} / {pc(m['tr_final']['leaves'], 1)}.")
    note = ("Строка `H1-5.VOL` раздела 5 («листья цепочки не записаны») закрыта файлом `LISTYA.csv` (строку раздела 5 не меняю: прежние строки остаются). "
            "Число обучений: h1 — 81 модель на версию (3 зерна × 9 шагов × [цепочка, TR первая, TR итоговая]); h5 — 0 сверх GF175 (15 моделей на dev / 27 на full — GF175); "
            "h22 — 54 модели (F3 27 + MON 27), сверх них 0; K1 и календарь обучений не добавляют.")
    return "\n\n".join([tab, "\n".join(lines), note])


def sections(rs: list, t: dict, fin: dict, note11: str = "") -> str:
    """Разделы 11–14 ITOG.md: таблица владельца (после неё — примечание `note11` к строкам h22, В21-ITOG), итоговые версии, QLIKE по годам, сложность."""
    return "\n\n".join([
        "## 11. Таблица владельца: шесть чисел итоговых версий и h22 с сигналом\n\n«Сейчас» — итоговая версия горизонта (`H1-5.OBA`, `H5-7.SREZ`, `H22-11.ENS.K` — h22 без дивидендного сигнала, базовая); последние две строки — "
        "`H22-18.ENSK1.K` с дивидендным сигналом (отдельная строка). Три числа — М17 full 2017–2025 (цель ворот), три — тест 2019 отдельным прогоном (`t19/T19.md`, `T19K.csv`; h5 — вызов `lgbm_h5a`). "
        "К цели, % = 100·(Сейчас / Цель − 1): минус — лучше цели, плюс — хуже. Планки (слова владельца 04.12): не хуже цели более чем на 5 %, затем на 2 %, затем цель.", owner_md(fin) + (f"\n\n{note11}" if note11 else ""),
        "## 12. Итоговые версии после ворот № 5–8 (05.12.2026)\n\nИтоговая версия горизонта, строкой рядом — прежняя версия (до исправления календаря / предыдущая ступень), база. «Ворота» и номер открытия — "
        "`docs/plany/lgbm/VOROTA.csv`, `vorota/*/VOROTA_REZULTAT.csv`. 2019 (А) — строки 2019 года ряда full; тест 2019 отдельным прогоном — другое определение (не смешивать). "
        "М17 2017–2021 / 2022–2025 — М17 бумаги за годы даты прогноза; М17 dev — строгое окно t⁺ ≤ 31.12.2021 (поэтому не равно М17 2017–2021). "
        "Версии между собой по full не сравниваются.", final_md(fin),
        "## 13. QLIKE по годам итоговых версий (2017–2025)\n\nНиже — четыре итоговые версии в двух усреднениях. Те же числа по всем версиям — разделы 2 (вид (а)) и 3 (вид (б)) и `ITOG_YEARS.csv`.", years_md(fin),
        "## 14. Сложность итоговых версий\n\nОпределение — раздел 10 плана Ж-341 (как раздел 5): П — параметры, подбираемые на дату или шаг; вх. — входы; Д — деревья; Л — листья; О — число обучений.", complexity_md(t)])


def sverka_rows(rs: list, fin: dict) -> list:
    """Строки сверки итоговых версий (в `ITOG_SVERKA.csv` после прежних): тест 2019 h5 пакетом против известных ответов; строки 2019 общего ряда против T19K.csv / ворот."""
    h5, by, out = fin["h5"], fin["by"], []

    def row(vid, h, what, got, ref, src, tol):
        d = abs(got - ref)
        return [vid, h, what, f9(got), f9(ref), src, f"{tol:.1e}", f9(d), "ok" if d <= tol else "FAIL"]

    from ..lgbm_h5a import spec as h5s
    out += [row("H5-7.SREZ", 5, "тест 2019 версии (lgbm_h5a)", h5["t19"], h5s.REF_T19, "lgbm_h5a/spec.py REF_T19 (T19.md)", TOL_T19),
            row("H5-7.SREZ", 5, "тест 2019 базы GF175 (lgbm_h5a)", h5["t19_base"], h5s.REF_T19_BASE, "lgbm_h5a/spec.py REF_T19_BASE (T19.md)", TOL_T19),
            row("UPR8.LG5.GF175", 5, "тест 2019 GF175: T19K.csv = lgbm_h5a", fin["vals"]["UPR8.LG5.GF175"], h5["t19_base"], "T19K.csv и lgbm_h5a", TOL_T19),
            row("H5-7.SREZ", 5, "М17 dev: ряд full (t⁺ ≤ 2021) = dev-ряд пакета lgbm_h5a", by["H5-7.SREZ"]["dev_m17"], h5["m17_dev"], "lgbm_h5a.dev.run", 1e-9)]
    out.append(row("H5-7.SREZ", 5, "2019 общего ряда full (вид а) = ворота, по годам", calc.year_pair(by["H5-7.SREZ"]["L"], 2019)["view_a"], refs.vorota_h5_year(2019),
                   "vorota/H5-7.SREZ/VOROTA_REZULTAT.csv by_year", 1e-9))
    return out + common_2019_rows(by)


def common_2019_rows(by: dict) -> list:
    """Строки 2019 общего ряда full (определение А, вид (а)) против прогона T19 «общий ряд» (T19K.csv, столбец m17_common_prev_calendar): известный ответ до 5e-9."""
    out = []
    for vid in ("H1-5.OBA", "H1-5.VOL", "UPR8.LG5.GF175", "H22-11.ENS.K", "H22-18.ENSK1.K"):
        pre = T19_VARIANT[vid]
        rec = [r for r in csv.DictReader(open(refs.T19K_CSV, encoding="utf-8", newline="")) if r["version"] == vid and r["variant"].startswith(pre)][0]
        got, ref = calc.year_pair(by[vid]["L"], 2019)["view_a"], float(rec["m17_common_prev_calendar"])
        d = abs(got - ref)
        out.append([vid, by[vid]["h"], "2019 общего ряда full (вид а) = T19K.csv m17_common_prev_calendar", f9(got), f9(ref), "t19/T19K.csv", f"{TOL_COMMON:.1e}", f9(d), "ok" if d <= TOL_COMMON else "FAIL"])
    return out
