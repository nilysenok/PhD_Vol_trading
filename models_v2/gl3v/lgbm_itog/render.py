"""ITOG.md: человекочитаемая таблица листа В1-ITOG. Все числа берутся из расчётов `tables`; в текст ничего не вписано руками."""
from __future__ import annotations

import csv
import io

from . import calc, itogovye as final, refs

HEAD = """# ITOG — действующие версии LightGBM: по годам, 2019, сложность (лист В1-ITOG)

Статус: разработка, вывод из сохранённых рядов; обучений нет; full — просмотр, варианты между собой по full не сравниваются. Сборка: `python3 -m models_v2.gl3v.lgbm_itog --write`.
QLIKE — шкала О (`common/evalq.qlike`, r − ln r − 1, r = RV/F); окно full — годы даты прогноза 2017–2025; dev — строгое t⁺ ≤ 31.12.2021 (2017–2021). Строки с датой ≥ 2026-03-02 не читались.

Определения (одно на таблицу):
- **вид (а)** — М17 года: QLIKE каждой бумаги за год, затем среднее по 17 бумагам;
- **вид (б)** — пул года: среднее потерь всех строк года;
- **М17** — QLIKE бумаги за 2017–2025, среднее по 17 бумагам (метрика цели);
- **по годам (а) / (б)** — простое среднее девяти годовых чисел вида (а) / (б); (б) — «D1», как в таблицах диссертации;
- **по строкам** — среднее потерь всех строк 2017–2025 (D2). Для зёрен потери усредняются по зёрнам (как `kal/evalu.pair_L`).
"""


def p(x) -> str:
    return f"{x:.4f}"


def pc(x) -> str:
    """Число с десятичной запятой (текст владельцу)."""
    return p(x).replace(".", ",")


def table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main_table(rs: list) -> str:
    rows = []
    for r in rs:
        s, h = r["sum"], r["h"]
        tg = refs.tseli_target(h) if r["ver"]["src"] != "printed" else None
        gap = "" if tg is None else f"{(1 - s['m17'] / tg) * 100:+.1f}".replace(".", ",")
        rows.append([r["ver"]["id"], h, r["ver"]["kl"], p(s["m17"]), p(s["years_a"]), p(s["years_b"]), p(s["rows"]), p(r["dev_m17"]), "" if tg is None else p(tg), gap])
    return table(["версия", "h", "КЛ", "М17 full", "по годам (а)", "по годам (б)", "по строкам", "М17 dev", "цель М17", "запас к цели, %"], rows)


def year_table(rs: list, col: str) -> str:
    rows = [[r["ver"]["id"], r["h"]] + [p(getattr(y, col)) for y in r["yearly"].itertuples()] for r in rs]
    return table(["версия", "h"] + [str(y) for y in calc.YEARS], rows)


def counts_table(rs: list) -> str:
    rows = [[r["ver"]["id"], r["h"], len(r["L"]), r["L"]["date"].nunique(), len(r["Ld"]), r["Ld"]["date"].nunique(), r["L"]["ticker"].nunique(), r["L"]["date"].max().date()] for r in rs]
    return table(["версия", "h", "строк full", "дат full", "строк dev", "дат dev", "бумаг", "последняя дата"], rows)


def claim(rs: list) -> str:
    """Проверка слов владельца: «напечатано 0,870 при усреднении по годам, по бумагам та же модель даёт 0,928»; числа — расчётом."""
    g = {r["ver"]["id"]: r["sum"] for r in rs}
    s0, f3, t4 = g["S0.print.h22"], g["T3c3.F3"], g["UPR10.LG22.T400"]
    tp, _ = refs.tseli_print(22)
    ok870 = abs(s0["years_b"] - tp) < 5e-4 and abs(s0["years_a"] - tp) < 5e-4
    lines = [f"- 0,870 (печать, `COVERAGE/TSELI_12.csv`): ряд **S0 печатный** (`lightgbm_h22_annual.parquet`, dart, 1 зерно), свёртка «по годам»: вид (а) {p(s0['years_a'])}, вид (б) {p(s0['years_b'])} — "
             + ("совпадает" if ok870 else "НЕ совпадает") + ".",
             f"- 0,928: ряд **F3** (`T3c3.F3`, gbdt без ранней остановки, геом. среднее 3 зёрен), свёртка М17 = {p(f3['m17'])}; это другой ряд, не S0.",
             f"- Тот же ряд S0 по бумагам (М17) даёт {p(s0['m17'])}; по строкам {p(s0['rows'])}. Ряд F3 «по годам» даёт {p(f3['years_a'])} (а) / {p(f3['years_b'])} (б); рекомендованная T400: М17 {p(t4['m17'])}, по годам (б) {p(t4['years_b'])}.",
             f"- Вывод: разница свёрток на одном ряду — {p(abs(s0['years_b'] - s0['m17']))} ({s0['years_b'] / s0['m17'] * 100 - 100:+.1f} %) у S0 и {p(abs(f3['years_b'] - f3['m17']))} ({f3['years_b'] / f3['m17'] * 100 - 100:+.1f} %) у F3; "
             "0,870 и 0,928 лежат на двух разных рядах (S0 печатный и F3), а не на двух свёртках одной модели: "
             + ("утверждение «та же модель, другая свёртка» не подтверждается; 0,870 → 0,844 при смене свёртки на М17 того же ряда." if abs(s0["m17"] - f3["m17"]) > 0.05 else "ряды близки.")]
    return "\n".join(lines)


def session_table(rs: list) -> str:
    """Версии сессии рядом со своей базой: М17 full, по годам (а), 2019 (вид б, определение А), М17 dev; Δ — улучшение к базе в процентах (плюс — лучше базы)."""
    from .tables import BASE_OF
    by = {r["ver"]["id"]: r for r in rs}
    rows = []
    for r in rs:
        if r["ver"]["src"] not in ("session", "session_seeds"):
            continue
        for x, tag in ((r, "версия"), (by[BASE_OF[r["h"]]], "база")):
            s, y19 = x["sum"], calc.year_pair(x["L"], 2019)
            d = lambda k: "" if tag == "база" else f"{(1 - s[k] / by[BASE_OF[r['h']]]['sum'][k]) * 100:+.1f}".replace(".", ",")
            rows.append([x["ver"]["id"], tag, r["h"], p(s["m17"]), d("m17"), p(s["years_a"]), p(y19["view_b"]), p(x["dev_m17"])])
    return table(["версия", "роль", "h", "М17 full", "к базе, %", "по годам (а)", "2019 (определение А)", "М17 dev"], rows)


FINAL = (("H1-5.VOL", "h1"), ("UPR8.LG5.GF175", "h5"), ("H22-18.ENSK1", "h22"), ("H22-11.ENS", "h22"), ("H22-2.S3", "h22"), ("T3c3.F3", "h22 (база)"))


def final_table(rs: list, t: dict) -> str:
    """«Итоговые версии сессии 04.12»: цель М17 full, статус ворот и номер открытия, среднее по годам (а), 2019 и цель теста 2019, М17 dev, сложность (одной строкой)."""
    by = {r["ver"]["id"]: r for r in rs}
    sl = {r[0]: r for r in csv.reader(io.StringIO(t["ITOG_SLOZHNOST.csv"]))}
    tg, rows = refs.targets2019(), []
    for vid, tag in FINAL:
        r, h = by[vid], by[vid]["h"]
        if r["ver"]["src"] == "session":
            gate, no = refs.gate_status(vid), f"№ {refs.GATE_NO[vid]}"
        else:
            gate, no = ("цель пройдена ранее, в сессии не открывалась" if vid.startswith("UPR8") else "база: ворот нет"), "—"
        s = sl[vid]
        cx = f"П: {s[2]}; вх.: {s[3]}; Д: {s[4]}; Л: {s[5]}; О: {s[6]}; переоц.: {s[7]}"
        rows.append([f"`{vid}`", tag, pc(refs.tseli_target(h)), pc(r["sum"]["m17"]), gate, no, pc(r["sum"]["years_a"]), pc(calc.year_pair(r["L"], 2019)["view_a"]),
                     pc(tg[h][1]), pc(r["dev_m17"]), cx])
    return table(["версия", "h", "цель М17 full", "М17 full", "ворота", "открытие", "по годам (а)", "2019 (А, вид а)", "цель теста 2019", "М17 dev", "сложность"], rows)


def slozh(t: dict) -> str:
    rd = list(csv.reader(io.StringIO(t["ITOG_SLOZHNOST.csv"])))
    return table(["версия", "h", "П", "вх.", "Д", "Л", "О dev / full", "переоц.", "сверка вх."], [[r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]] for r in rd[1:]])


def md(rs: list, sv: list, t: dict, fin: dict | None = None, ust: dict | None = None) -> str:
    """ITOG.md; `fin` (итоговые версии, `final.compute`) — разделы 11–14 после сверки; без него — разделы 1–10, как раньше.
    `ust` (`ustoj.compute`, В21-ITOG) — примечание к таблице владельца и раздел 15; без него текст прежний."""
    bad = [r for r in sv if r[-1] != "ok"]
    n2019 = list(csv.reader(io.StringIO(t["ITOG_2019.csv"])))
    t19 = table(["id", "h", "определение", "вид (а) М17", "вид (б) пул", "строк", "бумаг", "цель"], n2019[1:])
    return "\n\n".join([HEAD, "## 1. Итог 2017–2025: три свёртки", main_table(rs),
                        "## 2. По годам, вид (а): М17 года", year_table(rs, "view_a"), "## 3. По годам, вид (б): пул года", year_table(rs, "view_b"),
                        "## 4. Тест 2019 (оба вида; три определения не смешивать)\n\nА — строки 2019 года ряда full (определение выпуска T2019, `TAB/T2019/T2019_SPEC.md`); "
                        "Б — отдельный печатный ряд теста 2019 (`test_2019/lightgbm_h*.parquet`, обучение ≤ 2018; табл. 3.5 диссертации); "
                        "В — напечатано и цель «итог» (`docs/plany/Целевые_значения_глава3.md` §3.1, происхождение «пропорция»: напечатанное, умноженное на коэффициент цели). "
                        "Столбцы «вид (а)/(б)» у строк В — напечатанное и цель.", t19,
                        "## 5. Сложность (определение раздела 10 плана Ж-341)\n\n«не записано» — источника нет.", slozh(t),
                        "## 6. Строки и даты рядов", counts_table(rs),
                        "## 7. 0,870 и 0,928 на h22 (расчёт)", claim(rs),
                        "## 8. Версии сессии LightGBM и их базы\n\n«Ворота пройдены» / «не пройдены» — результат ворот цели (одно открытие); версии между собой по full не сравниваются.", session_table(rs),
                        "## 9. Итоговые версии сессии 04.12\n\nЦель — М17 full (QLIKE шкалы О, годы даты 2017–2025); «по годам (а)» — среднее девяти годовых М17; 2019 — строки 2019 года ряда full (определение А), "
                        "цель теста 2019 — «итог» таблицы 3.5 (`Целевые_значения_глава3.md`); сложность — раздел 5. Номер открытия — порядковый номер открытия full за сессию. "
                        "Версии между собой по full не сравниваются: каждая — своё одно открытие.", final_table(rs, t),
                        f"## 10. Сверка\n\nСтрок сверки: {len(sv)}; не ok: {len(bad)}. Подробно — `ITOG_SVERKA.csv`; файлы и sha — `ITOG_FILES.csv`.\n"]
                       + ([final.sections(rs, t, fin, ust["note11"] if ust else "") + "\n"] if fin is not None else [])
                       + ([ust["md"] + "\n"] if ust and fin is not None else []))
