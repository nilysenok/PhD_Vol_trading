"""Раздел 3, дополнения круга 2 (лист h22): П9 в единицах D1, П10 «L6 против исходной», определение цели и даты 24.02.2022, требуемая точка.
Все числа — из csv листа h22 и TSELI.csv; пометка «дополнение после счёта» — из столбца status самих csv."""
from __future__ import annotations

from . import itog_text as T
from .itog_base import Data, dec, frac_pct, md_table, pct
from .itog_s0 import row_of, version_id

H = "h22/"
P9T, P9Z, P9S, P9B = (H + n for n in ("P9_TOCHKA.csv", "P9_ZERNA.csv", "P9_SVODKA.csv", "P9_BUTSTRAP.csv"))
P10D, P10S, P10R, P10B, P8C, P8S, VER = (H + n for n in ("P10_DM.csv", "P10_SVODKA.csv", "P10_SREZY.csv", "P10_BUTSTRAP.csv", "P8_CELI.csv", "P8_SVODKA.csv", "VERDIKT.csv"))
CUT = {"without_ticker": "без бумаги", "without_year": "без года"}
QTY = {"m17": "М17", "d1": "D1"}
WLAB = {"osn": "основное", "strict": "строгое"}


def vname(s: str) -> str:
    return "исходная (печатный ряд)" if s.startswith("печатный") else s


def after_note(D: Data, rel: str) -> str:
    rows = D.table(rel)
    return D.txt(rows[0], "status") if rows else D.gap(rel, "пусто")


def holds_line(D: Data) -> str:
    p4 = D.one(VER, window="osn", id="П4")
    s = {r["item"]: r for r in D.table(P8S)}
    return (f"h22, на чём держится: доля бутстрап-выборок с М17* ≥ цели {D.fr(p4, 'value')} при пороге {D.fr(p4, 'threshold')}; "
            f"дата прогноза с наибольшим вкладом {D.txt(s.get('top_date'), 'value')} даёт {D.fr(s.get('top_share'), 'value')} М17.")


def d1_tables(D: Data) -> list[str]:
    goal = D.goal("full", 22)
    rows = []
    for r in D.table(P9T):
        m, d = D.num(r, "m17"), D.num(r, "d1")
        ok = None not in (m, d, goal)
        rows.append([vname(r["spec"]), WLAB.get(r["window"], r["window"]), D.i(r, "n_rows"), D.d(r, "m17"), D.d(r, "d1"),
                     T.reach_both(m, d, goal) if ok else "?"])
    out = md_table(["версия", "окно", "строк", "М17", "D1", "цель"], rows) + ["", "D1 по зёрнам L6 (основное окно):", ""]
    seeds = [r for r in D.table(P9Z) if r["window"] == "osn"]
    out += md_table(["зерно", "М17", "D1", "цель по годам (D1)"], [[r["seed"], D.d(r, "m17"), D.d(r, "d1"), T.reach(D.num(r, "d1"), goal) if D.num(r, "d1") else "?"] for r in seeds])
    return out


def slice_table(D: Data) -> list[str]:
    rows = []
    for r in D.table(P9S):
        ok = f"{D.i(r, 'n_ok')} из {D.i(r, 'n')}" if (r.get("n_ok") or "").strip() else "—"
        rows.append([vname(r["spec"]), CUT.get(r["kind"], r["kind"]), QTY.get(r["quantity"], r["quantity"]), f"{D.d(r, 'min')} ({r['min_key']})", f"{D.d(r, 'max')} ({r['max_key']})", ok])
    return md_table(["версия", "срез", "величина", "наименьшее (ключ)", "наибольшее (ключ)", "≤ цели"], rows)


def boot9_table(D: Data) -> list[str]:
    rows = [[vname(r["spec"]), r["stat"], r["block"], r["B"], r["seed"], D.fr(r, "share_ge"), D.d(r, "p05"), D.d(r, "p50"), D.d(r, "p95")] for r in D.table(P9B)]
    return md_table(["версия", "статистика", "блок", "выборок", "seed", "доля выборок ≥ цели", "p05", "p50", "p95"], rows)


def needed_block(D: Data) -> list[str]:
    ver = version_id(D, row_of(D, "cur", 22))
    rows = []
    for r in D.find(P9B, spec=ver):
        x = D.num(r, "needed_vs_goal_pct")
        rows.append([r["stat"], D.d(r, "point"), D.fr(r, "max_share"), D.d(r, "needed_point"), T.goal_rel(x) if x is not None else "?"])
    out = md_table(["статистика", "точка сейчас", "порог доли (П4)", "нужная точка", "нужная точка относительно цели"], rows)
    return out + ["", "Нужная точка — при той же форме разброса выборок, чтобы доля выборок с результатом не ниже цели стала не выше порога П4."]


def p10_lines(D: Data) -> list[str]:
    dm = D.table(P10D)[:1]
    s = {r["item"]: r for r in D.table(P10S)}
    r = dm[0] if dm else None
    p2 = D.num(r, "p_two")
    out = [f"- Разница L6 к исходной (full, {D.i(r, 'n_rows')} строк, T = {D.i(r, 'T')}, лаг {D.i(r, 'lag')}): М17 {D.d(r, 'm17_a')} против {D.d(r, 'm17_b')}, "
           f"{D.pc(r, 'delta_pct', 2, True)} по М17 и {pct(D.num(s.get('delta_d1_pct'), 'value'), 2, True)} по D1; DM (HLN) {D.d(r, 'dm_hln', 3)}; "
           f"p односторонний (L6 лучше) {D.p(r, 'p_one')}, двусторонний {D.p(r, 'p_two')}; различие {T.diff_word(p2) if p2 is not None else '?'} (p двуст. {T.p_mark(p2) if p2 is not None else '?'}); "
           "без поправки на множественность."]
    for key, what in (("n_negative_tick_m17", "знак Δ М17 отрицателен без бумаги"), ("n_negative_year_m17", "знак Δ М17 отрицателен без года"),
                      ("n_negative_tick_d1", "знак Δ D1 отрицателен без бумаги"), ("n_negative_year_d1", "знак Δ D1 отрицателен без года")):
        n = key.replace("n_negative_", "n_")
        out.append("- " + T.count_phrase(int(D.num(s.get(key), "value") or 0), int(D.num(s.get(n), "value") or 0), what) + ".")
    rows = D.table(P10R)
    for kind, label in (("without_ticker", "бумагу"), ("without_year", "год")):
        sub = [x for x in rows if x["kind"] == kind and x["measure"] == "m17_without"]
        if sub:
            lo, hi = min(sub, key=lambda x: float(x["delta_pct"])), max(sub, key=lambda x: float(x["delta_pct"]))
            out.append(f"- Δ М17 без одной бумаги/года (убрать {label}): от {pct(float(lo['delta_pct']), 2, True)} ({lo['key']}) до {pct(float(hi['delta_pct']), 2, True)} ({hi['key']}).")
    out.append("- По своим потерям L6 лучше исходной по бумагам: " + f"{D.i(s.get('n_negative_tick_own'), 'value')} из {D.i(s.get('n_tick_own'), 'value')}; "
               f"по годам (пулом): {D.i(s.get('n_negative_year_own'), 'value')} из {D.i(s.get('n_year_own'), 'value')}.")
    out.append(f"- Цель {dec(D.goal('full', 22) or 0, 3)} относительно печатного D1 исходной: {pct(D.num(s.get('goal_over_d1_orig_pct'), 'value'), 2, True)} (снижение печатного D1 до цели).")
    return out


def p10_boot(D: Data) -> list[str]:
    rows = [[r["stat"], r["block"], r["B"], r["seed"], D.fr(r, "share_not_better"), D.pc(r, "p05", 2, True), D.pc(r, "p50", 2, True), D.pc(r, "p95", 2, True)] for r in D.table(P10B)]
    return md_table(["статистика", "блок", "выборок", "seed", "доля выборок «L6 не ниже исходной»", "Δ% p05", "Δ% p50", "Δ% p95"], rows)


def goal_def_block(D: Data) -> list[str]:
    s = {r["item"]: r for r in D.table(P8C)}
    cov = s.get("covers_dates")
    win = s.get("target_in_window_dates")
    win_note = D.txt(win, "note")
    head, _, dates = win_note.partition(": ")
    out = [f"- Определение цели h22: `{D.txt(s.get('target_definition'), 'value')}`; {D.txt(s.get('target_definition'), 'note')}.",
           f"- Сверка ряда L6 с панелью: {D.i(s.get('target_check_equal_y'), 'value')} из {D.i(s.get('target_check_compared'), 'value')} строк совпали побитно с RV дня t+h; "
           f"со средним RV за h следующих дней — {D.i(s.get('target_check_equal_yc'), 'value')}.",
           f"- {head[0].upper() + head[1:]}: {D.i(win, 'value')} ({dates}); {D.i(s.get('target_in_window_rows'), 'value')} строк, {D.fr(s.get('target_in_window_share'), 'value', 1)} М17.",
           f"- {D.txt(cov, 'note')[:1].upper()}{D.txt(cov, 'note')[1:]}: {D.i(cov, 'value')} дат, {D.i(s.get('covers_rows'), 'value')} строк, {D.fr(s.get('covers_share'), 'value', 1)} М17; "
           f"из них {D.txt(s.get('covers_top_date'), 'value')} — {D.fr(s.get('covers_top_share'), 'value', 1)}, остальные {D.i(s.get('covers_rest_dates'), 'value')} дат — {D.fr(s.get('covers_rest_share'), 'value', 1)}."]
    return out


def circle2_blocks(D: Data) -> list[str]:
    note = after_note(D, P9T)
    out = ["### 3.9. В единицах D1 (П9): L6 и исходная рядом", "", f"Пометка листа: {note}.", ""] + d1_tables(D)
    out += ["", "Срезы «без бумаги» и «без года» (для среза «без года» число ≤ цели не считается):", ""] + slice_table(D)
    out += ["", "Бутстрап (блок, seed и число выборок — как в П4):", ""] + boot9_table(D)
    out += ["", "#### Требуемая точка для порога П4", ""] + needed_block(D)
    out += ["", "#### L6 против исходной (П10)", "", f"Пометка листа: {after_note(D, P10D)}.", ""] + p10_lines(D) + [""] + p10_boot(D)
    out += ["", "#### Определение цели h22 и даты, накрывающие 2022-02-24 (П8)", "", f"Пометка листа: {after_note(D, P8C)}.", ""] + goal_def_block(D)
    return out
