"""W8_X: отчёт `W8_REPORT.md` — генерируется ТОЛЬКО из таблиц W8_MAIN / W8_CELLS / W8_YEARS / W8_DIST / W8_DX (никаких вписанных чисел: № 125, 151, 158). Чистая функция, ничего не пишет.
`render(tabs) -> str`: (1) пять уровней Ж-283 п. 4; (2) главные строки; (3) семейство и справочные; далее — `w8x_doc2` (день 24.02.2022, 2023–2025, диагностики команд, рекорд, оговорки).
«Подтверждено» — только при Δ < 0, p Холма (N ключа своей команды) < 0,05 и p SPA < 0,05 (`ac_eval_tab.verdict`); Δ разных строк не складываются."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import w6dx_doc as W
from models_v2.s18 import w8x_doc2 as D2

f, md = W.f, W.md
LEVELS = ("техническая корректность", "номинальное преимущество (исходные p)", "добавочная польза компонента (главные строки)", "подтверждение после поиска (скорректированные p)", "независимая проверка на новых данных")
NAMES = {"K2": "XGBoost", "K3": "LightGBM", "W4-O1a": "A/K 50/50"}
CAVEAT = "на изученной истории, после просмотра Q1/Q2/Q1L/Q2L; не независимое подтверждение"


def nm(r) -> str:
    return "%s против %s" % (NAMES.get(r.series, r.series), NAMES.get(r.base, r.base))


def word(r) -> str:
    """Формулировка главной строки по условию: «подтверждено» только при Δ < 0, p Холма < 0,05 и p SPA < 0,05."""
    if not r.delta_pct < 0:
        return "пользы не показала (Δ ≥ 0)"
    if "; подтверждено" in r.verdict:
        return "подтверждено (p Холма N < 0,05 и p SPA < 0,05) — %s" % CAVEAT
    if r.p_dm < 0.05:
        return "номинально (исходное p DM < 0,05); после поправки на поиск не подтверждено"
    return "численно лучше, номинально не значимо (p DM ≥ 0,05)"


def mains(t: pd.DataFrame) -> pd.DataFrame:
    return t[t["kind"] == "main"]


def _l1(t: pd.DataFrame) -> str:
    m = mains(t)
    ok = [r for r in m.itertuples() if r.ident == "да"]
    no = ["%s (%s)" % (r.hypothesis, r.ident) for r in m.itertuples() if r.ident != "да"]
    return ("Главные строки (%d) построены той же функцией, что справочные строки оценщика; побитно равны строке `ref|h|b` `EVAL_STATS.csv`: %d; без такой строки или иначе: %s. Ключи оценки и `w1_eval --check` — условие записи (при расхождении запись отказана). "
            "Проверки команд (`w1_reg --check`, допуски) — вне этой таблицы." % (len(m), len(ok), "; ".join(no) if no else "нет"))


def _l2(t: pd.DataFrame) -> str:
    return " ".join("%s (%s): Δ = %s %%, p DM %s — номинально %s." % (r.hypothesis, nm(r), f(r.delta_pct, 3), f(r.p_dm, 4), r.nominal) for r in mains(t).itertuples()) + " Исходные p не выдаются за подтверждение после поиска."


def _l4(t: pd.DataFrame) -> str:
    ok = t[t["kind"].isin(["main", "family"]) & t["verdict"].str.contains("; подтверждено", na=False)]
    if ok.empty:
        r = t[t["kind"].isin(["main", "family"])].sort_values("p_holm_N").iloc[0]
        return "После поправки на поиск (Холм, N ключа своей команды) подтверждения нет: минимальное p Холма = %s (%s, %s)." % (f(r.p_holm_N, 4), r.hypothesis, nm(r))
    return "Подтверждено (Δ < 0, p Холма < 0,05, p SPA < 0,05): " + "; ".join("%s: p = %s" % (r.hypothesis, f(r.p_holm_N, 4)) for r in ok.itertuples()) + " (%s)." % CAVEAT


def _tab(rows) -> str:
    head = ["строка", "ряд против базы", "QLIKE ряда", "QLIKE базы", "Δ %", "90 %", "p DM", "p DM лаг 5", "p бутстрапа", "p SPA", "p скорр.", "N", "номинально"]
    return md(head, [[D2.esc(r.hypothesis), nm(r), f(r.qlike_h, 6), f(r.qlike_b, 6), f(r.delta_pct, 3), "[%s; %s]" % (f(r.lo90, 3), f(r.hi90, 3)), f(r.p_dm, 4), f(r.p_dm_lag5, 4), f(r.p_boot, 4),
                     f(r.p_spa_c, 4), f(r.p_holm_N, 4), "—" if pd.isna(r.n_holm) else int(r.n_holm), r.nominal] for r in rows.itertuples()])


def _main(t: pd.DataFrame) -> str:
    m = mains(t)
    s = "".join("- **%s** (%s): %s.\n" % (r.hypothesis, nm(r), word(r)) for r in m.itertuples())
    return _tab(m) + "\nИсходное и скорректированное p — раздельно. Главная строка — «новый ряд против сохранённого канала», p Холма = min(1, N·p DM) с N из ключа регистрации своей команды; в Холм волны (m = 6) она не входит.\n\n" + s


def _fam(t: pd.DataFrame) -> str:
    out = []
    for x, name in (("S", "S — закрепление уровня"), ("U", "U — поправка поверх A"), ("T", "T — форма ранга 1")):
        g = t[t["team"] == x]
        out.append("### %s\n\nСемейство (Холм N оценщика):\n\n%s\nСправочные строки (Бонферрони N = %d, сравнения, не механизм; «подтверждено» — Δ < 0 и Бонферрони < 0,05):\n\n%s"
                   % (name, _tab(g[g["kind"] == "family"]), int(g[g["kind"] == "reference"]["n_holm"].iloc[0]), _tab(g[g["kind"] == "reference"])))
    return "\n".join(out)


def render(tabs: dict) -> str:
    t = tabs["W8_MAIN"]
    n = int(t["n"].max())
    txt = ["# W8 — главные строки и диагностика (Ж-284, Ж-285)\n",
           "Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории; исследовательское продолжение после просмотра Q1/Q2/Q1L/Q2L, не независимое подтверждение; основная оценка — все n = %d дат, 24.02.2022 не удалена; "
           "S-RCK и W1-A не заменяются; победитель волны не называется; нововведения S, T, U не сочетаются, проценты разных строк не складываются." % n,
           "Метрика: QLIKE = среднее дневных потерь l = RV/F − ln(RV/F) − 1; Δ в % QLIKE базы, минус — ряд лучше; бутстрап B = 10 000, блок 20, seed 0.\n", "## 1. Пять уровней (Ж-283 п. 4)\n",
           "1. **%s.** %s" % (LEVELS[0], _l1(t)), "2. **%s.** %s" % (LEVELS[1], _l2(t)), "3. **%s.** %s" % (LEVELS[2], " ".join("%s — %s." % (r.hypothesis, word(r)) for r in mains(t).itertuples())),
           "4. **%s.** %s" % (LEVELS[3], _l4(t)), "5. **%s.** Не проводилась (независимая проверка возможна только на датах после 2026-11-10).\n" % LEVELS[4],
           "## 2. Главные строки\n", _main(t), "## 3. Семейство и справочные строки (`W8_MAIN.csv`)\n", _fam(t)]
    return "\n".join(txt + D2.render2(tabs))
