"""HARJ H5: текст REZULTAT.md. Первая строка — выбранная ступень, её М17 full и попадание в коридор; дальше лестница, коридор, разложение, годы, контроли, реестр, отступления.
Все числа читаются из таблиц и кадров (`out`, `rows`), ничего не вписано рукой."""
from __future__ import annotations

import pandas as pd

from . import metrics, out as O, spec as S

DEVIATIONS = [
    "Тесты написаны автором кода (карточка требует иного исполнителя): независимая проверка — отдельным шагом, не здесь.",
    "Формы 1а и 1б включены в выбор по умолчанию вопроса В1 карточки (ответа владельца нет): они записаны до счёта и так же каноничны, как ln.",
    "Пары (id, h = 5) зарегистрированы со scope = dev: единица N — пара; full открывался только как ворота выбранной ступени и справочно.",
    "Ступень 6 (точная `T1c10.E1` + КЛ1, k = 1) не регистрировалась и не пересчитывалась: ряд читается; её число full читается после записи выбора (если выбор не она сама).",
    "Окно full — определение проекта: цели пар поздних дат 2025 года лежат в январе 2026 (tp ≤ 12.01.2026); сверх определения проекта данные 2026 не читались, значения с датами 2026 не печатаются.",
    "Блок «путь» разложения повторён только на full: у прежней точной без КЛ нет ряда dev.",
]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def first_line(rows: list, sel: str | None) -> str:
    r = next(x for x in rows if x["n"] == sel)
    q = r["m17_full"]
    cor = "в коридоре" if metrics.in_corridor(q) else "НЕ в коридоре"
    return f"Выбрана ступень {r['name']} ({r['id']}): М17 full = {q:.6f}, цель ≤ {S.TARGET:.3f}, запас {metrics.reserve_pct(q):.2f} %; {cor} {S.CORRIDOR[0]:.3f}–{S.CORRIDOR[1]:.3f}."


def years_block(lad, sel: str) -> list:
    out = []
    for n in dict.fromkeys([sel, "6"]):
        st, fr = S.BY_N[n], lad.final(S.BY_N[n], "full")
        y, t = metrics.yearly(fr), metrics.totals(fr)
        y19 = y.loc[2019]
        title = "выбранная" + (" = точная" if n == "6" else "") if n == sel else "точная версия (отдельной строкой)"
        out += [f"### {st.name} — {st.rid} ({title})", "",
                f"Параметров {st.param}; оценок: dev {S.estimates(st, 'dev')} ({S.anchors(st, 'dev')} якоря), full {S.estimates(st, 'full')} ({S.anchors(st, 'full')} якорей); k = {st.k}.", "",
                f"Итоги: по годам (как таблица 3.2, D1) {t['d1']:.6f}; по бумагам (среднее годовых М17_y) {t['mean_m17y']:.6f}; М17 full (бумага → все годы) {t['m17']:.6f} — три разные величины.", "",
                f"Год 2019 скользящей валидации (из ряда): по годам {y19['pooled']:.6f}, по бумагам {y19['m17y']:.6f}; цель теста 2019 = {S.GOAL_2019:.3f}. {O.t2019_line(st)}.", ""]
    return out


def rezultat(rows: list, sel: str | None, lad, tabs: dict, man: dict, vyb: dict) -> str:
    st, rz = tabs["STUPENI.csv"], tabs["RAZLOZHENIE.csv"]
    L = [first_line(rows, sel), "", f"Статус: {O.STATUS}.", f"Карточка: `docs/plany/harj/LESTNICA_SNIZU.md` (sha {man['sha']['card'][:16]}), записана до счёта; не менялась.", "",
         "## 1. Лестница h = 5", "", md(st[["№", "ступень", "параметров", "оценок_dev", "оценок_full", "k", "допущена", "М17_dev", "М17_full", "запас_к_цели_%", "в_коридоре", "выбрана", "роль_full",
                                          "замен_доля_dev_%", "замен_доля_full_%", "ожидание_карточки", "попало_в_ожидание"]]), "",
         "## 2. Коридор", ""] + O.neighbours_text(rows, sel, rz) + ["", "## 3. Разложение: вклад шагов на общих строках", "", md(rz), "",
                                                                    "## 4. Выбранная и точная версии по годам", ""] + years_block(lad, sel)
    L += ["Таблица годов — `GODA.csv`.", "", "## 5. Порядок выбора", "", f"Выбор записан в `VYBOR.md` в {vyb['time']}: ступень {vyb['n']}, М17 full {vyb['q']}; full ступеней выше выбранной считался только после этой записи.", "",
          "## 6. Контроли воспроизведения", ""] + [f"- {k}: {v}" for k, v in man["controls"].items()]
    r = man["registration"]
    L += ["", "## 7. Реестр", "", f"Пар (id, h) до регистрации {r['pairs_before']}, после {r['pairs_after']}; N программы {r['n_before']} → {r['n_after']}; время регистрации {r['time']}; ids: {', '.join(r['ids'])}.", "",
          "## 8. Отступления", ""] + [f"- {d}" for d in DEVIATIONS]
    return "\n".join(L) + "\n"
