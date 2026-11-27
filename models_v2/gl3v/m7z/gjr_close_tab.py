"""Текст отчёта GJR_REPORT.md из таблиц `gjr_close.build()` — все числа берутся из таблиц, вручную не вписываются."""
from __future__ import annotations

import pandas as pd

NAMES = {"main": "основная: прогноз вперёд + сезонность", "print": "как печатано (σ² баров дня t, свечи v2b)",
         "sig2t": "σ² баров дня t (M7, все бары)", "noirao": "как печатано, бар IRAO исключён из подгонки",
         "v2b_file": "печатный файл v2b", "harj_k0": "HAR-J К0 (база)"}
HS = (1, 5, 22)


def f4(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.4f}"


def md(rows: list, head: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main_tables(A: pd.DataFrame) -> str:
    out = []
    for win, g in A.groupby("window", sort=False):
        rows = []
        for s in g["series"].unique():
            r = [NAMES[s]]
            for h in HS:
                x = g[(g["series"] == s) & (g["h"] == h)].iloc[0]
                r += [f4(x["m17"]), f4(x["d1"])]
            rows.append(r)
        keys = "; ".join(f"h={h}: общих {int(x.n_keys)} (основная {int(x.n_main)}, К0 {int(x.n_k0)})" for h in HS for x in [g[g['h'] == h].iloc[0]])
        head = ["Ряд"] + [f"{k} h={h}" for h in HS for k in ("М17", "D1")]
        out.append(f"### {win}\nКлючи (дата, бумага) после `align` (строки с RV ≤ 0 исключены у всех рядов): {keys}.\n\n" + md(rows, head))
    return "\n\n".join(out)


def robust_table(A: pd.DataFrame) -> str:
    rows = []
    for x in A.itertuples():
        if x.series == "harj_k0":
            continue
        rows.append([x.window, x.h, NAMES[x.series], f4(x.median), f"{f4(x.min)} ({x.min_ticker})", f"{f4(x.max)} ({x.max_ticker})", f4(x.std),
                     f"{int(x.n_impr)}/{int(x.n_worse)}/{int(x.n_eq)}", f"{f4(x.loto_min)}…{f4(x.loto_max)}"])
    return md(rows, ["Окно", "h", "Ряд", "Медиана 17", "Минимум", "Максимум", "СКО (ddof 1)", "лучше/хуже/равно К0", "М17 без одной бумаги"])


def crisis_table(A: pd.DataFrame) -> str:
    rows = [[x.window, x.h, NAMES[x.series], f4(x.cr_без_2020), f4(x.cr_без_2022), f4(x.cr_только_2020), f4(x.cr_только_2022)]
            for x in A.rename(columns={"cr_без 2020": "cr_без_2020", "cr_без 2022": "cr_без_2022", "cr_только 2020": "cr_только_2020",
                                       "cr_только 2022": "cr_только_2022"}).itertuples() if x.window != "тест 2019" and x.series in ("main", "harj_k0")]
    return md(rows, ["Окно", "h", "Ряд", "М17 без 2020", "М17 без 2022", "М17 только 2020", "М17 только 2022"])


def dm_table(M: pd.DataFrame) -> str:
    rows = [[x.window, x.h, x.n, x.T, f"{x.mean_diff_k0_minus_main:+.4f}", f"{x.t_nw:+.2f} (лаг {x.lag_nw})", f"{x.p1_nw:.4f}", f"{x.p2_nw:.4f}",
             f"{x.t_nw_auto:+.2f}", f"{x.t_simple:+.2f}", f"{x.t_dk:+.2f}"] for x in M.itertuples()]
    return md(rows, ["Окно", "h", "строк", "дней", "QLIKE К0 − основная", "t NW", "p (GJR лучше)", "p двусторонний", "t NW авто", "t простое", "t Дрисколл–Край"])


def steps_table(steps: dict) -> str:
    out = []
    for sc, d in steps.items():
        c = d["status"].value_counts()
        out.append(f"- {sc}: ячеек (бумага × шаг) {len(d)}; допустимо {int(c.get('ok', 0))}; отказ и продолжение прежними параметрами {int(c.get('fallback', 0))}; "
                   f"отказ без прогноза {int(c.get('none', 0))}; допустимых со второй и дальнейшей попыткой {int((d['attempt'] > 0).sum())}; "
                   f"максимум π среди допустимых {f4(d[d['status'] == 'ok']['pi'].max())}.")
    bad = steps["full"][steps["full"]["status"] != "ok"]
    rows = [[x.ticker, x.step, x.status, f4(x.pi), x.retries] for x in bad.itertuples()]
    return "\n".join(out) + "\n\nОтказные ячейки full (причина по попыткам):\n\n" + md(rows, ["Бумага", "Шаг", "Статус", "π применённых параметров", "Причины отказа"])


def irao_table(T: pd.DataFrame) -> str:
    g = T[(T["ticker"] == "IRAO") & (T["window"] == "тест 2019")]
    rows = [[NAMES[s]] + [f4(g[(g["series"] == s) & (g["h"] == h)]["qlike"].iloc[0]) for h in HS] for s in g["series"].unique()]
    return md(rows, ["Ряд", "IRAO h=1", "IRAO h=5", "IRAO h=22"])


def facts(A: pd.DataFrame, rep: pd.DataFrame) -> str:
    g = A[A["window"] == "тест 2019"]
    v = lambda s, h: float(g[(g["series"] == s) & (g["h"] == h)]["m17"].iloc[0])  # noqa: E731
    lines = [f"- Тест 2019, h = {h}: как печатано (воспроизведено) {f4(v('print', h))} → бар IRAO исключён из подгонки {f4(v('noirao', h))}; σ² баров дня t {f4(v('sig2t', h))}; "
             f"основная {f4(v('main', h))}; HAR-J К0 {f4(v('harj_k0', h))}." for h in HS]
    r = rep.set_index("h")
    lines.append("- Воспроизведение печатного ряда (шаг 2019): " + "; ".join(f"h = {h}: {int(r.loc[h, 'n_common'])} общих ключей из {int(r.loc[h, 'n_file'])}, "
                                                                          f"максимальная относительная разность {r.loc[h, 'max_rel']:.2e}" for h in HS) + ".")
    return "\n".join(lines)


def render(res: dict) -> str:
    A = res["all"]
    return "\n\n".join([
        "# GJR_REPORT — закрытие GJR-GARCH (Ж-312, лист Р1-B)",
        "Статус: исследовательский результат, разработка (dev 2017–2021) и full 2017–2025 без выбора; все числа пересобираются `python3 -m models_v2.gl3v.m7z.gjr_close --check` "
        "из рядов `data/regen/gl3v/M7/M7-GJRZ*` и HAR-J К0 (`T1-FULL-K0`). Спецификация — `GJR_CLOSE.md`; заморозка — `GJR_FREEZE.json`. "
        "Основная агрегация — М17 (среднее по 17 бумагам QLIKE бумаги); D1 — среднее годовых pooled QLIKE (исходный способ диссертации). Столбцы не смешиваются. "
        "Меньше QLIKE — лучше.",
        "## 1. Факты по тесту 2019\n" + facts(A, res["repro"]),
        "## 2. М17 и D1 по окнам\n" + main_tables(A),
        "## 3. Устойчивость: медиана, минимум, максимум, счёт бумаг против HAR-J К0, М17 без одной бумаги\n" + robust_table(A),
        "## 4. Кризисы (М17 на окне без/только 2020 и 2022)\n" + crisis_table(A),
        "## 5. DM против HAR-J К0 (положительное t — GJR лучше К0)\nОсновной — Ньюи–Уэст по дневному ряду средней разности, лаг max(h−1, 1); рядом автоматический лаг, простое по пулу и Дрисколл–Край.\n\n"
        + dm_table(res["dm"]),
        "## 6. Проверка сходимости: отказы и продолжение\n" + steps_table(res["steps"]),
        "## 7. IRAO, тест 2019 (QLIKE бумаги)\n" + irao_table(res["tick"]),
        "## 8. Что не сделано и ограничения\n"
        "- Холм и MCS по семейству не считались (один ряд против одной базы; N программы растёт на 12 пар за этот лист).\n"
        "- Ряд основной строки — продолжение прежними параметрами после отказа (см. раздел 6 и `GJR_CLOSE.md`, п. 2); ключи ячеек без прогноза исключены из всех сравнений.\n"
        "- Сессии выходного дня 2025 остаются в оценке (толкование (8)); типовой набор слотов года Y−1 не учитывает расширение расписания внутри года Y.\n"
        "- Калибровки уровня нет: смещение прогноза вперёд не исправлялось (толкование (7)).\n",
    ]) + "\n"
