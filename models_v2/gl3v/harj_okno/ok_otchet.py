"""HARJ-OKNO: текст `OKNO.md` из таблиц (числа не вписываются вручную; первая строка — вывод). Строки таблиц — не шире 60 знаков (проверка при сборке). Абзац для 2.2.2 и ответ на замечание не пишутся (дирижёр)."""
from __future__ import annotations

import pandas as pd

from . import ok_spec as S, ok_tablicy as TB
from .ok_sverka import fmt, sverka

HS = S.HORIZONS
WIDTH = 60
PNAME = {"A": "до 2025", "B": "до 03.02.2026"}  # метки `A`, `B` в csv — технические ключи; в тексте периоды называются так


def num(x: float, nd: int = 6) -> str:
    return "—" if pd.isna(x) else f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def table(head: str, cell, fmtcols=HS) -> list:
    """Строки окон × три горизонта; `cell(wid, h)` — текст ячейки."""
    cols = [f"h{h}" for h in fmtcols]
    rows = [[S.label(w) + ("*" if w == S.BASE else "")] + [cell(w, h) for h in fmtcols] for w in S.IDS]
    wid = [max(len(str(r[i])) for r in [[head] + cols] + rows) for i in range(len(cols) + 1)]
    line = lambda r: "| " + " | ".join(str(c).ljust(wid[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    out = [line([head] + cols), "|" + "|".join("-" * (w + 2) for w in wid) + "|"] + [line(r) for r in rows]
    if max(len(x) for x in out) > WIDTH:
        raise ValueError(f"таблица «{head}» шире {WIDTH} знаков: {max(len(x) for x in out)}")
    return out + [""]


def pick(df: pd.DataFrame, col: str, **kw) -> float:
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return float(df[m][col].iloc[0])


def head_line(M: pd.DataFrame, ver: list) -> str:
    d = lambda w, h: fmt(pick(M, "otkl_ot_bazy_pct", okno=w, h=h, period="A"))  # noqa: E731
    n = sum(v[1] == "подтвердилось" for v in ver)
    return ("Вывод: М17 (2017–2025) к базовому OK.W55: окно 1 год " + " / ".join(d("OK.W1", h) for h in HS) + " %, окно 2 года " + " / ".join(d("OK.W2", h) for h in HS) + " %, расширяющееся "
            + " / ".join(d("OK.RAS", h) for h in HS) + f" % (h1 / h5 / h22); ожиданий карточки подтвердилось {n} из 5.")


def build(T: dict, ctrl: dict) -> str:
    """T — таблицы {'m17','goda','tikery','t2019','dm','pary'} (DataFrame); ctrl — {'k11': число контролей K11.Jl15 побитно, 'pod_sha': sha256 POD/SCHET.json}."""
    M, G, TT, DM, PZ, TK = T["m17"], T["goda"], T["t2019"], T["dm"], T["pary"], T["tikery"]
    ver = sverka(M, DM, G, TT)
    L = [head_line(M, ver), "", "Справочная таблица чувствительности K11.Jl15 к окну оценки по карточке `KARTOCHKA.md` (записана до счёта). Это не отбор: базовая остаётся K11.Jl15 (OK.W55 = она, побитно), счётчики отбора не растут.",
         "Таблицы — не шире 60 знаков; числа — QLIKE (М17), проценты — к базовому; `*` — базовая.", "", STATUS_LINE, "",
         "## 1. Что считалось", "",
         "- Окна: 1; 1,5; 2; 3; 4; 5,5 года; расширяющееся с 09.06.2014. Остальное как у K11.Jl15 (форма 0,625; скачки J, лаги 1 и 5; переоценка раз в год).",
         f"- Порог допуска — {S.N_MIN_OKNO} пар на бумагу и якорь (отступление карточки; у движка 250); движок `harj_pod` не правился.",
         "- Правило якоря: модель года Y учится на парах с датой не позже 31.12.(Y−2) и целью, закрытой до 01.01.Y (`pd_dvizhok`); окно считается от этой границы.",
         "- Поэтому «окно 1 год» для прогнозов 2022 года — данные 2020 года, а у короткого окна сдвиг внутри года не виден.",
         "- Период «до 2025» — дата прогноза 2017–2025 (в csv, столбец `period`: метка `A`). Период «до 03.02.2026» — он же плюс январь–февраль 2026, дата цели не позже 03.02.2026 (метка `B`). Метки `A` и `B` — только технические ключи csv; в тексте периоды называются «до 2025» и «до 03.02.2026».",
         "- Буква «Б» в проекте — только чтение Б (чат XGBoost, `ITOG2/ITOG.md`); все числа этого файла — в каноническом чтении А.",
         "- Среднее по годам — среднее девяти годовых М17 2017–2025; неполный 2026 год в него не входит и идёт отдельной строкой.",
         "- Замены: доля = замены / все строки ряда (включая rv ≤ 0), как в `ITOG.md` и `GLAVA3.md`.",
         f"- Контроль: OK.W55 побитно равен K11.Jl15 (full и тест 2019, h1, h5, h22): {ctrl['k11']} из 6 рядов.", ""]
    same = TB.same_as_expanding(G, PZ)
    L += ["**Окно базовой и расширяющееся.** " + same[0]] + same[1:]
    L += ["## 2. М17 по окнам", "", "Период до 2025:", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="A")))
    L += ["Период до 03.02.2026:", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="B")))
    L += ["К базовому, %, период до 2025:", ""] + table("окно", lambda w, h: fmt(pick(M, "otkl_ot_bazy_pct", okno=w, h=h, period="A"), 2))
    L += ["К базовому, %, период до 03.02.2026:", ""] + table("окно", lambda w, h: fmt(pick(M, "otkl_ot_bazy_pct", okno=w, h=h, period="B"), 2))
    L += ["Среднее по годам (девять лет 2017–2025; 2026 не входит; одно число на оба периода):", ""] + table("окно", lambda w, h: num(pick(M, "m17_sred_godovykh", okno=w, h=h, period="A")))
    L += ["## 3. Январь–февраль 2026 (отдельно)", "", "М17 только по строкам 2026 (дата цели не позже 03.02.2026):", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="2026")))
    n26 = [int(pick(M, "n_strok", okno=S.BASE, h=h, period="2026")) for h in HS]
    d26 = [int(pick(M, "n_dat", okno=S.BASE, h=h, period="2026")) for h in HS]
    L += [f"Дат прогноза у базового: {d26[0]} / {d26[1]} / {d26[2]}; строк {n26[0]} / {n26[1]} / {n26[2]} (h1 / h5 / h22). Это по сути январь: февральские даты есть только у h1 (цель не позже 03.02.2026).", ""]
    for y in (2020, 2022):
        L += [f"## 4.{1 if y == 2020 else 2}. Год {y}: М17 года", ""] + table("окно", lambda w, h, y=y: num(pick(G, "m17_goda", okno=w, h=h, god=y)))
    L += ["## 5. Тест 2019 (отдельный прогон)", "", "М17 теста 2019:", ""] + table("окно", lambda w, h: num(pick(TT, "m17_test2019", okno=w, h=h)))
    L += ["К базовому, %:", ""] + table("окно", lambda w, h: fmt(pick(TT, "otkl_ot_bazy_pct", okno=w, h=h), 2))
    L += ["Пар на бумагу в обучении (мин / медиана):", ""] + table("окно", lambda w, h: f"{int(pick(TT, 'n_par_min', okno=w, h=h))}/{pick(TT, 'n_par_med', okno=w, h=h):.0f}")
    L += ["Границы обучения (h1; у h5 и h22 — в `OKNO_T2019.csv`):", ""] + date_table(TT)
    L += ["## 6. Тест Дибольда — Мариано против OK.W55", "", "Знак: статистика > 0 — окно лучше базового. Варианты: «карточка» (d_t — среднее по бумагам, лаг h − 1, HLN) и «проект» (`stat/core.py`, Ж-314 (45)); p — двусторонний.", ""] + dm_notes(DM)
    for var in ("карточка", "проект"):
        for p in ("A", "B"):
            L += [f"Вариант «{var}», период {PNAME[p]}: статистика с поправкой HLN", ""] + dm_table(DM, var, p, "dm_hln", lambda x: fmt(x, 2))
            L += [f"Вариант «{var}», период {PNAME[p]}: p", ""] + dm_table(DM, var, p, "p2", lambda x: num(x, 4))
    L += ["Бумаг из 17: значимо лучше / значимо хуже базового (вариант карточки, по бумаге; уровень 5 %, без поправки на множественность):", ""]
    for p in ("A", "B"):
        L += [f"Период {PNAME[p]}:", ""] + dm_table(DM, "карточка", p, None, None)
    L += ["## 7. Замены фильтром и пары на регрессию", "", "Доля замен, %, период до 2025:", ""] + table("окно", lambda w, h: num(pick(M, "dolya_zamen_pct", okno=w, h=h, period="A"), 2))
    L += ["Число замен, период до 2025:", ""] + table("окно", lambda w, h: str(int(pick(M, "n_zamen", okno=w, h=h, period="A"))))
    L += ["Доля замен, %, период до 03.02.2026:", ""] + table("окно", lambda w, h: num(pick(M, "dolya_zamen_pct", okno=w, h=h, period="B"), 2))
    L += ["Пар на регрессию (мин / медиана), период до 2025:", ""] + table("окно", lambda w, h: f"{int(pick(M, 'n_par_min', okno=w, h=h, period='A'))}/{pick(M, 'n_par_med', okno=w, h=h, period='A'):.0f}")
    L += ["М17 без замен фильтром (справочно), период до 2025:", ""] + table("окно", lambda w, h: num(pick(M, "m17_bez_zamen", okno=w, h=h, period="A")))
    L += ["OK.W1 по годам: пар на регрессию (мин) / доля замен, %:", ""] + w1_years(PZ)
    L += ["## 8. Сверка с пятью ожиданиями карточки", "", "Правила сверки записаны в `GATES.md` до счёта; период до 2025. «Ниже» и «выше» — о значении М17: ниже — потеря меньше, окно лучше базового.", ""]
    for i, st, bad, det in ver:
        L += [f"{i}. Ожидали: {EXPECT[i - 1]}", f"   Итог: {st}" + (": " + "; ".join(bad) if bad else "")] + [f"   - {x}" for x in det]
    L += ["", "## 9. Окно × год и окно × бумага (QLIKE, три горизонта)", "",
          "Блок 7 просит QLIKE на h1, h5, h22 по бумагам и по годам: полные таблицы (М17 года по окнам; QLIKE бумаги по окнам) — ниже; сами числа — `OKNO_GODA.csv`, `OKNO_TIKERY.csv`. Окна — в годах, расширяющееся — «расш.»; `*` — базовая (5,5 года).", "",
          "### 9.1. По годам", ""] + TB.years_tables(G)
    L += ["### 9.2. По бумагам", ""] + TB.tickers_tables(TK, "qlike_A", "до 2025") + TB.tickers_tables(TK, "qlike_B", "до 03.02.2026")
    L += ["## 10. Файлы", "", "`OKNO_M17.csv`, `OKNO_GODA.csv`, `OKNO_TIKERY.csv`, `OKNO_T2019.csv`, `OKNO_DM.csv`, `OKNO_PARY_ZAMENY.csv`, `SCHET_OKNO.json`; ряды — `data/regen/gl3v/HARJ/OKNO/`.",
          "Пересчёт и сверка: `python3 -m models_v2.gl3v.harj_okno --all` / `--check`.",
          "Абзац об окне оценки для раздела 2.2.2 и ответ на замечание (тексты дирижёра): `docs/plany/harj/OKNO/OTVET.md`, разделы 1 и 2; тот же текст — в `ITOG2/ITOG.md`, раздел 1.", ""]
    return "\n".join(L)


STATUS_LINE = S.STATUS.removeprefix("# ")[:1].upper() + S.STATUS.removeprefix("# ")[1:]  # не `.capitalize()`: он делает «k11.jl15» из «K11.Jl15»

EXPECT = ("короткие окна (1–2 года) хуже базового по М17 на всех горизонтах, разрыв растёт с горизонтом; тест Дибольда — Мариано на h1 значимо хуже у окон 1 и 1,5 года.",
          "в 2020 и 2022 годах короткое окно не лучше базового (модель года Y учится на данных до конца Y−2, сдвиг внутри года не виден при любом окне).",
          "тест 2019: окна 1–2 года хуже базового (обучение только 2016–2017 или 2017 год).",
          "расширяющееся окно: М17 на h1 ниже базового на 3–8 %, на h5 и h22 — на 2–6 %; значимость разности по тесту на уровне М17 сомнительна (дисперсию задаёт 2022 год).",
          "доля замен фильтром у окна 1 год в несколько раз (не меньше чем вдвое) выше, чем у базового.")


def dm_notes(DM: pd.DataFrame) -> list:
    """Как устроены два варианта теста: лаги, односторонность p проекта, автокорреляция d_t и зависимость вывода от лага (числа — из `OKNO_DM.csv`)."""
    lag = lambda var: " / ".join(str(int(pick(DM, "lag", okno="OK.RAS", h=h, period="A", variant=var))) for h in HS)  # noqa: E731
    r = lambda h, c, var="карточка": pick(DM, c, okno="OK.RAS", h=h, period="A", variant=var)  # noqa: E731
    return [f"- Лаги ядра Ньюи — Уэста (h1 / h5 / h22): «карточка» — {lag('карточка')} (h − 1); «проект» — {lag('проект')} (h − 1 + ⌈4·(T/100)^(2/9)⌉).",
            "- В этом отчёте p двусторонний у обоих вариантов; родной p проекта односторонний (H1: окно лучше), он — в `OKNO_DM.csv`, столбец `p1_proekt`.",
            f"- Ряд d_t автокоррелирован: у расширяющегося окна против базового на h1 ACF(1) = {fmt(r(1, 'acf1'), 2)} («карточка»). Поэтому вывод зависит от лага: с лагом «карточки» статистика {fmt(r(1, 'dm_hln'), 2)} (p {num(r(1, 'p2'), 3)}), "
            f"с лагом «проекта» — {fmt(r(1, 'dm_hln_lag_proekta'), 2)} (p {num(r(1, 'p2_lag_proekta'), 3)}); на h5: {fmt(r(5, 'dm_hln'), 2)} (p {num(r(5, 'p2'), 3)}) и {fmt(r(5, 'dm_hln_lag_proekta'), 2)} (p {num(r(5, 'p2_lag_proekta'), 3)}).", ""]


def date_table(TT: pd.DataFrame) -> list:
    rows = [[S.label(w) + ("*" if w == S.BASE else "")] + [str(TT[(TT["okno"] == w) & (TT["h"] == 1)][c].iloc[0]) for c in ("obuchenie_ot", "obuchenie_do", "cel_do")] for w in S.IDS]
    head = ["окно", "от", "до", "цель до"]
    wid = [max(len(r[i]) for r in [head] + rows) for i in range(4)]
    line = lambda r: "| " + " | ".join(c.ljust(wid[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    return [line(head), "|" + "|".join("-" * (w + 2) for w in wid) + "|"] + [line(r) for r in rows] + [""]


def dm_table(DM: pd.DataFrame, var: str, p: str, col, f) -> list:
    if col is None:
        return table("окно", lambda w, h: "—" if w == S.BASE else f"{int(pick(DM, 'n_bumag_luchshe', okno=w, h=h, period=p, variant=var))}/{int(pick(DM, 'n_bumag_huzhe', okno=w, h=h, period=p, variant=var))}")
    return table("окно", lambda w, h: "—" if w == S.BASE else f(pick(DM, col, okno=w, h=h, period=p, variant=var)))


def w1_years(PZ: pd.DataFrame) -> list:
    d = PZ[(PZ["okno"] == "OK.W1") & (PZ["scope"].isin(["full", "y2026"]))]
    ys = sorted(d["god"].unique())
    cols = [f"h{h}" for h in HS]
    rows = []
    for y in ys:
        r = [str(y)]
        for h in HS:
            g = d[(d["h"] == h) & (d["god"] == y)]
            r.append(f"{int(g['n_par'].min())}/" + f"{100 * g['n_zamen'].sum() / g['n_strok'].sum():.1f}".replace(".", ","))
        rows.append(r)
    wid = [max(len(r[i]) for r in [["год"] + cols] + rows) for i in range(4)]
    line = lambda r: "| " + " | ".join(c.ljust(wid[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    return [line(["год"] + cols), "|" + "|".join("-" * (w + 2) for w in wid) + "|"] + [line(r) for r in rows] + [""]
