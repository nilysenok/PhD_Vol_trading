"""HARJ-OKNO2: текст `OKNO2.md` из таблиц (числа не вписываются вручную; первая строка — вывод; строки таблиц — не шире 60 знаков, проверка при сборке). Текстов для диссертации здесь нет."""
from __future__ import annotations

import pandas as pd

from . import o2_spec as S, o2_tablicy as TB
from .o2_sverka import short_verdict, sverka
from .o2_tablicy import HS, fmt, num, pick, render, table

PNAME = {"A": "до 2025", "B": "до 03.02.2026"}  # метки `A`, `B` в csv — технические ключи
EXPECT = ("окна 1–2 года хуже базового по М17 2017–2025 на всех горизонтах (на 10–40 %); на h5 значимо в обоих вариантах теста.",
          "тест 2019: окна 1–2 года лучше базового на 2–9 %.",
          "расширяющееся окно лучше базового на 3–8 % на h5 и h22; на h1 знак не предсказывается; значимость зависит от варианта теста.",
          "окно 62 месяца отличается от расширяющегося с года прогноза 2022 (возможна малая разница уже в 2021).",
          "при окне 1 год доля замен фильтром в несколько раз выше, чем у базового.")
STATUS_LINE = S.STATUS.removeprefix("# ")[:1].upper() + S.STATUS.removeprefix("# ")[1:]


def pct(M, col, w, h, p="A", nd=2) -> str:
    return fmt(pick(M, col, okno=w, h=h, period=p), nd)


def head_line(M, ver) -> str:
    d = lambda w, h: pct(M, "otkl_ot_bazy_pct", w, h, nd=1)  # noqa: E731
    return ("Вывод: М17 (2017–2025) к базовой O2.W62 (62 месяца): окно 1 год " + " / ".join(d("O2.W12", h) for h in HS) + " %, окно 2 года " + " / ".join(d("O2.W24", h) for h in HS) + " %, расширяющееся "
            + " / ".join(d("O2.RAS", h) for h in HS) + f" % (h1 / h5 / h22); ожиданий карточки сбылось {sum(v[1] == 'сбылось' for v in ver)} из 5.")


def dm_tables(DM: pd.DataFrame) -> list:
    """Тест Дибольда — Мариано против O2.W62: по варианту и периоду — статистика HLN, p, p Холма, ACF(1) ряда разностей; строка базовой — «—»."""
    L = []
    for var in ("карточка", "проект"):
        for p in ("A", "B"):
            for title, col, f in (("статистика с поправкой HLN", "dm_hln", lambda x: fmt(x, 2)), ("p (двусторонний)", "p2", lambda x: num(x, 4)), ("p Холма (шесть окон внутри h)", "p2_holm", lambda x: num(x, 4)), ("ACF(1) ряда разностей", "acf1", lambda x: fmt(x, 2))):
                L += [f"Вариант «{var}», период {PNAME[p]}: {title}", ""] + table("окно", lambda w, h, col=col, f=f, p=p, var=var: "—" if w == S.BASE else f(pick(DM, col, okno=w, h=h, period=p, variant=var)))
    return L


def counts(DM: pd.DataFrame) -> list:
    L = ["Бумаг из 17: значимо лучше / хуже базового (вариант карточки, по бумаге; 5 %, без поправки на множественность):", ""]
    for p in ("A", "B"):
        L += [f"Период {PNAME[p]}:", ""] + table("окно", lambda w, h, p=p: "—" if w == S.BASE else f"{int(pick(DM, 'n_bumag_luchshe', okno=w, h=h, period=p, variant='карточка'))}/{int(pick(DM, 'n_bumag_huzhe', okno=w, h=h, period=p, variant='карточка'))}")
    return L


def dates_table(TT: pd.DataFrame) -> list:
    rows = [[S.label(w) + ("*" if w == S.BASE else "")] + [str(TT[(TT["okno"] == w) & (TT["h"] == 1)][c].iloc[0]) for c in ("obuchenie_ot", "obuchenie_do", "cel_do")] for w in S.IDS]
    return render(["окно", "от", "до", "цель до"], rows)


def w12_years(PZ: pd.DataFrame) -> list:
    d = PZ[(PZ["okno"] == "O2.W12") & PZ["scope"].isin(["full", "y2026"])]
    rows = []
    for y in sorted(d["god"].unique()):
        r = [str(y)]
        for h in HS:
            g = d[(d["h"] == h) & (d["god"] == y)]
            r.append(f"{int(g['n_par'].min())}/" + fmt(100 * g["n_zamen"].sum() / g["n_strok"].sum(), 1, False))
        rows.append(r)
    return render(["год"] + [f"h{h}" for h in HS], rows)


def build(T: dict, ctrl: dict) -> str:
    """T — таблицы {'m17','goda','tikery','t2019','dm','pary','ras'}; ctrl — {'baza': число побитных контролей O2.W62 = K14 из 6}."""
    M, G, TT, DM, PZ, TK, RS = (T[k] for k in ("m17", "goda", "t2019", "dm", "pary", "tikery", "ras"))
    ver = sverka(M, DM, TT, RS)
    k9, m9, phrase = short_verdict(M, TT, DM)
    L = [head_line(M, ver), "", "Справочная таблица чувствительности новой базовой K14.L6250.J5-6-8-10-12.W62.U125 к окну оценки по карточке `KARTOCHKA.md` (записана до счёта). Это не отбор: базовая остаётся K14.W62 при любом результате; счётчики отбора не растут.",
         "Таблицы — не шире 60 знаков; числа — QLIKE (М17), проценты — к базовой O2.W62; `*` — базовая.", "", STATUS_LINE, "",
         "## 1. Что считалось", "",
         "- Окна: 12; 18; 24; 36; 48; 62 месяца (базовая); расширяющееся с 09.06.2014. Остальное как у базовой: степень 0,625; J_t и лаги скачка 5, 6, 8, 10, 12; порог фильтра 1,25; МНК по бумаге; переоценка раз в год.",
         f"- Порог допуска — {S.N_MIN_OKNO} пар на бумагу и якорь (отступление карточки, как в блоке 7; у движка 250); числа пар — в разделах «Что считалось» и 6. Движок клетки — `harj_centr.ct_dvizhok` (не правился).",
         "- Правило якоря: модель года Y учится на парах с датой не позже 31.12.(Y−2) и целью, закрытой до 01.01.Y; окно считается назад от этой границы (так что «1 год» для прогнозов 2022 года — данные 2020 года).",
         "- Период «до 2025» — дата прогноза 2017–2025 (в csv метка `A`). Период «до 03.02.2026» — он же плюс январь–февраль 2026, дата цели не позже 03.02.2026 (метка `B`). Среднее по годам — среднее девяти годовых М17 2017–2025.",
         "- Замены: доля = замены / все строки ряда. Тест Дибольда — Мариано: d = потеря базовой − потеря окна (d > 0 — окно лучше), p двусторонний; два варианта — «карточка» (d_t — среднее по бумагам даты, лаг Ньюи — Уэста h − 1, HLN) и «проект» (`stat/core.py`).",
         f"- Контроль: ряды O2.W62 побитно равны рядам базовой K14 (full и тест 2019, h1, h5, h22; sha — из `CENTR/K14/STUPENI.csv`): {ctrl['baza']} из 6.", ""]
    L += TB.years_line(RS)
    L += ["## 2. М17 по окнам", "", "Период до 2025:", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="A")))
    L += ["К базовой, %, период до 2025:", ""] + table("окно", lambda w, h: pct(M, "otkl_ot_bazy_pct", w, h))
    L += ["Период до 03.02.2026:", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="B")))
    L += ["К базовой, %, период до 03.02.2026:", ""] + table("окно", lambda w, h: pct(M, "otkl_ot_bazy_pct", w, h, "B"))
    L += ["Среднее девяти годовых (2017–2025; одно число на оба периода):", ""] + table("окно", lambda w, h: num(pick(M, "m17_sred_godovykh", okno=w, h=h, period="A")))
    b = {h: pick(M, "m17_sred_godovykh", okno=S.BASE, h=h, period="A") for h in HS}
    L += ["Среднее девяти годовых к базовой, %:", ""] + table("окно", lambda w, h: fmt(100 * (pick(M, "m17_sred_godovykh", okno=w, h=h, period="A") / b[h] - 1), 2))
    L += ["## 3. Январь–февраль 2026 (отдельно)", "", "М17 только по строкам 2026 (дата цели не позже 03.02.2026):", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="2026")))
    L += ["К базовой, %:", ""] + table("окно", lambda w, h: pct(M, "otkl_ot_bazy_pct", w, h, "2026"))
    n26 = [int(pick(M, "n_strok", okno=S.BASE, h=h, period="2026")) for h in HS]
    L += [f"Строк 2026 у базовой: {n26[0]} / {n26[1]} / {n26[2]} (h1 / h5 / h22); на h5 и h22 дата цели не позже 03.02.2026 оставляет только январские даты.", ""]
    L += ["## 4. Тест 2019 (отдельный прогон, обучение 2014–2017)", "", "М17 теста 2019:", ""] + table("окно", lambda w, h: num(pick(TT, "m17_test2019", okno=w, h=h)))
    L += ["К базовой, %:", ""] + table("окно", lambda w, h: fmt(pick(TT, "otkl_ot_bazy_pct", okno=w, h=h), 2))
    L += ["Пар на бумагу в обучении (мин / медиана):", ""] + table("окно", lambda w, h: f"{int(pick(TT, 'n_par_min', okno=w, h=h))}/{pick(TT, 'n_par_med', okno=w, h=h):.0f}")
    L += ["Границы обучения (h1; у h5 и h22 — в `OKNO2_T2019.csv`):", ""] + dates_table(TT)
    L += ["## 5. Тест Дибольда — Мариано против O2.W62", "", "Статистика > 0 — окно лучше базовой. Холм — по шести окнам внутри (h, период, вариант). Знак и значимость — в `OKNO2_DM.csv` (`znachimo`, `znachimo_holm`).", ""] + dm_tables(DM) + counts(DM)
    L += ["## 6. Замены фильтром и пары на регрессию", "", "Доля замен, %, период до 2025:", ""] + table("окно", lambda w, h: num(pick(M, "dolya_zamen_pct", okno=w, h=h, period="A"), 2))
    L += ["Число замен, период до 2025:", ""] + table("окно", lambda w, h: str(int(pick(M, "n_zamen", okno=w, h=h, period="A"))))
    L += ["Доля замен, %, период до 03.02.2026:", ""] + table("окно", lambda w, h: num(pick(M, "dolya_zamen_pct", okno=w, h=h, period="B"), 2))
    L += ["Пар на регрессию (мин / медиана), период до 2025:", ""] + table("окно", lambda w, h: f"{int(pick(M, 'n_par_min', okno=w, h=h, period='A'))}/{pick(M, 'n_par_med', okno=w, h=h, period='A'):.0f}")
    L += ["М17 без замен фильтром (справочно), период до 2025:", ""] + table("окно", lambda w, h: num(pick(M, "m17_bez_zamen", okno=w, h=h, period="A")))
    L += ["O2.W12 по годам: пар на регрессию (мин) / доля замен, %:", ""] + w12_years(PZ)
    L += ["## 7. Окно × год и окно × бумага (QLIKE, три горизонта)", "", "Окна — в месяцах, `расш.` — расширяющееся; `*` — базовая (62 месяца).", "", "### 7.1. По годам", ""] + TB.years_tables(G)
    L += ["### 7.2. По бумагам", ""] + TB.tickers_tables(TK, "qlike_A", "до 2025") + TB.tickers_tables(TK, "qlike_B", "до 03.02.2026")
    L += ["## 8. Файлы", "", "`OKNO2_M17.csv`, `OKNO2_GODA.csv`, `OKNO2_TIKERY.csv`, `OKNO2_T2019.csv`, `OKNO2_DM.csv`, `OKNO2_PARY_ZAMENY.csv`, `OKNO2_RAS.csv`, `SCHET_OKNO.json`; ряды — `data/regen/gl3v/HARJ/OKNO2/`.",
          "Пересчёт и сверка: `python3 -m models_v2.gl3v.harj_okno2 --all` / `--check`.", ""]
    L += ["## 9. Сверка с пятью ожиданиями карточки", "", "Правила сверки записаны в `GATES.md` до счёта; период до 2025. Ниже: М17 ниже — окно лучше базового.", ""]
    for i, st, bad, det in ver:
        L += [f"{i}. Ожидали: {EXPECT[i - 1]}", f"   Итог: {st}" + (": " + "; ".join(bad) if bad else "")] + [f"   - {x}" for x in det]
    return "\n".join(L + ["", "## 10. Вывод", "", phrase, ""])
