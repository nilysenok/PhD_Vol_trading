"""HARJ-OKNO: текст `OKNO.md` из таблиц (числа не вписываются вручную; первая строка — вывод). Строки таблиц — не шире 60 знаков (проверка при сборке). Абзац для 2.2.2 и ответ на замечание не пишутся (дирижёр)."""
from __future__ import annotations

import pandas as pd

from . import ok_spec as S
from .ok_sverka import fmt, sverka

HS = S.HORIZONS
WIDTH = 60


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
    M, G, TT, DM, PZ = T["m17"], T["goda"], T["t2019"], T["dm"], T["pary"]
    ver = sverka(M, DM, G, TT)
    L = [head_line(M, ver), "", "Справочная таблица чувствительности K11.Jl15 к окну оценки по карточке `KARTOCHKA.md` (записана до счёта). Это не отбор: базовая остаётся K11.Jl15 (OK.W55 = она, побитно), счётчики отбора не растут.",
         "Таблицы — не шире 60 знаков; числа — QLIKE (М17), проценты — к базовому; `*` — базовая.", "", STATUS_LINE, "",
         "## 1. Что считалось", "",
         "- Окна: 1; 1,5; 2; 3; 4; 5,5 года; расширяющееся с 09.06.2014. Остальное как у K11.Jl15 (форма 0,625; скачки J, лаги 1 и 5; переоценка раз в год).",
         f"- Порог допуска — {S.N_MIN_OKNO} пар на бумагу и якорь (отступление карточки; у движка 250); движок `harj_pod` не правился.",
         "- Период А — дата прогноза 2017–2025. Период Б — А плюс январь–февраль 2026 (дата цели не позже 03.02.2026).",
         f"- Контроль: OK.W55 побитно равен K11.Jl15 (full и тест 2019, h1, h5, h22): {ctrl['k11']} из 6 рядов.", ""]
    L += ["## 2. М17 по окнам", "", "Период А (2017–2025):", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="A")))
    L += ["Период Б (2017 — 03.02.2026):", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="B")))
    L += ["К базовому, %, период А:", ""] + table("окно", lambda w, h: fmt(pick(M, "otkl_ot_bazy_pct", okno=w, h=h, period="A"), 2))
    L += ["К базовому, %, период Б:", ""] + table("окно", lambda w, h: fmt(pick(M, "otkl_ot_bazy_pct", okno=w, h=h, period="B"), 2))
    L += ["Среднее годовых М17 (А — девять лет; Б — десять, 2026 неполный):", ""] + table("окно, А", lambda w, h: num(pick(M, "m17_sred_godovykh", okno=w, h=h, period="A")))
    L += table("окно, Б", lambda w, h: num(pick(M, "m17_sred_godovykh", okno=w, h=h, period="B")))
    L += ["## 3. Январь–февраль 2026 (отдельно)", "", "М17 только по строкам 2026 (дата цели не позже 03.02.2026):", ""] + table("окно", lambda w, h: num(pick(M, "m17", okno=w, h=h, period="2026")))
    n26 = [int(pick(M, "n_strok", okno=S.BASE, h=h, period="2026")) for h in HS]
    L += [f"Строк у базового: {n26[0]} / {n26[1]} / {n26[2]} (h1 / h5 / h22).", ""]
    for y in (2020, 2022):
        L += [f"## 4.{1 if y == 2020 else 2}. Год {y}: М17 года", ""] + table("окно", lambda w, h, y=y: num(pick(G, "m17_goda", okno=w, h=h, god=y)))
    L += ["## 5. Тест 2019 (отдельный прогон)", "", "М17 теста 2019:", ""] + table("окно", lambda w, h: num(pick(TT, "m17_test2019", okno=w, h=h)))
    L += ["К базовому, %:", ""] + table("окно", lambda w, h: fmt(pick(TT, "otkl_ot_bazy_pct", okno=w, h=h), 2))
    L += ["Пар на бумагу в обучении (мин / медиана):", ""] + table("окно", lambda w, h: f"{int(pick(TT, 'n_par_min', okno=w, h=h))}/{pick(TT, 'n_par_med', okno=w, h=h):.0f}")
    L += ["Границы обучения (h1; у h5 и h22 — в `OKNO_T2019.csv`):", ""] + date_table(TT)
    L += ["## 6. Тест Дибольда — Мариано против OK.W55", "", "Знак: статистика > 0 — окно лучше базового. Варианты: «карточка» (d_t — среднее по бумагам, лаг h − 1, HLN) и «проект» (`stat/core.py`, Ж-314 (45)); p — двусторонний.", ""]
    for var in ("карточка", "проект"):
        for p in ("A", "B"):
            L += [f"Вариант «{var}», период {'А' if p == 'A' else 'Б'}: статистика с поправкой HLN", ""] + dm_table(DM, var, p, "dm_hln", lambda x: fmt(x, 2))
            L += [f"Вариант «{var}», период {'А' if p == 'A' else 'Б'}: p", ""] + dm_table(DM, var, p, "p2", lambda x: num(x, 4))
    L += ["Бумаг из 17: значимо лучше / значимо хуже базового (вариант карточки, по бумаге):", ""]
    for p in ("A", "B"):
        L += [f"Период {'А' if p == 'A' else 'Б'}:", ""] + dm_table(DM, "карточка", p, None, None)
    L += ["## 7. Замены фильтром и пары на регрессию", "", "Доля замен, %, период А:", ""] + table("окно", lambda w, h: num(pick(M, "dolya_zamen_pct", okno=w, h=h, period="A"), 2))
    L += ["Число замен, период А:", ""] + table("окно", lambda w, h: str(int(pick(M, "n_zamen", okno=w, h=h, period="A"))))
    L += ["Доля замен, %, период Б:", ""] + table("окно", lambda w, h: num(pick(M, "dolya_zamen_pct", okno=w, h=h, period="B"), 2))
    L += ["Пар на регрессию (мин / медиана), период А:", ""] + table("окно", lambda w, h: f"{int(pick(M, 'n_par_min', okno=w, h=h, period='A'))}/{pick(M, 'n_par_med', okno=w, h=h, period='A'):.0f}")
    L += ["М17 без замен фильтром (справочно), период А:", ""] + table("окно", lambda w, h: num(pick(M, "m17_bez_zamen", okno=w, h=h, period="A")))
    L += ["OK.W1 по годам: пар на регрессию (мин) / доля замен, %:", ""] + w1_years(PZ)
    L += ["## 8. Сверка с пятью ожиданиями карточки", "", "Правила сверки записаны в `GATES.md` до счёта; период А.", ""]
    for i, st, bad, det in ver:
        L += [f"{i}. {st}" + (": " + "; ".join(bad) if bad else "")] + [f"   - {x}" for x in det]
    L += ["", "## 9. Файлы", "", "`OKNO_M17.csv`, `OKNO_GODA.csv`, `OKNO_TIKERY.csv`, `OKNO_T2019.csv`, `OKNO_DM.csv`, `OKNO_PARY_ZAMENY.csv`, `SCHET_OKNO.json`; ряды — `data/regen/gl3v/HARJ/OKNO/`.",
          "Пересчёт и сверка: `python3 -m models_v2.gl3v.harj_okno --all` / `--check`.", ""]
    return "\n".join(L)


STATUS_LINE = S.STATUS.removeprefix("# ").capitalize()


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
