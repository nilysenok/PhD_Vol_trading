"""HARJ-ITOG2: описание версии для пакета (блок 8, разбор текстов 3, п. 18): формула, расшифровка имени клетки (словарь), число параметров на бумагу, на якорь и на горизонт за девять якорей, число пар на регрессию в якоре 2017 года;
рядом — базовая K11.Jl15 (имя клетки круга 12 — `i2_vers_info.BASE_CELL`). Имя клетки разбирается регулярным выражением; всё, что разобрать нельзя, — короткая пометка без выдумок. Числа — из имени и из рядов `n_train`."""
from __future__ import annotations

import re

import pandas as pd

from . import i2_md as MD, i2_spec as S, i2_vers_info as VI

PATTERN = r"K(\d+)\.L(\d+)\.J(\d+(?:-\d+)*)\.W(\d+)\.U(\d+)"
BASE_WINDOW = 5.5


def parse(vid: str):
    """dict: круг, степень формы λ, лаги скачка (кортеж; J0 — лагов нет), окно (месяцев), множитель порога фильтра, параметров на бумагу (константа + три RV + J_t + лаги); None — имя не разобрано."""
    m = re.fullmatch(PATTERN, vid)
    if not m:
        return None
    lags = () if m[3] == "0" else tuple(int(x) for x in m[3].split("-"))
    return {"krug": int(m[1]), "lam": int(m[2]) / 1e4, "lags": lags, "months": int(m[4]), "k_up": int(m[5]) / 100, "params": 1 + 3 + 1 + len(lags)}


def num(x: float) -> str:
    """Число с запятой без хвоста нулей: 0.625 → «0,625»."""
    return f"{x:g}".replace(".", ",")


def formula(c: dict) -> str:
    lag = "".join(f" + γ_{k}·J_(t−{k})^λ" for k in c["lags"])
    return f"RV_(t+h)^λ = α_i + β_d·RV_t^λ + β_w·RV5_t^λ + β_m·RV22_t^λ + γ_0·J_t^λ{lag} + ε, λ = {num(c['lam'])}"


def pairs(Zf: pd.DataFrame, params: int) -> str:
    """Пар на регрессию в якоре 2017 года (наименьшее — наибольшее по бумагам; `n_train` ряда full) и на один параметр; нет столбца — пустая строка."""
    if "n_train" not in Zf.columns:
        return ""
    d = Zf[pd.to_datetime(Zf["date"]).dt.year == S.YEARS[0]].groupby("ticker")["n_train"].first()
    return f"{int(d.min())}–{int(d.max())} пар на регрессию, то есть {d.min() / params:.0f}–{d.max() / params:.0f} на параметр"


def counts_table(c: dict, b: dict, left: str = "версия", right: str = "базовая") -> str:
    """Число параметров: на бумагу, на якорь (17 бумаг), на горизонт за девять якорей; версия и вторая колонка (базовая или K11.Jl15)."""
    n, a = len(S.TICKERS), len(S.YEARS)
    rows = [("на бумагу", c["params"], b["params"]), ("на якорь (17 бумаг)", c["params"] * n, b["params"] * n), (f"на горизонт ({a} якорей)", c["params"] * n * a, b["params"] * n * a)]
    return MD.md(pd.DataFrame(rows, columns=["параметров", left, right]), 4)


def opis(vid: str, Zf: pd.DataFrame, other: str = None) -> str:
    """Раздел «Описание версии» (≤ 60 знаков в таблицах); имя не разобрано — одна строка. Рядом — базовая K14.W62; `other` — другая сравниваемая версия (для пакета самой базовой — прежняя базовая K11.Jl15)."""
    c, b = parse(vid), parse(other or VI.BASE)
    lab = "у базовой" if other is None else f"у {VI.OLD_BASE}"
    if c is None:
        return f"## Описание версии\n\nИмя `{vid}` не разобрано; описание не строится.\n"
    pr = pairs(Zf, c["params"])
    lags = ", ".join(str(k) for k in c["lags"]) or "нет"
    return (f"## Описание версии\n\n**Формула** (по каждой бумаге i отдельно; RV5, RV22 — средние RV за 5 и 22 дня, кончающиеся днём t; прогноз F = ŷ^(1/λ) после фильтра): {formula(c)}. "
            f"Обучение якоря года Y — пары с датой не позже 31.12.(Y−2) и целью, закрытой до 01.01.Y; переоценка раз в год; границы фильтра — по цели обучения бумаги и якоря.\n\n"
            f"**Словарь имени `{vid}`.** `K{c['krug']}` — круг, в котором клетка посчитана; `L{int(c['lam'] * 1e4)}` — степень формы λ = {num(c['lam'])} (число ×10⁴; {lab} {num(b['lam'])}); `J{'-'.join(map(str, c['lags'])) or '0'}` — лаги скачка "
            f"(J_t входит всегда): {lags} ({lab} {', '.join(map(str, b['lags']))}); `W{c['months']}` — окно оценки {c['months']} мес. ≈ {num(round(c['months'] / 12, 2))} года ({lab} {b['months']} мес. = {num(round(b['months'] / 12, 2))} года); "
            f"`U{int(round(c['k_up'] * 100))}` — множитель порога фильтра {num(c['k_up'])}: верхняя граница фильтра в шкале формы умножается на него (нижняя граница прежняя; {lab} {num(b['k_up'])}; определение — `CENTR/K12/KARTOCHKA.md`, «Правило», п. 1).\n\n"
            f"Параметры (константа, три RV, J_t и лаги; на тикер отдельно):\n\n{counts_table(c, b, 'версия', 'базовая' if other is None else VI.OLD_BASE)}\n\n"
            + (f"В якоре 2017 года у версии {pr}; данные начинаются в июне 2014 года, поэтому на ранних якорях обучение короче окна.\n" if pr else ""))
