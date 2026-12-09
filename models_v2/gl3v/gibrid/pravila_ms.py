"""Z33, К20 (часть Б): слой Мс — дни вступления в силу пересмотров международного индекса (`fakty/MSCI_DATY.csv`, строки с `podtv = 1`).

Ячейка (единственная, код 1; общая для всех бумаг): строка (бумага, d, tp) входит в ячейку, если tp — день вступления пересмотра (`data_vstupleniya`; день должен быть сессией календаря: если торгов не было, строк в ячейке нет) и дата известна на d: d строго позже `data_obyavleniya`
(итоги публикуются поздним вечером по европейскому времени — известность со следующего дня). Действует по пересмотр 2022-02 включительно; события со вступлением позже 09.03.2022 (исключение российских бумаг) не используются.
Множитель ячейки — `pravila_ps.sloj_yacheek` (механика слоёв-состояний К15–К20, как у Об): среднее rv/Э⁰ по известным строкам ячейки (tp ≤ d₀, d₀ — первая дата календаря месяца даты d), стягивание n/(n + 30); строки гэпа и выходных сессий не входят; множитель умножает Э и Э⁰; далее ДК и В4.
Контроль: та же ячейка со сдвигом дня вступления на 5 сессий вперёд (по календарю сессий).
Мутации — функции-крючки: `izvestno` ((в) — известно в день объявления), `granica_deystviya` ((д) — слой действует и после 09.03.2022), `SDVIG_KONTROL` ((е) — сдвиг не применён); (г) — крючок `pravila_ps.data_ocenki` (оценка со строками tp > d).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_ps as PPS, puti

FAJL = puti.REPO / "docs/plany/gibrid/fakty/MSCI_DATY.csv"
GRANICA_DEJSTVIYA = pd.Timestamp("2022-03-09")
GRANICA_DANNYH = pd.Timestamp("2026-02-03")
SDVIG_KONTROL = 5
YACHEJKA = 1


def granica_deystviya() -> pd.Timestamp:
    """Последний день действия слоя: закрытие 09.03.2022 (мутация (д) — границы нет)."""
    return GRANICA_DEJSTVIYA


def izvestno(obyav, d) -> np.ndarray:
    """Дата вступления известна на d: d строго позже `data_obyavleniya` (мутация (в) — d = дата объявления тоже)."""
    return np.asarray(d, "datetime64[ns]") > np.asarray(obyav, "datetime64[ns]")


def zagruzit(path=FAJL) -> pd.DataFrame:
    """Пересмотры с `podtv = 1`, обе даты не позже 03.02.2026 (данные позже не читаются): `peresmotr`, `data_obyavleniya`, `data_vstupleniya`; граница действия — в `yach_ms`."""
    e = pd.read_csv(path, usecols=["peresmotr", "data_obyavleniya", "data_vstupleniya", "podtv"], parse_dates=["data_obyavleniya", "data_vstupleniya"])
    e = e[(e["podtv"] == 1) & (e["data_obyavleniya"] <= GRANICA_DANNYH) & (e["data_vstupleniya"] <= GRANICA_DANNYH)]
    return e.drop(columns="podtv").sort_values("data_vstupleniya").reset_index(drop=True)


def yach_ms(date, tp, sob: pd.DataFrame, cal, sdvig: int = 0) -> np.ndarray:
    """Код ячейки по строкам: 1 — tp равен дню вступления (сдвинутому на `sdvig` сессий вперёд) пересмотра, известного на d; 0 — нет. `cal` — отсортированные даты сессий."""
    date, tp, cal = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]"), np.asarray(cal, "datetime64[ns]")
    y = np.zeros(len(tp), bool)
    for r in sob[sob["data_vstupleniya"] <= granica_deystviya()].itertuples():
        x = np.datetime64(r.data_vstupleniya, "ns")
        i = int(np.searchsorted(cal, x))
        if i >= len(cal) or cal[i] != x or i + sdvig >= len(cal):
            continue  # в день вступления торгов не было (или календарь кончился): строк нет
        y |= (tp == cal[i + sdvig]) & izvestno(r.data_obyavleniya, date)
    return np.where(y, YACHEJKA, 0)


def sloj_ms(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Множитель Мс на строках (по бумаге и дате): Э*, Э⁰*, множитель m, число известных строк ячейки n, ячейка с учётом исключений, srab — множитель ≠ 1."""
    L = PPS.sloj_yacheek(date, tp, rv, tid, E, E0, yach, gap, ex)
    return dict(E=L["E"], E0=L["E0"], m=L["m"], n=L["n"], yach=L["yach"], srab=L["m"] != 1.0)
