"""Z46, К23 (часть Б): слой Цб — дни плановых заседаний Совета директоров Банка России по ключевой ставке (`fakty/kalendari/CBR_ZASEDANIYA.csv`, строки `podtv = 1`, день не позже 03.02.2026).

Устройство — как у слоя Мс (`pravila_ms`, `pravila_ps`): ячейка (единственная, код 1; все бумаги вместе) «`tp` — день планового заседания, известный на дату прогноза d»; множитель — `pravila_ms.sloj_ms` (среднее rv/Э⁰ по известным строкам ячейки, tp ≤ d₀ — первая дата месяца,
стягивание n/(n + 30), строки гэпа и выходных сессий не входят) на Э и Э⁰ перед ДК и В4. День заседания должен быть сессией календаря `cal`, иначе строк в ячейке нет (сдвинутый день за концом календаря — тоже: к последней сессии не прилипает).
Известность (У-32, выбранное чтение 1 в `GATES_Z46.md`): плановое заседание известно на d, если `kalendar_publ_data` < d (строго). Перенос: новая дата известна при d > дата объявления переноса; прежняя — при d > первая публикация графика года и пока d ≤ дата объявления переноса;
нет даты объявления переноса — заседание не входит. Внеплановые заседания не входят (не были известны заранее). Контроль: те же дни, сдвинутые на 5 сессий вперёд.
Таблица событий — `data` (день), `vid`, `izv_s` (известно при d > izv_s; NaT — всегда), `izv_do` (известно при d ≤ izv_do; NaT — без границы).
Мутации — функции-крючки: `vhodit` ((а) — внеплановые входят в ячейку), `izvestno_publikaciya` ((б) — дата публикации календаря не проверяется); (в) — крючок `pravila_ps.data_ocenki` (множитель оценён со строками tp > d).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_ms as PM, puti

FAJL = puti.REPO / "docs/plany/gibrid/fakty/kalendari/CBR_ZASEDANIYA.csv"
GRANICA_DANNYH = PM.GRANICA_DANNYH
SDVIG_KONTROL = PM.SDVIG_KONTROL
YACHEJKA = PM.YACHEJKA
STOLBCY = ["data", "vid", "izv_s", "izv_do"]


def vhodit(vid) -> bool:
    """В ячейку входят только плановые заседания. Мутация (а) — входят все."""
    return vid == "planovoe"


def izvestno_publikaciya(izv_s, d):
    """Дата известна на d: d строго позже даты публикации календаря (NaT — известна всегда). Мутация (б) — публикация не проверяется."""
    return True if pd.isna(izv_s) else PM.izvestno(izv_s, d)


def izvestno_do(izv_do, d):
    """Дата ещё не снята переносом: d не позже даты объявления переноса (NaT — не снимается)."""
    return True if pd.isna(izv_do) else np.asarray(d, "datetime64[ns]") <= np.datetime64(izv_do, "ns")


def zagruzit(path=FAJL) -> pd.DataFrame:
    """События Цб (`STOLBCY`) из `CBR_ZASEDANIYA.csv`: подтверждённые строки не позже 03.02.2026; плановое заседание — `izv_s` = дата публикации календаря; перенесённое — новая дата (`izv_s` = дата объявления переноса) и прежняя
    (`izv_s` = первая публикация графика года, `izv_do` = дата объявления переноса); перенос без даты объявления — заседание не входит; внеплановые — с `izv_s` = NaT (отдельная пометка `vid`)."""
    e = pd.read_csv(path, parse_dates=["data", "kalendar_publ_data", "prezhnyaya_data", "perenos_obyavlen"])
    e = e[(e["podtv"] == 1) & (e["data"] <= GRANICA_DANNYH)]
    plan = e[e["vid"] == "planovoe"]
    rows = []
    for r in e.itertuples():
        if r.vid != "planovoe":
            rows.append((r.data, r.vid, pd.NaT, pd.NaT))
        elif pd.isna(r.prezhnyaya_data):
            rows.append((r.data, r.vid, r.kalendar_publ_data, pd.NaT))
        elif not pd.isna(r.perenos_obyavlen):
            pervaya = plan[pd.isna(plan["prezhnyaya_data"]) & (plan["data"].dt.year == r.prezhnyaya_data.year)]["kalendar_publ_data"].min()
            if pd.isna(pervaya):
                raise ValueError(f"{r.data.date()}: нет первой публикации графика {r.prezhnyaya_data.year} года")
            rows += [(r.data, r.vid, r.perenos_obyavlen, pd.NaT), (r.prezhnyaya_data, r.vid, pervaya, r.perenos_obyavlen)]
    return pd.DataFrame(rows, columns=STOLBCY).sort_values(["data", "izv_s"]).reset_index(drop=True)


def yach_sobytij(date, tp, sob: pd.DataFrame, cal, sdvig: int = 0) -> np.ndarray:
    """Код ячейки по строкам: 1 — tp равен дню события (сдвинутому на `sdvig` сессий вперёд), известному на d (`izv_s`, `izv_do`); 0 — нет. День события — сессия `cal`; сдвинутый день за концом календаря — строки нет."""
    date, tp, cal = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]"), np.asarray(cal, "datetime64[ns]")
    y = np.zeros(len(tp), bool)
    for r in sob.itertuples():
        x = np.datetime64(r.data, "ns")
        i = int(np.searchsorted(cal, x))
        if i >= len(cal) or cal[i] != x or i + sdvig >= len(cal):
            continue  # в день события торгов не было (или календарь кончился): строк нет
        y |= (tp == cal[i + sdvig]) & izvestno_publikaciya(r.izv_s, date) & izvestno_do(r.izv_do, date)
    return np.where(y, YACHEJKA, 0)


def yach_cb(date, tp, sob: pd.DataFrame, cal, sdvig: int = 0) -> np.ndarray:
    """Код ячейки Цб (`sob` — `zagruzit`): события, входящие по `vhodit` (плановые)."""
    return yach_sobytij(date, tp, sob[[bool(vhodit(v)) for v in sob["vid"]]], cal, sdvig)


def sloj_cb(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Множитель Цб на строках — `pravila_ms.sloj_ms` (Э*, Э⁰*, m, n, yach, srab)."""
    return PM.sloj_ms(date, tp, rv, tid, E, E0, yach, gap, ex)
