"""Z46, К23 (часть В): слой Эк — дни квартальной экспирации срочных контрактов Московской биржи (`fakty/kalendari/EKSPIRACII.csv`, строки `podtv = 1`, день не позже 03.02.2026).

Устройство и контроль — как у слоя Цб (`pravila_cb`: ячейка, множитель `pravila_ms.sloj_ms`, контроль — те же дни, сдвинутые на 5 сессий вперёд; день экспирации должен быть сессией календаря). Известность (У-32, выбранное чтение 4 в `GATES_Z46.md`):
фактические дни исполнения всех контрактов известны на любую дату d; контракт с переносами (RTS-3.22) — дата, объявленная последней до d: цепочка «правило → дата после первого объявления → … → итог» разобрана из `primechanie`
(«дд.мм->дд.мм (… от ГГГГ-ММ-ДД …)», правило — «3-й четверг = ГГГГ-ММ-ДД») и сверена с `perenos_obyavlen` и итоговой датой; новая дата известна при d > даты объявления, прежняя — пока d ≤ даты объявления следующего переноса.
Таблица событий — как у Цб: `data`, `vid` («ekspiraciya»), `izv_s`, `izv_do`.
"""
from __future__ import annotations

import re

import pandas as pd

from . import pravila_cb as PC, puti

FAJL = puti.REPO / "docs/plany/gibrid/fakty/kalendari/EKSPIRACII.csv"
VID = "ekspiraciya"
_PRAVILO = re.compile(r"3-й четверг = (\d{4}-\d{2}-\d{2})")
_PERENOS = re.compile(r"(\d{2})\.(\d{2})->(\d{2})\.(\d{2}) \((?:новость биржи )?n\d+ от (\d{4}-\d{2}-\d{2})")


def cepochka(r) -> list:
    """Цепочка дат контракта с переносами: [(дата, izv_s, izv_do)] — правило, затем даты после каждого объявления; итог совпадает с `data`, объявления — с `perenos_obyavlen`, иначе `ValueError`."""
    pr, mv = _PRAVILO.search(r.primechanie), _PERENOS.findall(r.primechanie)
    obyav = [pd.Timestamp(x) for x in str(r.perenos_obyavlen).split(";")]
    if pr is None or len(mv) != len(obyav) or [pd.Timestamp(m[4]) for m in mv] != obyav:
        raise ValueError(f"{r.kontrakt}: цепочка переносов в primechanie не совпала с perenos_obyavlen")
    god = r.data.year
    daty = [pd.Timestamp(pr.group(1))] + [pd.Timestamp(f"{god}-{m[3]}-{m[2]}") for m in mv]
    if daty[-1] != r.data or any(pd.Timestamp(f"{god}-{m[1]}-{m[0]}") != daty[i] for i, m in enumerate(mv)):
        raise ValueError(f"{r.kontrakt}: даты цепочки не стыкуются с датой исполнения")
    return [(daty[i], pd.NaT if i == 0 else obyav[i - 1], obyav[i] if i < len(obyav) else pd.NaT) for i in range(len(daty))]


def zagruzit(path=FAJL) -> pd.DataFrame:
    """События Эк (`pravila_cb.STOLBCY`): подтверждённые контракты с датой исполнения не позже 03.02.2026; без переносов — одна строка (известна всегда), с переносами — цепочка `cepochka`."""
    e = pd.read_csv(path, parse_dates=["data"])
    e = e[(e["podtv"] == 1) & (e["data"] <= PC.GRANICA_DANNYH)]
    rows = []
    for r in e.itertuples():
        for d, s, do in ([(r.data, pd.NaT, pd.NaT)] if pd.isna(r.perenos_obyavlen) else cepochka(r)):
            rows.append((d, VID, s, do))
    return pd.DataFrame(rows, columns=PC.STOLBCY).sort_values(["data", "izv_s"]).reset_index(drop=True)


def yach_ek(date, tp, sob: pd.DataFrame, cal, sdvig: int = 0):
    """Код ячейки Эк (`sob` — `zagruzit`): те же правила известности и контроль, что у Цб."""
    return PC.yach_sobytij(date, tp, sob, cal, sdvig)
