"""Z29, К19 (часть А): слой Дс — дата решения собрания (уточнение строгого правила известности дивидендного события).

Для события с подтверждённой публикацией решения собрания (`div_fakty`: `sobr_podtv = 1`, утверждённые размер и реестр совпали с набором) дата известности = «известно с» по дате публикации (K < d, либо K = d и время ≤ 18:00 мск; найдена только дата решения — первая сессия после неё)
вместо max(announce_pit, реестр − 10 дней). Применяется в обе стороны (позже или раньше прежней) и независимо от знака результата. Остальное в слое D1 не меняется: день гэпа (`t4c5.events.gap_date`), g = ln(1 − ΣDPS/P_d), g², коэффициент ДК, горизонты.
Столбцы `div_s_gap_tp`, `div_s_g2` — `div_dop.kolonki` по событиям с новыми датами; без фактов (пустой `S`) результат совпадает с `div_dop.zamenit` побитно.
Контроль К19: «слагаемое тех же событий, сдвинутое на одну сессию после дня гэпа» — день гэпа событий, использованных в Дс, переносится на следующую сессию.
Мутация (е) — функция-крючок `vybrat_izvestnost` (при новой дате позже прежней событие остаётся известным по прежней).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV

from . import div_dop as DD


def vybrat_izvestnost(staraya, novaya):
    """Дата известности события со «своим» решением собрания: новая (в обе стороны); мутация (е) — `min(прежняя, новая)`."""
    return novaya


def izvestnost_ds(raw: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """События набора `raw` с датой известности `announce_pit` по строгому правилу, а для событий с `S.sobr_ok` — по Дс; столбец `ds` — событие использовано в Дс."""
    ev = DD.izvestnost(raw)
    ann, ds = ev["announce_pit"].to_numpy("datetime64[ns]").copy(), np.zeros(len(ev), bool)
    for r in S[S["sobr_ok"]].itertuples():
        ann[r.raw_i] = np.datetime64(vybrat_izvestnost(pd.Timestamp(ann[r.raw_i]), r.sobr_izv))
        ds[r.raw_i] = True
    return ev.assign(announce_pit=ann, ds=ds)


def sdvinut_gap(ev: pd.DataFrame, cal, maska) -> pd.DataFrame:
    """Событиям по `maska` день гэпа — следующая сессия календаря `cal` (контроль)."""
    g = ev["gap"].to_numpy("datetime64[ns]")
    j = np.minimum(np.searchsorted(cal, g) + 1, len(cal) - 1)
    return ev.assign(gap=np.where(np.asarray(maska, bool), cal[j], g))


def sobytiya_ds(raw: pd.DataFrame, cal, S: pd.DataFrame, sdvig: bool = False) -> pd.DataFrame:
    """События набора с датой гэпа, датой известности по Дс и столбцом `ds`; `sdvig` — гэп событий Дс на следующей сессии (контроль)."""
    ev = EV.with_gap(izvestnost_ds(raw, S), cal)
    return sdvinut_gap(ev, cal, ev["ds"]) if sdvig else ev


def zamenit_ds(df: pd.DataFrame, raw: pd.DataFrame, cal, close: pd.DataFrame, S: pd.DataFrame, sdvig: bool = False) -> pd.DataFrame:
    """Копия ленты `df` со столбцами `div_s_gap_tp`, `div_s_g2` (их читает цепочка) по набору `raw` с датами известности Дс; остальное без изменений (`div_dop.zamenit` при пустом `S`)."""
    k = DD.kolonki(df, sobytiya_ds(raw, cal, S, sdvig), close)
    return df.assign(div_s_gap_tp=k["div_s_gap_tp"].to_numpy(), div_s_g2=k["div_s_g2"].to_numpy())
