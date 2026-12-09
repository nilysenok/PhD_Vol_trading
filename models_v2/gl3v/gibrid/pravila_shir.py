"""Круг 21 (Z48, карточка К24): условие срабатывания слоёв Ог и Лп — широта хвоста и устойчивость хвоста. Тонкие обёртки над исходными слоями (`pravila_og`, `pravila_lp`, `pravila_lh`): логика слоёв не копируется, берутся их `dln`, `srab`, множитель.

Широта хвоста на дату d: Шˣ(d) — доля строк даты d (бумаг, имеющих строку на d), у которых Ог «в хвосте» (x > τ при действующем слое, `OG.sloj_og()["srab"]`); Шᵛ(d) — доля строк даты d, у которых v > τᵛ при действующем слое
(`LH.sloj_lh()["srab"]`; v — величина даты, поэтому доля равна 0 или 1). Обе — только по величинам, известным на d: x, τ, v, τᵛ шагом вперёд, как у исходных слоёв. Условие: Ш ≥ `POROG` (0,5, нестрого).
Ог-ш — поправка dln = max(0, x − τ) исходного Ог только на дату с Шˣ ≥ 0,5; Ог-у — только если Ог в хвосте на строке d И на предыдущей строке той же бумаги (две известные даты прогноза подряд); Лп-ш — множитель Лп только на дату с Шᵛ ≥ 0,5, иначе 1.
Контроль: сдвигается исходный слой (`sdvig` = 250), ширина и устойчивость считаются по сдвинутому ряду.
Мутации — функции-крючки: `shirina_po_datam` ((а) — данные дат позже d), `znamenatel` ((в) — все бумаги выборки), `sosed` ((г) — следующая строка вместо предыдущей), константа `POROG` ((б) — 0: условие выключено).
"""
from __future__ import annotations

import numpy as np

from . import pravila_l as PL, pravila_lh as LH, pravila_lp as LP, pravila_og as OG

POROG = 0.5  # порог широты (мутация (б) — 0: условие выполнено всегда, слой равен исходному)
SDVIG_KONTROL = OG.SDVIG_KONTROL
USLOVIYA = {"sh": "ширина", "u": "устойчивость"}


def shirina_po_datam(chislo, vsego) -> np.ndarray:
    """Доля строк даты j с флагом: chislo[j] / vsego[j] (мутация (а) — по датам не раньше j: считает и будущие даты)."""
    return np.asarray(chislo, float) / np.maximum(np.asarray(vsego, float), 1.0)


def znamenatel(dj, tid, T: int) -> np.ndarray:
    """Число строк (бумаг, имеющих строку) на каждую дату календаря (мутация (в) — число всех бумаг выборки на любую дату)."""
    return np.bincount(np.asarray(dj), minlength=T).astype(float)


def shirina(flag, dj, tid, T: int) -> np.ndarray:
    """Широта по датам календаря (T,): доля строк даты с флагом `flag` (по строкам)."""
    dj, flag = np.asarray(dj), np.asarray(flag, float)
    return shirina_po_datam(np.bincount(dj, flag, T), znamenatel(dj, tid, T))


def usl_shirina(flag, dj, tid, T: int) -> tuple:
    """(условие на строку, широта на строку): Ш(дата строки) ≥ `POROG`."""
    sh = shirina(flag, dj, tid, T)
    return (sh >= POROG)[dj], sh[dj]


def sosed(n: int) -> np.ndarray:
    """Номер «соседней» строки: предыдущей (мутация (г) — следующей)."""
    return np.arange(n) - 1


def ustojchivost(flag, tid, date) -> np.ndarray:
    """Флаг на строке и на предыдущей строке той же бумаги (строки идут по бумаге и дате; у первой строки бумаги предыдущей нет). Даты бумаги должны возрастать строго."""
    flag, tid, date = np.asarray(flag, bool), np.asarray(tid), np.asarray(date, "datetime64[ns]")
    n = len(flag)
    if ((tid[1:] == tid[:-1]) & (date[1:] <= date[:-1])).any():
        raise ValueError("даты бумаги должны возрастать строго")
    j = sosed(n)
    ok = (j >= 0) & (j < n)
    j = np.clip(j, 0, n - 1)
    return flag & ok & flag[j] & (tid[j] == tid)


def primenit_og(og: dict, date, tp, tid, E, E0, usloviya=("sh",)) -> dict:
    """Ог-ш (`"sh"`), Ог-у (`"u"`) или оба условия сразу: из результата исходного слоя `og` (`OG.sloj_og`) оставляет поправку dln только там, где условия выполнены; Э и Э⁰ — как у исходного слоя (Э·exp(dln), Э⁰ по входу слоя).
    Возвращает ключи исходного слоя плюс `srab_og` (исходный Ог в хвосте), `shirina` (Шˣ даты строки), `usl_sh`, `usl_u` (условия по строкам; без запрошенного — истина), `dln_og` (поправка исходного слоя)."""
    unk = set(usloviya) - set(USLOVIYA)
    if unk:
        raise ValueError(f"неизвестные условия {sorted(unk)}")
    D, dj, _ = PL.kalendar(date, tp)
    n = len(og["dln"])
    srab = np.asarray(og["srab"], bool)
    ush, sh = usl_shirina(srab, dj, tid, len(D))
    uu = ustojchivost(srab, tid, date)
    ok = (ush if "sh" in usloviya else np.ones(n, bool)) & (uu if "u" in usloviya else np.ones(n, bool))
    dln = np.where(ok, og["dln"], 0.0)
    V = OG.vhod_og(E, E0)
    return dict(E=np.asarray(E, float) * np.exp(dln), E0=np.asarray(V, float) * np.exp(dln), x=og["x"], tau=og["tau"], dln=dln, srab=dln > 0, srab_og=srab, dln_og=og["dln"], shirina=sh,
                usl_sh=ush if "sh" in usloviya else np.ones(n, bool), usl_u=uu if "u" in usloviya else np.ones(n, bool))


def sloj_lp(date, tp, rv, tid, f, sdvig: int = 0) -> dict:
    """Лп-ш: множитель `m` (n,) — множитель Лп (`LP.mnozhiteli_lp`) на датах с Шᵛ ≥ `POROG`, иначе 1; `m_lp` — множитель исходного Лп; `v`, `tau`, `srab_v` (v > τᵛ при действующем слое), `shirina` (Шᵛ даты строки), `usl`.
    Ошибки — прогноза `f` цепочки до Лп. `sdvig` > 0 — контроль: множитель и ряд v сдвинуты по датам циклически, τᵛ пересчитан, ширина — по сдвинутому ряду."""
    lp = LP.mnozhiteli_lp(date, tp, rv, f, sdvig)
    lh = LH.sloj_lh(date, tp, rv, f, sdvig)
    D, dj = lp["D"], lp["dj"]
    srab = np.asarray(lh["srab"], bool)
    usl, sh = usl_shirina(srab, dj, tid, len(D))
    return dict(m=np.where(usl, lp["m"], 1.0), m_lp=lp["m"], v=lh["v"], tau=lh["tau"], srab_v=srab, shirina=sh, usl=usl)
