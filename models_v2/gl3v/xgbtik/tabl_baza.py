"""Описание ступени для блока «Состав модели»: начальное приближение (опора — линейная HAR своей бумаги: регрессоры), входы деревьев.

Источник состава — реестры ступеней (`st10_stages.ST10`, `st11_stages.ST11`, `st8_stages` — только чтение) и мета ячеек; число коэффициентов
в `har_final` сверяется с числом регрессоров в `tabl_koef` (расхождение — ValueError). Ступень без `har_final` в мете — опоры нет (base_margin не задаётся).
"""
from __future__ import annotations

from . import st10_har, st11_har, st12_har
from .consts import OWN_NAMES
from .st10_stages import ST10, cols_of as cols10
from .st11_stages import ST11, cols_of as cols11
from .st12_stages import BASE as BASE12, ST12, cols_of as cols12
from .st14_stages import BASE as BASE14, ST14, TREE_EXTRA
from .st20_stages import BASE_STAGE as BASE20, ST20

D0 = ("ln d0", "RV дня t")
W0 = ("ln w0", f"среднее RV дней t−{st10_har.W_DAYS - 1}…t")
M0 = ("ln m0", f"среднее RV дней t−{st10_har.M_DAYS - 1}…t")
EXT11 = {"q": ("ln q0", f"среднее RV дней t−{st11_har.Q_DAYS - 1}…t"),
         "s": ("sn0", "доля отрицательной полудисперсии дня t (rsv_neg / RV)"),
         "r": ("ln mk0", "ln RV индекса IMOEX дня t")}
D1 = ("ln d1", "RV дня t−1")
D2 = ("ln d2", "RV дня t−2")
V0 = ("v0", f"ln volume дня t − ln среднего volume дней t−{st12_har.VOL_DAYS - 1}…t (volume ≤ 0, пропуск — 0)")
LABEL12 = {"d0": D0, "w0": W0, "m0": M0, "sn0": EXT11["s"], "d1": D1, "d2": D2, "v0": V0}  # регрессоры ступеней круга 5 — по `st12_stages.BASE`
H13 = (("ln rv_d", "признак rv_d"), ("ln rv_w", "признак rv_w"), ("ln rv_m", "признак rv_m"))
J10 = ("j0", "jump / RV дня t")
PREFIX13 = ("T13", "T6_13", "T12_13", "T14", "T6_14")  # ступени опоры по признакам rv_d, rv_w, rv_m


def base_of(stage: str) -> str:
    """Ступень, по реестру которой описываются опора и входы деревьев: у ступеней листа Л6 круга 7 (T20v) — их основа `st20_stages.BASE_STAGE`, у прочих — она сама."""
    return BASE20 if stage in ST20 else stage


def regressors(stage: str, meta: dict):
    """[(метка, определение)] регрессоров опоры сверх константы; None — опоры нет."""
    if "har_final" not in meta:
        return None
    stage = base_of(stage)
    if stage in ST14:  # круг 6: опора Т17о (состав BASE14), с границами v0 и (у gp) полом
        if meta.get("var") != ST14[stage]["var"]:
            raise ValueError(f"{stage}: в мете вариант {meta.get('var')!r}, в реестре {ST14[stage]['var']!r}")
        out = [LABEL12[x] for x in BASE14]
    elif stage in ST12:
        if meta.get("var") != ST12[stage]["var"]:
            raise ValueError(f"{stage}: в мете вариант {meta.get('var')!r}, в реестре {ST12[stage]['var']!r}")
        out = [LABEL12[x] for x in BASE12[ST12[stage]["var"]]]
    elif stage in ST11:
        out = [D0, W0, M0, EXT11[ST11[stage]["var"]]]
    elif stage in ST10:
        out = [D0, W0, M0] + ([J10] if ST10[stage]["jump"] else [])
    elif stage.startswith(PREFIX13):
        out = list(H13) + ([("j", "jump / rv_d")] if meta.get("jump") else [])
    else:
        raise ValueError(f"состав опоры ступени {stage} не описан в tabl_baza")
    return out


def base_notes(meta: dict) -> list:
    """Особенности опоры из меты: окно оценки, усадка."""
    out = []
    if meta.get("W"):
        out.append(f"коэффициенты оценены по последним {meta['W']} годам перед прогнозным")
    if meta.get("alpha"):
        out.append(f"base_margin = α·опора + (1 − α)·среднее ln RV обучающей части, α = {meta['alpha']:g}")
    if meta.get("floor_final") is not None:
        out.append(f"d0, w0, m0 и цель оценки опоры ограничены снизу {st12_har.FLOOR_PCT:g}-м процентилем RV обучающих строк модели (цель деревьев не меняется)")
    if meta.get("v0_bounds_final") is not None:
        out.append("v0 строк валидации и прогноза ограничен [min, max] значений v0 обучающих строк модели (своя бумага, свой якорь; у модели настройки и итоговой границы свои); "
                   "МНК опоры и обучение деревьев границами не затрагиваются")
    return out


def tree_inputs(stage: str, n: int) -> tuple:
    """(перечень имён | None, описание): входы деревьев ступени; перечень сверяется с числом n из меты. Ступени с отбором признаков (g12 / gp12) — `tabl_otbor`."""
    stage = base_of(stage)
    if stage in ST14:
        names = list(OWN_NAMES) + list(TREE_EXTRA)
    elif stage in ST12:
        names = cols12(list(OWN_NAMES))
    elif stage in ST11:
        names = cols11(ST11[stage]["var"], list(OWN_NAMES))
    elif stage in ST10:
        names = cols10(list(OWN_NAMES))
    elif n == len(OWN_NAMES):
        names = list(OWN_NAMES)
    else:
        return None, f"{n} входов; перечень в мете ячеек не сохранён"
    if len(names) != n:
        raise ValueError(f"{stage}: в мете {n} входов, в реестре {len(names)}")
    extra = names[len(OWN_NAMES):]
    return names, f"{n}: собственные признаки бумаги ({len(OWN_NAMES)})" + "".join(f" + {e}" for e in extra)
