"""Слой ДВ (Z09, карточка К09): дивидендный гэп в строках сессий выходного дня — новый порядок множителя и слагаемого g².

Строка ДВ — цель в день гэпа (`div_s_gap_tp` = 1, строгое правило известности) и строка стоит в ячейке слоя В2 (`vyh_d` или `vyh_tp` = 1): именно там множитель сессии умножает весь прогноз, включая g².
Новый порядок на строках ДВ: F = m·Э⁰ + g², где Э⁰ — ансамбль тех же правил с теми же весами (оценены по рядам пула с g²), применёнными к рядам без g²; m — множитель слоя (В2 или В3).
Множители оцениваются по строкам без гэпа: строка ДВ для оценки никогда не известна (`tp_ocenki` — «дата цели» в далёком будущем), но множитель для неё считается тем же движком.
На прочих строках F = m·Э. Строгое чтение «цель — выходная сессия» (`vyh_tp` = 1) на панелях даёт 0 строк (отступление: раздел «Отступления» отчёта) — `maska_strogo` для справочной таблицы.
"""
from __future__ import annotations

import numpy as np

from . import pravila_p as PP, pravila_p3 as P3, pravila_v as V

NIKOGDA = np.datetime64("2100-01-01")  # дата цели «в будущем»: строка не входит ни в одну оценку


def maska(gap, yach) -> np.ndarray:
    """Строки ДВ: гэп на дату цели и ячейка слоя выходных (номер ячейки 1…3)."""
    return (np.asarray(gap, float) == 1) & (np.asarray(yach) > 0)


def maska_strogo(gap, vyh_tp) -> np.ndarray:
    """Строгое чтение карточки: цель — и день гэпа, и сессия выходного дня (справочно)."""
    return (np.asarray(gap, float) == 1) & (np.asarray(vyh_tp, float) == 1)


def tp_ocenki(tp, iskl) -> np.ndarray:
    """Даты цели для оценки множителей: у исключённых строк (ДВ) — `NIKOGDA`, поэтому ни на какую дату они не известны (мутация «строки гэпа не исключены» — подмена этой функции)."""
    tp = np.array(tp, "datetime64[ns]")
    if iskl is not None:
        tp[np.asarray(iskl, bool)] = NIKOGDA
    return tp


def formula(m, E0, g2) -> np.ndarray:
    """Новый порядок: F = m·Э⁰ + g² (мутация «старый порядок» — подмена на m·(Э⁰ + g²))."""
    return np.asarray(m, float) * np.asarray(E0, float) + np.asarray(g2, float)


def primenit(m, E, E0, g2, dv) -> np.ndarray:
    """Прогноз слоя: на строках ДВ m·Э⁰ + g², на прочих m·Э (Э — ансамбль по рядам с g²)."""
    m, E, dv = np.asarray(m, float), np.asarray(E, float), np.asarray(dv, bool)
    return np.where(dv, formula(m, E0, g2), m * E)


def pravila(dd, df, cols, nuzhen_e0: bool = True) -> dict:
    """Э, Э+ (по рядам `dd` с g²) и Э⁰+ — те же десять правил с теми же весами, применёнными к рядам `df` без g² (`nuzhen_e0` = False — Э⁰+ = Э+, строк ДВ нет).

    Веса (P2, P4, P3, P2с) оцениваются по `dd` на строках с tp ≤ d, как в круге 5; Э⁰ — только их применение к рядам без g² на тех же строках."""
    pul = PP.Pul(dd, cols)
    it = pul.schitat()
    v3, v2s = P3.vesa_p3(pul), P3.vesa_p2s(pul)
    F10 = np.column_stack([it.F, P3.prognoz_p3(pul, v3), P3.prognoz_p2s(pul, v2s)])
    out = dict(E=V.ansambl(it.F), Eplus=V.ansambl(F10), vesa_p3=v3, vesa_p2s=v2s, vesa_pravil=it.vesa)
    if not nuzhen_e0:
        return out | dict(Eplus0=out["Eplus"])
    p0 = PP.Pul(df, cols)
    F0 = [np.exp(p0.R.LF.mean(axis=1)), np.exp(p0.LX.mean(axis=1))] + [p0.prognoz(it.vesa[p], p.endswith("log") or p.startswith("P4")) for p in PP.IMENA[2:]]
    return out | dict(Eplus0=V.ansambl(np.column_stack(F0 + [P3.prognoz_p3(p0, v3), P3.prognoz_p2s(p0, v2s)])))
