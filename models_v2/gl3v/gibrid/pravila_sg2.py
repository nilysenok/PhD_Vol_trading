"""Z46, К23 (часть Г, дополнение 09.12.2026): слой Сг2 — сезонное слагаемое дивидендного гэпа с g² самого прошлогоднего события (поверх Г19д).

Обёртка над `pravila_sg` (метка, окна ±10 и ±60 сессий, снятие метки, ближайший гэп, q с приором 1/21 и пересчётом раз в месяц, контроль +60 сессий — вызов без изменений). Единственное отличие — источник g²(прошлый):
не `div_s_g2` строки той же ленты (горизонта слоя) с tp = день гэпа, как в части А (`pravila_sg`), а значение, которое основа ставит на день гэпа события: `div_s_g2` строки h1-панели того же периода с tp = день гэпа
(прогноз дня гэпа, сделанный предыдущей сессией, когда событие известно; ноль, если на ту дату событие не известно, или строки h1 нет — слагаемого нет). Метка и q от наличия строки h1 не зависят (определение метки — как в части А). На h1 слой совпадает с Сг побитно.
Мутации — крючки `pravila_sg` (`godovshchina`, `proshlyj_izvesten`, `data_novogo`, `granica_q`, `vybrat_gap_g2` — (г): g² гэпа текущего года).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_sg as SG


def g2_h1(P: pd.DataFrame, H1: pd.DataFrame) -> np.ndarray:
    """g² строк h1-панели `H1` (ticker, tp, div_s_g2) на ключ (бумага, tp) строк `P`: на строке `P` с tp — значение, которое основа ставит на день tp (h1, прогноз сделан сессией раньше); нет строки — 0. Ключ h1 должен быть уникален."""
    s = H1.set_index(["ticker", "tp"])["div_s_g2"]
    if not s.index.is_unique:
        raise ValueError("h1-панель: повтор ключа (бумага, tp)")
    return np.nan_to_num(s.reindex(pd.MultiIndex.from_arrays([P["ticker"], P["tp"]])).to_numpy(float))


def sloj(P: pd.DataFrame, H1: pd.DataFrame, ev: pd.DataFrame, cal, c, sdvig: int = 0) -> dict:
    """Слагаемое слоя Сг2 по строкам `P` — `pravila_sg.sloj` на панели с g² из h1 (`g2_h1`); `H1` — панель h1 того же периода (для h1 — сама `P`)."""
    return SG.sloj(P.assign(div_s_g2=g2_h1(P, H1)), ev, cal, c, sdvig)


def slagaemoe(s: dict, c) -> np.ndarray:
    """q·c·g²(прошлый) на помеченных строках (иначе 0) при коэффициенте `c` — как `pravila_sg.sloj`; нужно сборке Г20, где c — коэффициент собранной цепочки."""
    return np.where(s["metka"], s["q"] * np.asarray(c, float) * s["g2"], 0.0)
