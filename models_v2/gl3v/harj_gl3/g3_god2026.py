"""HARJ-GLAVA3: якорь 2026 движком `harj_pod` без правки движка. Правило якоря года Y: обучение — пары бумаги с датой раньше 01.01.(Y−1) (для 2026: дата ≤ 31.12.2024), цель закрыта до 01.01.Y (≤ 31.12.2025), окно 5,5 года, фильтр —
по этому обучению. Панель — основная, до 03.02.2026 (`g3_ohrana.read_panel`); год якоря подставляется на время вызова (`pd_spec.FULL_YEARS`), движок и его проверки (`pit_check`) работают как есть.
Контроль: якорь 2025 на той же расширенной панели равен рядам `ITOG2/ryady` до 1e-12 — добавление строк 2026 прошлого не меняет."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog2 import i2_dannye as Dn, i2_spec as S2
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P

from . import g3_konst as K, g3_ohrana as O

RCOLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]


class AnchorError(Exception):
    """Обучение якоря нарушает границы правила (учится на годе, который ему не положен)."""


def run_anchor(p: pd.DataFrame, c: P.Cell, h: int, year: int) -> tuple:
    """(кадр прогнозов якоря `year`, сведения): движок `E.forecast` с годом якоря на время вызова; даты и цели — не позже LIMIT."""
    with mock.patch.object(P, "FULL_YEARS", (year,)):
        fr, info = Dn.capture(lambda: E.forecast(p, c, h, "full"), p["date"].to_numpy())
    O.assert_limit(fr["date"], f"прогнозы якоря {year}, h{h}")
    O.assert_limit(fr["tp"], f"цели якоря {year}, h{h}")
    return fr, info


def check_anchor(info: dict, year: int, n_min: int = P.N_MIN) -> dict:
    """Обучение якоря `year`: дата пары ≤ 31.12.(year−2), цель закрыта до 01.01.year, не меньше n_min пар на бумагу; иначе AnchorError. Возвращает {'max_date', 'max_tp', 'n_min'}."""
    label = f"{year}-01-01"
    pit = info[label]["_pit"]
    dmax, tmax = pd.Timestamp(pit["max_date"]), pd.Timestamp(pit["max_tp"])
    if dmax > pd.Timestamp(year - 2, 12, 31):
        raise AnchorError(f"якорь {year}: обучение содержит дату {dmax.date()} позже 31.12.{year - 2}")
    if tmax > pd.Timestamp(year - 1, 12, 31):
        raise AnchorError(f"якорь {year}: цель обучающей пары {tmax.date()} не закрыта до 01.01.{year}")
    nn = min(v["n"] for k, v in info[label].items() if k != "_pit")
    if nn < n_min:
        raise AnchorError(f"якорь {year}: у бумаги {nn} пар < {n_min}")
    return {"max_date": pit["max_date"], "max_tp": pit["max_tp"], "n_min": int(nn)}


def forecasts_2026(p: pd.DataFrame, c: P.Cell) -> dict:
    """{h: кадр прогнозов 2026 года (дата цели ≤ 03.02.2026)} и {h: сведения проверки якоря}: (frames, checks)."""
    out, chk = {}, {}
    for h in K.HORIZONS:
        fr, info = run_anchor(p, c, h, K.YEAR_2026)
        chk[h] = check_anchor(info, K.YEAR_2026)
        out[h] = fr[(fr["date"].dt.year == K.YEAR_2026) & (fr["tp"] <= K.LIMIT)].reset_index(drop=True)
    return out, chk


def control_2025(p: pd.DataFrame, c: P.Cell) -> dict:
    """{h: max относительное расхождение f якоря 2025 на расширенной панели и в рядах ITOG2}; строки и признаки замены равны или ошибка."""
    res = {}
    for h in K.HORIZONS:
        fr, _ = run_anchor(p, c, h, 2025)
        ref = pd.read_parquet(K.RYADY / f"HARJ_{K.SEL_ID}_h{h}.parquet")
        ref = ref[ref["step"] == 2025].sort_values(["ticker", "date"]).reset_index(drop=True)
        fr = fr.sort_values(["ticker", "date"]).reset_index(drop=True)
        same = len(fr) == len(ref) and (fr["date"].to_numpy() == ref["date"].to_numpy()).all() and (fr["ticker"].to_numpy() == ref["ticker"].to_numpy()).all()
        if not same or not (fr["repl"].to_numpy() == ref["repl"].to_numpy()).all() or not np.array_equal(fr["rv"].to_numpy(), ref["rv"].to_numpy()):
            raise AnchorError(f"h{h}: якорь 2025 на расширенной панели не совпал с рядами ITOG2 (ключи, rv или замены)")
        res[h] = float(np.max(np.abs(fr["f"].to_numpy() / ref["f"].to_numpy() - 1.0)))
    return res


def series_frame(fr: pd.DataFrame) -> pd.DataFrame:
    """Столбцы рядов ITOG2 (ticker, date, tp, f, rv, step, repl); step — год якоря."""
    d = fr[RCOLS].copy()
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def cell() -> P.Cell:
    return S2.cell()
