"""Чтение рядов Г7п и флагов панели `panel_r7` для разбора потерь (Z18). Только full и T2019; Y2026 и всё позже 27.02.2026 не читаются.

Срез — (имя среза, горизонт): `full`, `bez2022` (full без года даты прогноза 2022), `T2019`. Флаги — только те, что известны на дату прогноза:
`gap_tp` — в день цели гэп (множество из панелей h1/h5), `gap_izv` — и он известен на d по строгому правилу (`div_s_okno`),
`gap_izv_m` — по мягкому (`div_m_okno`: рекомендация СД, `announce_pit ≤ d`); `gap_neizv`, `gap_neizv_m` — гэп в tp, не известный
на d по строгому (мягкому) правилу.
`posle_dlin` — НЕ флаг панели: выведен из дат панели (разрыв от цели до предыдущей даты календаря панели ≥ 4 суток).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import chtenie, puti
from . import razbor_yadro as ya

KRUG7 = puti.REPO / "data/regen/gl3v_gibrid/krug_7"
PANEL = puti.REPO / "data/regen/gl3v_gibrid/panel_r7"
SREZY = ("full", "bez2022", "T2019")
HORIZONTY = (1, 5, 22)
PERIOD = {"full": "full", "bez2022": "full", "T2019": "T2019"}
CELI = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
M17_G7P = {("full", 1): 0.29184, ("full", 5): 0.56321, ("full", 22): 0.73666, ("T2019", 1): 0.22534, ("T2019", 5): 0.34099, ("T2019", 22): 0.39538}
M17_BEZ2022 = {1: 0.2556, 5: 0.3483, 22: 0.4537}  # отчёт круга 7, п. 3
FLAGI = ("gap_tp", "gap_izv", "gap_izv_m", "gap_neizv", "gap_neizv_m", "div_okno", "vyh_tp", "vyh_d", "posle_dlin", "cbr_okno", "skachok_d", "ryn_vyshe")
_KOLONKI = ["ticker", "date", "tp", "div_s_okno", "div_m_okno", "div_s_gap_tp", "div_m_gap_tp", "vyh_d", "vyh_tp", "cbr_okno", "s_skachok_flag", "s_rynok_otkl"]
SHA_LOG: dict = {}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _prochitat(p: Path, kolonki=None) -> pd.DataFrame:
    """parquet с охраной дат (позже 27.02.2026 — отказ) и записью sha256."""
    SHA_LOG[p.name] = _sha(p)
    d = pd.read_parquet(p, columns=kolonki)
    if d["date"].max() > pd.Timestamp("2025-12-31") or d["tp"].max() > chtenie.GRANICA:
        raise ValueError(f"{p.name}: даты за пределами 2017–2025 (цель до 27.02.2026) — охрана данных")
    return d


def ryad_g7p(period: str, h: int) -> pd.DataFrame:
    return _prochitat(KRUG7 / f"G7p_{period}_h{h}.parquet")


def panel(period: str, h: int, kolonki=None) -> pd.DataFrame:
    return _prochitat(PANEL / f"PANEL_R7_{period}_h{h}.parquet", kolonki)


def dni_gepa(period: str) -> set:
    """Дни дивидендного гэпа (бумага, дата): объединение `div_s_gap_tp` и `div_m_gap_tp` панелей h1 и h5. Гэп, объявленный
    позже даты прогноза h1/h5, во флагах панели не отмечен — такие дни здесь не видны."""
    s: set = set()
    for h in (1, 5):
        p = panel(period, h, ["ticker", "date", "tp", "div_s_gap_tp", "div_m_gap_tp"])
        m = (p["div_s_gap_tp"].fillna(0) > 0) | (p["div_m_gap_tp"].fillna(0) > 0)
        s |= set(zip(p.loc[m, "ticker"], p.loc[m, "tp"]))
    return s


def kalendar(period: str) -> pd.Series:
    """Даты календаря панели: все даты прогноза и цели панелей трёх горизонтов (цели h22 заходят за последнюю дату прогноза)."""
    return pd.concat([panel(period, h, ["date", "tp"])[c] for h in HORIZONTY for c in ("date", "tp")])


def posle_dlin(tp: pd.Series, kalendar: pd.Series) -> np.ndarray:
    """Цель — день после длинных выходных: от предыдущей даты календаря ≥ 4 суток (первая дата календаря — нет)."""
    kal = np.sort(pd.unique(kalendar))
    i = np.searchsorted(kal, tp.to_numpy().astype("datetime64[ns]"), side="left") - 1
    prev = kal[np.clip(i, 0, None)]
    dni = (tp.to_numpy().astype("datetime64[ns]") - prev) / np.timedelta64(1, "D")
    return (i >= 0) & (dni >= 4)


def flagi(period: str, h: int, ryad: pd.DataFrame) -> pd.DataFrame:
    """Флаги по ключу (ticker, date) строк `ryad`; в панели нет ключа или расходится tp — ошибка."""
    p = panel(period, h, _KOLONKI)
    p = p.merge(ryad[["ticker", "date", "tp"]], on=["ticker", "date"], how="right", suffixes=("", "_r"), validate="one_to_one")
    if p["tp"].isna().any() or (p["tp"] != p["tp_r"]).any():
        raise ValueError(f"панель {period} h{h}: нет ключа или tp расходится с рядом Г7п")
    z = lambda c: p[c].fillna(0).to_numpy() > 0  # noqa: E731
    gep = set(dni_gepa(period))
    gap = np.array([(t, x) in gep for t, x in zip(p["ticker"], p["tp"])])
    out = pd.DataFrame({
        "gap_tp": gap, "gap_izv": gap & z("div_s_okno"), "gap_izv_m": gap & z("div_m_okno"), "gap_neizv": gap & ~z("div_s_okno"),
        "gap_neizv_m": gap & ~z("div_m_okno"), "div_okno": z("div_s_okno"), "vyh_tp": z("vyh_tp"), "vyh_d": z("vyh_d"),
        "posle_dlin": posle_dlin(p["tp"], kalendar(period)), "cbr_okno": z("cbr_okno"),
        "skachok_d": z("s_skachok_flag"), "ryn_vyshe": p["s_rynok_otkl"].fillna(-1).to_numpy() > 0,
    })
    return out


def srez(imya: str, h: int, s_flagami: bool = True) -> pd.DataFrame:
    """Подготовленный срез: ряд Г7п (М17-строки), веса среза, флаги. `bez2022` — год даты прогноза ≠ 2022, веса заново."""
    if imya not in SREZY:
        raise ValueError(imya)
    ry = ryad_g7p(PERIOD[imya], h)
    if imya == "bez2022":
        ry = ry[ry["date"].dt.year != 2022].reset_index(drop=True)
    d = ya.podgotovka(ry)
    fl = d[["ticker", "date"]].merge(ry[["ticker", "date", "loss"]], on=["ticker", "date"], how="left", validate="one_to_one")["loss"]
    if not np.array_equal(fl.to_numpy(), d["loss"].to_numpy()):
        raise ValueError("loss в ряде Г7п расходится с QLIKE(f, rv)")
    if d["ticker"].nunique() != 17:
        raise ValueError(f"бумаг {d['ticker'].nunique()} из 17")
    if s_flagami:
        d = pd.concat([d, flagi(PERIOD[imya], h, d)], axis=1)
    return d
