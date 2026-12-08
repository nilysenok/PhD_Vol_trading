"""Z04: сборка расширенной панели `PANEL_R_{full,T2019,Y2026}_h*` — базовая панель Z01 (те же ключи и столбцы) плюс новые столбцы."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1s import events as K1S

from . import panel, puti, rasshir_kalendar as KL, rasshir_ryady as R, rasshir_sostoyanie as S

OUT = puti.REPO / "data/regen/gl3v_gibrid/panel_r"
SOSEDI = {5: (1,), 22: (1, 5)}
KOMP = ("harj", "lgbm", "xgb", "xgb_opora")


def fajl(period: str, h: int):
    return OUT / f"PANEL_R_{period}_h{h}.parquet"


def prisoedinit(p: pd.DataFrame, d: pd.DataFrame, col: str, src: str = "f") -> pd.DataFrame:
    """Столбец `col` из таблицы `d` (ticker, date, `src`) по ключу панели; дубли ключа в источнике — ошибка."""
    if d.duplicated(["ticker", "date"]).any():
        raise ValueError(f"{col}: дубли (ticker, date) в источнике")
    m = p[["ticker", "date"]].merge(d[["ticker", "date", src]].rename(columns={src: col}), on=["ticker", "date"], how="left")
    p[col] = m[col].to_numpy()
    return p


def sobytiya(hist: pd.DataFrame):
    """(строгие, мягкие) события с датой гэпа; календарь сессий — даты истории."""
    cal = np.sort(hist["date"].unique())
    return EV.with_gap(K1S.load(True, True), cal), EV.with_gap(K1S.load(True, False), cal)


def svedeniya(p: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Признаки состояния, календарь, дивиденды (s — строгое, m — мягкое правило), заседания ЦБ — присоединяются к `p`."""
    st = S.priznaki(hist)
    p = p.merge(st, on=["ticker", "date"], how="left")
    p["s_razbros"] = S.razbros(p)
    p = pd.concat([p, KL.kalendar(p)], axis=1)
    ev_s, ev_m = sobytiya(hist)
    close = hist[["ticker", "date", "close"]]
    for pre, ev in (("div_s_", ev_s), ("div_m_", ev_m)):
        p = pd.concat([p, KL.dividendy(p, ev, close).add_prefix(pre)], axis=1)
    return pd.concat([p, KL.zasedaniya(p, KL.cbr_chitat())], axis=1)


def sosedi(p: pd.DataFrame, period: str, h: int) -> pd.DataFrame:
    """Прогнозы соседних горизонтов на ту же дату прогноза d (известны на d): h1 → h5, h22; h5 → h22."""
    for g in SOSEDI.get(h, ()):
        b = pd.read_parquet(panel.fajl(period, g))
        for c in KOMP:
            p = prisoedinit(p, b.assign(f=b[f"f_{c}"]), f"f_h{g}_{c}")
    return p


def postroit(period: str, h: int, hist: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_parquet(panel.fajl(period, h))
    for n in R.NAMES:
        d = R.ryad(n, period, h)
        if d is None:
            p[n] = np.nan
        else:
            p = prisoedinit(p, d, n)
    p = sosedi(p, period, h)
    n0 = len(p)
    p = svedeniya(p, hist)
    if len(p) != n0 or p.duplicated(["ticker", "date"]).any():
        raise ValueError("число строк или уникальность ключа изменились")
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def zapisat(hist: pd.DataFrame) -> list:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for period in panel.OKNO:
        for h in puti.HORIZONTY:
            p = postroit(period, h, hist)
            p.to_parquet(fajl(period, h), index=False)
            out.append((period, h, len(p), int(p["v_m17"].sum()), puti.sha256(fajl(period, h))))
    return out
