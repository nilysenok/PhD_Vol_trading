"""Р11-MAP: кадры dev (t⁺ ≤ 2021-12-31) — гибрид и соперники на одном ключе (date, ticker); потери QLIKE по строкам.

Гибрид — из блока `hybrid` манифеста R12 (`frame.file`, столбец `lnf`, логарифм). Точные версии — `stat.series.find_version`
(HAR-J, XGBoost, LightGBM, HAR-C h5); HAR-C h22 — ряд T1c9.HARC22 + КЛ1 по закрытым парам (путь `stat.r11_eval`, без обучения);
GRU — справочный ряд `KAL.GRU.KL1.dev.h*` (не версия R12). Зёрна усредняются в потерях (толкование (61)). Только чтение.
Манифест R12 — из архива `FIX/arhiv/FIX_h<h>_ac7437be.json` (`common.fixrel`, выпуск 12, коммит 93f1170d), не живой `FIX/FIX_h<h>.json`: после следующей заморозки числа карты не меняются (класс № 178/215/222).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import fixrel
from ..common.data import ROOT
from .inputs import DEV_END

REV, RELEASE, COMMIT = "ac7437be", 12, "93f1170d"  # архив выпуска R12: суффикс имени, номер выпуска, коммит внутри манифеста

NAMES = ("HAR-J", "XGBoost", "LightGBM", "HAR-C", "GRU")
EXACT = {5: {"HAR-J": ("T1c10.E1", "KL1"), "XGBoost": ("T2S2.D1", "KL1"), "LightGBM": ("T3S2.R2", "KL1"), "HAR-C": ("T1-C3B-HARC-F", "KL1")},
         22: {"HAR-J": ("UPR8.HJ22.N1", "KL0"), "XGBoost": ("T2S4.Kc", "KL0"), "LightGBM": ("T3c3.F3", "KL0")}}
HYB_ID = {5: "T4C9H5.F", 22: "T4C9H22.F"}
HARC22 = "data/regen/gl3v/T1/T1c9.HARC22.full.h22.parquet"
GRU = "data/regen/gl3v/KAL/KAL.GRU.KL1.dev.h{h}.parquet"


def qlike(rv, f):
    """QLIKE = r − ln r − 1, r = rv/f (одно определение проекта, `common.evalq.qlike`)."""
    r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1.0


def hybrid_dev(h: int, root=ROOT) -> pd.DataFrame:
    """Гибрид на dev: строки с t⁺ ≤ 2021-12-31 (фильтр parquet: строки позже не материализуются); столбцы date, ticker, tp, y, lnf."""
    m = fixrel.load(h, REV, RELEASE, COMMIT, root)["hybrid"]
    if m["id"] != HYB_ID[h] or not m["frame"]["log"] or m["frame"]["forecast"] != "lnf":
        raise SystemExit(f"гибрид h{h}: манифест описывает {m['id']}, ожидался {HYB_ID[h]} (lnf, логарифм)")
    d = pd.read_parquet(root / m["frame"]["file"], columns=["date", "ticker", "tp", "y", "lnf"], filters=[("tp", "<=", DEV_END)])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    if len(d) and d["tp"].max() > DEV_END:  # цель за границей dev (мутация № 15): отказ
        raise SystemExit(f"гибрид h{h}: t⁺ {d['tp'].max().date()} позже {DEV_END.date()}")
    if not (d["y"] > 0).all() or not np.isfinite(d["lnf"]).all() or d.duplicated(["date", "ticker"]).any():
        raise SystemExit(f"гибрид h{h}: y ≤ 0, ln F не конечен или дубли ключей")
    return d.sort_values(["date", "ticker"]).reset_index(drop=True)


def opponent_frames(name: str, h: int, root=ROOT) -> list:
    """Кадры (date, ticker, rv, f) по зёрнам соперника; строки позже dev отбрасываются сразу."""
    from ..stat import series as S  # noqa: PLC0415
    if name == "GRU":
        fr = [S.read_frame(root / GRU.format(h=h))]
    elif name == "HAR-C" and h == 22:
        fr = S.calibrate_raw([S.read_frame(root / HARC22)], 22, "KL1")
    else:
        sid, kl = EXACT[h][name]
        with S.use_snapshot(fixrel.snapshot(REV, RELEASE, COMMIT, root)):  # версия — из манифеста R12, не из живого
            fr = S.version_frames(S.find_version(h, sid, kl), "full")
    return [f[f["date"] <= DEV_END].reset_index(drop=True) for f in fr]


def _join(key: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Прогноз соперника на ключ гибрида: строго по (date, ticker), без сдвигов."""
    return key.merge(f[["date", "ticker", "rv", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")


def build(hyb: pd.DataFrame, opps: dict) -> pd.DataFrame:
    """Таблица потерь на ключе гибрида: date, ticker, tp, year (год t⁺), y, F и по столбцу на соперника.

    Соперник обязан покрыть все ключи гибрида (иначе отказ), факт RV сверяется строго (rtol 1e-9); потери зёрен усредняются."""
    out = hyb[["date", "ticker", "tp", "y"]].copy()
    out["year"] = out["tp"].dt.year
    out["F"] = qlike(hyb["y"], np.exp(hyb["lnf"]))
    key = hyb[["date", "ticker", "y"]]
    for name, frames in opps.items():
        ls = []
        for f in frames:
            m = _join(key, f)
            if m["f"].isna().any():
                raise SystemExit(f"{name}: нет {int(m['f'].isna().sum())} ключей гибрида")
            if not np.allclose(m["rv"].to_numpy(float), m["y"].to_numpy(float), rtol=1e-9, atol=0):
                raise SystemExit(f"{name}: факт RV ≠ y гибрида")
            if not (m["f"] > 0).all():
                raise SystemExit(f"{name}: прогноз ≤ 0")
            ls.append(qlike(m["y"], m["f"]))
        out[name] = np.mean(ls, axis=0)
    return out


def load(h: int, root=ROOT) -> pd.DataFrame:
    """Реальный путь: гибрид dev и все соперники h → таблица потерь."""
    return build(hybrid_dev(h, root), {n: opponent_frames(n, h, root) for n in NAMES})
