"""Р7-K11V, K11B-1 (направление Б, h5): инструмент «линза шоковых дат» — только печать; не ступень, не ряд, не решение (карточка `C11_CARD_h5.md` разд. 4.1, 6.1; ARH11_B 1.3, 1.4, ❓ 3).

  python3 -W ignore -m models_v2.gl3v.t4c11v.lens --write   пишет новый файл `docs/otchety/gl3v/T4/C11/B/LENS_h5.csv`; файл есть с иным содержимым — отказ (перезаписи нет)
  python3 -W ignore -m models_v2.gl3v.t4c11v.lens --check   пересчитывает и сверяет с файлом, ничего не пишет (код возврата 1 при расхождении)

Блоки CSV (плюс «к P5½» — ряд лучше P5½):
 m17   — М17 рядов P5½, F5c, ANC, F⁰ (HAR-C + КЛ1), L (LightGBM + КЛ1): dev и full (среднее по бумагам средних QLIKE бумаги, Д7);
 lens  — шоковые даты = 1 % дат d (`max(1, n // 100)`) с наибольшей суммой QLIKE БАЗЫ P5½ по строкам даты d (не по потере кандидата, не по t⁺); преимущество ряда к P5½ на шоковых датах и на остальных:
         100·(1 − М17_ряда / М17_P5½) по подмножеству строк, М17 подмножества — среднее по бумагам;
 conc  — концентрация (full): доля 2022 года по d и доля крупнейшей даты t⁺ в М17; вклад = среднее по всем бумагам (Σ QLIKE бумаги в подмножестве / n_бумаги);
 sens  — чувствительность full P5½: прогноз ×k на парах с t⁺ ∈ [2022-02-22; 2022-03-24] (65 пар; не модель, а мера хрупкости метрики), М17 и прирост %.
Входы — PIN sha256 (C7/C8/C9 h5); живой FIX не читается; dev — даты и t⁺ ≤ 2021-12-31, full — даты ≤ 2025-12-31 и t⁺ < 2026-03-02 (иначе отказ). Флага «принято» в CSV нет (70)."""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c9 import kadr9 as K9, stupeni as ST

T4 = K9.T4
OUT = reestr.ROOT / "docs/otchety/gl3v/T4/C11/B/LENS_h5.csv"
DEV_END, FULL_END, STOP = pd.Timestamp("2021-12-31"), pd.Timestamp("2025-12-31"), pd.Timestamp("2026-03-02")
PIN = {"T4C7H5.unit_h5_O.pkl": "c12eb1f62f091f619e8e3eed242e686f7c786e33959261bf243c6a953cc3cac1",
       "T4C9H5.unit_h5_O.pkl": "e15e72f17ec7a57b550cac5aa538970fb23f70cadfec4ebb279aa68ad78af3b9",
       "T4C9H5.F.full_h5.parquet": "f62377f3d9fa550e84ada6a9bd5c6326fc9abc89dcbca6baecbd3130ad654419",
       "T4C8H5.unit_h5_O.pkl": K9.PIN["T4C8H5.unit_h5_O.pkl"], "T4C8H5.F.full_h5.parquet": K9.PIN["T4C8H5.F.full_h5.parquet"]}
SERIES = (("P5", "p5"), ("F5c", "f5c"), ("ANC", "anc"), ("F0", "lf0"), ("L", "ll"))
CAND = SERIES[1:]
FRAC = 0.01
WINDOW = (pd.Timestamp("2022-02-22"), pd.Timestamp("2022-03-24"))
KS = (1.05, 1.10, 1.20, 1.50)
COLS = ["block", "scope", "series", "param", "n", "value", "value2"]


class NotFrozen(Exception):
    """sha256 входа не совпал с PIN."""


class Border(Exception):
    """Кадр выходит за границу окна."""


def pinned(name: str) -> bytes:
    raw = (T4 / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN[name]}: линза отказана")
    return raw


def _unit(name: str):
    o = pickle.loads(pinned(name))
    u = o["u"] if "u" in o else o
    k = u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    return u, k


def guard(d: pd.DataFrame, scope: str) -> None:
    end = DEV_END if scope == "dev" else FULL_END
    if d["date"].max() > end or d["tp"].max() >= STOP or (scope == "dev" and d["tp"].max() > DEV_END):
        raise Border(f"{scope}: даты за границей окна ({end.date()}) или t⁺ ≥ {STOP.date()}")


def dev_frame() -> pd.DataFrame:
    u8, k = _unit("T4C8H5.unit_h5_O.pkl")
    u7, k7 = _unit("T4C7H5.unit_h5_O.pkl")
    u9, k9 = _unit("T4C9H5.unit_h5_O.pkl")
    for kk in (k7, k9):
        if not (kk[["date", "ticker"]].to_numpy() == k[["date", "ticker"]].to_numpy()).all():
            raise ValueError("ключи единиц C7/C8/C9 h5 не совпали")
    d = k.copy()
    d["lf0"], d["ll"], d["p5"] = np.asarray(u8["col"]["lf0"], float), np.asarray(u8["col"]["ll"], float), np.asarray(u8["series"]["F"], float)
    d["anc"], d["f5c"] = np.asarray(u7["series"]["ANC"], float), np.asarray(u9["series"]["F5c"], float)
    guard(d, "dev")
    return d


def full_frame() -> pd.DataFrame:
    def rd(name):
        x = pq.read_table(io.BytesIO(pinned(name))).to_pandas()
        x["date"], x["tp"] = pd.to_datetime(x["date"]), pd.to_datetime(x["tp"])
        return x[x["date"].dt.year <= FULL_END.year].sort_values(["date", "ticker"]).reset_index(drop=True)
    a, b = rd("T4C8H5.F.full_h5.parquet"), rd("T4C9H5.F.full_h5.parquet")
    if not (a[["date", "ticker"]].to_numpy() == b[["date", "ticker"]].to_numpy()).all():
        raise ValueError("ключи full C8/C9 не совпали")
    d = a[["date", "ticker", "y", "tp"]].copy()
    d["lf0"], d["ll"], d["p5"], d["anc"], d["f5c"] = a["lf0"].to_numpy(float), a["ll"].to_numpy(float), a["lnf"].to_numpy(float), a["lanc"].to_numpy(float), b["lnf"].to_numpy(float)
    guard(d, "full")
    return d


def qlike(d: pd.DataFrame, col: str) -> np.ndarray:
    return ST.qlike(d["y"].to_numpy(float), d[col].to_numpy(float))


def m17_mask(d: pd.DataFrame, lf, mask=None) -> float:
    """М17: среднее по бумагам средней QLIKE бумаги (по подмножеству строк); не среднее по строкам."""
    s = pd.Series(ST.qlike(d["y"].to_numpy(float), np.asarray(lf, float)))
    tk = d["ticker"].to_numpy()
    if mask is not None:
        s, tk = s[mask], tk[mask]
    return float(s.groupby(tk).mean().mean())


def shock_dates(d: pd.DataFrame, base: str = "p5", frac: float = FRAC) -> np.ndarray:
    """Шоковые даты d: `max(1, n_дат·frac)` дат с наибольшей суммой QLIKE БАЗЫ по строкам даты d."""
    s = pd.Series(qlike(d, base)).groupby(d["date"].to_numpy()).sum().sort_values(ascending=False, kind="stable")
    return s.index.to_numpy()[: max(1, int(len(s) * frac))]


def adv_pct(d: pd.DataFrame, cand: str, base: str, mask) -> float:
    return float(100 * (1 - m17_mask(d, d[cand], mask) / m17_mask(d, d[base], mask)))


def contrib(d: pd.DataFrame, col: str, mask, by=None) -> float:
    """Вклад подмножества строк в М17: среднее по ВСЕМ бумагам (Σ QLIKE бумаги в подмножестве / n_бумаги)."""
    q = pd.Series(qlike(d, col))
    n_i = q.groupby(d["ticker"].to_numpy()).size()
    s = q[mask].groupby(d["ticker"].to_numpy()[mask]).sum().reindex(n_i.index, fill_value=0.0)
    return float((s / n_i).mean())


def rows_of(d: pd.DataFrame, scope: str) -> list:
    out = []
    for nm, c in SERIES:
        out.append(dict(block="m17", scope=scope, series=nm, param="", n=len(d), value=m17_mask(d, d[c]), value2=np.nan))
    top = shock_dates(d)
    mt = np.isin(d["date"].to_numpy(), top)
    for nm, c in CAND:
        out.append(dict(block="lens", scope=scope, series=nm, param="shock_dates", n=len(top), value=adv_pct(d, c, "p5", mt), value2=adv_pct(d, c, "p5", ~mt)))
    return out


def full_rows(d: pd.DataFrame) -> list:
    out = []
    tot = {c: m17_mask(d, d[c]) for _, c in SERIES}
    yr = d["date"].dt.year.to_numpy() == 2022
    for nm, c in SERIES:
        q = pd.Series(qlike(d, c))
        g = pd.DataFrame({"tk": d["ticker"].to_numpy(), "tp": d["tp"].to_numpy(), "q": q})
        n_i = g.groupby("tk")["q"].size()
        top = g.groupby(["tk", "tp"])["q"].sum().unstack(fill_value=0.0).div(n_i, axis=0).mean(axis=0).sort_values(ascending=False)
        out.append(dict(block="conc", scope="full", series=nm, param="share_2022", n=int(yr.sum()), value=contrib(d, c, yr) / tot[c], value2=contrib(d, c, yr)))
        out.append(dict(block="conc", scope="full", series=nm, param=f"top_tp_{top.index[0].date()}", n=1, value=float(top.iloc[0] / tot[c]), value2=float(top.iloc[0])))
    sh = ((d["tp"] >= WINDOW[0]) & (d["tp"] <= WINDOW[1])).to_numpy()
    for k in KS:
        m = m17_mask(d, d["p5"].to_numpy() + np.where(sh, np.log(k), 0.0))
        out.append(dict(block="sens", scope="full", series="P5", param=f"k={k}", n=int(sh.sum()), value=m, value2=100 * (1 - m / tot["p5"])))
    return out


def build() -> str:
    dv, fl = dev_frame(), full_frame()
    df = pd.DataFrame(rows_of(dv, "dev") + rows_of(fl, "full") + full_rows(fl), columns=COLS)
    return df.to_csv(index=False, float_format="%.10g")


def write(path: Path = OUT) -> str:
    s = build()
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") == s:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(s, encoding="utf-8")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return "записан"


def check(path: Path = OUT) -> list:
    path = Path(path)
    if not path.exists():
        return [f"нет {path.name}"]
    return [] if path.read_text(encoding="utf-8") == build() else [f"{path.name}: не совпал с пересчётом"]


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        raise SystemExit(__doc__)
    if argv[0] == "--write":
        print(write())
        return 0
    bad = check()
    print("lens check:", "ок" if not bad else "; ".join(bad))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
