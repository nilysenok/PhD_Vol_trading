"""Р6-K8A, K8-0: кадры цикла 8 (C8) по h = 1, 5, 22 — ряды B0, LIN (h1), ANC (h5), ядро F⁰, каналы L, X и M = √(X·L). Только чтение; QLIKE не считается.

Все ln-ряды гибридов (B0, LIN, ANC, ln F⁰ единицы) берутся из архивных единиц цикла 5 и 7 с проверкой sha256 файла (PIN ниже; толкование (114), класс № 222 (б), Ж-318 п. 1):
- h1: B0 — `T4C5H1.unit_h1_O.pkl`, LIN и F⁰ — `T4C7H1.unit_h1_O.pkl` (`series["LIN"]`, `series["F0"]`); B0 обеих единиц обязан совпасть побитно;
- h5: ANC и F⁰ — `T4C7H5.unit_h5_O.pkl`; B0 кадра h5 = ANC (база цикла 8, карточка h5 разд. 1);
- h22: B0 = L — `T4C5H22.unit_h22_O.pkl`.
Каналы X, L и ядро — кадр C7 (`t4c7.inputs`: PIN sha рядов, блок скачков ядра). Живой FIX НЕ читается: кадр C7 собран здесь из его публичных функций без `live_versions`.
Файл читается один раз в байты, sha считается с этих же байт, затем они же распаковываются (без окна между проверкой и чтением).
Столбцы кадра: date, ticker, tp, y, lb0, lf0, lx, ll, lm (= ½(lx + ll), M = √(X·L)); h1 — llin, h5 — lanc. dev: даты и t⁺ ≤ 2021-12-31."""
from __future__ import annotations

import argparse
import hashlib
import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c7 import inputs as I

T4 = I.ROOT / "data/regen/gl3v/T4"
DEV_END = I.DEV_END
PIN_UNITS = {  # sha256 архивных единиц (файлы рабочей копии — ссылки на основную; перезаписывать нельзя)
    "T4C5H1.unit_h1_O.pkl": "e8cac42ed5d20030ac5449bd5e285b6b3c735ce64ce3a4ecc2852ffc70309ae7",
    "T4C7H1.unit_h1_O.pkl": "09b3f9042888375a3a812e06b2b2b18d7a1cef274c738e128357ea56c5e229d9",
    "T4C7H5.unit_h5_O.pkl": "c12eb1f62f091f619e8e3eed242e686f7c786e33959261bf243c6a953cc3cac1",
    "T4C5H22.unit_h22_O.pkl": "f6ee7a34822150e394a1970fbc9628594dfe87a0383d38f61739c722cc1132e5",
}
SOURCES = {  # h -> (единица цикла 5 или None, единица цикла 7 или None)
    1: ("T4C5H1.unit_h1_O.pkl", "T4C7H1.unit_h1_O.pkl"),
    5: (None, "T4C7H5.unit_h5_O.pkl"),
    22: ("T4C5H22.unit_h22_O.pkl", None),
}
ATOL_F0 = 1e-12


class NotFrozen(I.NotFrozen):
    """sha256 архивной единицы не совпал с PIN."""


class SpecMismatch(I.SpecMismatch):
    """Ключи, факт, длина или границы dev не совпали между компонентами."""


def load_unit(name: str) -> dict:
    """Единица по имени: sha256 байт против PIN, только затем распаковка тех же байт. Не из PIN или иной sha — NotFrozen."""
    if name not in PIN_UNITS:
        raise NotFrozen(f"{name}: нет в PIN_UNITS")
    raw = (T4 / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN_UNITS[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN_UNITS[name]} — единица подменена или пересчитана; счёт отказан")
    return pickle.loads(raw)


def _key(u: dict, name: str) -> pd.DataFrame:
    k = u["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    if k["date"].max() > DEV_END or k["tp"].max() > DEV_END:
        raise SpecMismatch(f"{name}: строки за границей dev 2021-12-31")
    return k


def _series(u: dict, name: str, n: int) -> dict:
    """ln-ряды единицы; ряд с положительной медианой — не ln (отказ, а не молчаливый log)."""
    out = {}
    for s, v in u["series"].items():
        v = np.asarray(v, float)
        if len(v) != n:
            raise SpecMismatch(f"{name}[{s}]: длина {len(v)} ≠ числа строк ключа {n}")
        if not np.nanmedian(v) < 0:
            raise SpecMismatch(f"{name}[{s}]: не ln-ряд (медиана ≥ 0)")
        out[s] = v
    return out


def c7_frame(h: int) -> pd.DataFrame:
    """Кадр C7 dev без чтения живого FIX: те же `check_core`, `verify`, `read_series`, что у `t4c7.inputs.frame`, но без `live_versions`."""
    K = I.keys(DEV_END, (h,))
    core, X, L = I.CORE[h], I.CHAN[h]["X"], I.CHAN[h]["L"]
    I.check_core(core)
    for s in (core, X, L):
        I.verify(s)
    rd = {n: I.read_series(s, h, "dev", K) for n, s in (("K", core), ("X", X), ("L", L))}
    b = rd["K"]
    for r in ("X", "L"):
        d = rd[r]
        if len(d) != len(b) or not (d["date"].values == b["date"].values).all() or not (d["ticker"].values == b["ticker"].values).all() \
                or not (d["tp"].values == b["tp"].values).all() or not np.allclose(d["rv"], b["rv"], rtol=1e-9, atol=0):
            raise SpecMismatch(f"h={h} канал {r}: ключи, t⁺ или факт не совпали с ядром")
    out = b[["date", "ticker", "tp"]].assign(y=b["rv"].to_numpy(float), lf0=b["lf"].to_numpy(float), lx=rd["X"]["lf"].to_numpy(float), ll=rd["L"]["lf"].to_numpy(float))
    out = out[out["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    return out.assign(lm=0.5 * (out["lx"] + out["ll"]))


def _align(fr: pd.DataFrame, key: pd.DataFrame, name: str) -> np.ndarray:
    """Строки кадра в порядке ключа единицы: (date, ticker, t⁺) один к одному, y совпадает."""
    pos = pd.Series(np.arange(len(fr)), index=pd.MultiIndex.from_frame(fr[["date", "ticker", "tp"]]))
    if pos.index.has_duplicates or len(fr) != len(key):
        raise SpecMismatch(f"{name}: число строк кадра C7 {len(fr)} ≠ ключа единицы {len(key)} или дубли ключа")
    ix = pos.reindex(pd.MultiIndex.from_frame(key[["date", "ticker", "tp"]])).to_numpy()
    if np.isnan(ix).any():
        raise SpecMismatch(f"{name}: ключ единицы не покрыт кадром C7 (date, ticker, t⁺)")
    ix = ix.astype(int)
    if not np.allclose(fr["y"].to_numpy()[ix], key["y"].to_numpy(float), rtol=1e-9, atol=0):
        raise SpecMismatch(f"{name}: y кадра C7 ≠ y единицы")
    return ix


def frame(h: int) -> pd.DataFrame:
    """Кадр C8 dev: строки в порядке ключа единицы (date, ticker). Все сверки — отказ SpecMismatch / NotFrozen."""
    if h not in SOURCES:
        raise ValueError(f"h = {h}: допустимы 1, 5, 22")
    n5, n7 = SOURCES[h]
    u5 = load_unit(n5) if n5 else None
    u7 = load_unit(n7) if n7 else None
    key = _key(u7 if u7 else u5, n7 or n5)
    if u5 and u7:  # единицы обязаны делить ключ и B0
        k5 = _key(u5, n5)
        if not (k5[["date", "ticker", "tp"]].equals(key[["date", "ticker", "tp"]]) and np.array_equal(k5["y"].to_numpy(), key["y"].to_numpy())):
            raise SpecMismatch(f"h={h}: ключи единиц циклов 5 и 7 различаются")
        if not np.array_equal(_series(u5, n5, len(key))["B0"], _series(u7, n7, len(key))["B0"]):
            raise SpecMismatch(f"h={h}: B0 единиц циклов 5 и 7 различается")
    fr = c7_frame(h)
    ix = _align(fr, key, n7 or n5)
    out = fr.iloc[ix].reset_index(drop=True)
    s7 = _series(u7, n7, len(key)) if u7 else {}
    s5 = _series(u5, n5, len(key)) if u5 else {}
    if u7 and not np.allclose(s7["F0"], out["lf0"].to_numpy(), rtol=0, atol=ATOL_F0):
        raise SpecMismatch(f"h={h}: ln F⁰ единицы ≠ ядру кадра C7")
    if h == 1:
        out = out.assign(lb0=s5["B0"], llin=s7["LIN"])
    elif h == 5:
        out = out.assign(lb0=s7["ANC"], lanc=s7["ANC"])
    else:
        if not np.allclose(s5["B0"], out["ll"].to_numpy(), rtol=0, atol=ATOL_F0):
            raise SpecMismatch("h=22: B0 единицы цикла 5 ≠ каналу L кадра C7")
        out = out.assign(lb0=s5["B0"])
    if out["date"].max() > DEV_END or out["tp"].max() > DEV_END or not (out["tp"] > out["date"]).all() or not (out["y"] > 0).all():
        raise SpecMismatch(f"h={h}: границы dev, порядок t⁺ > d или y > 0 нарушены")
    out.attrs = {"h": h, "scope": "dev"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="только чтение: печать PIN и сверка кадров h1, h5, h22")
    if not ap.parse_args(argv).check:
        ap.error("нужен --check (модуль ничего не записывает)")
    for name, sha in PIN_UNITS.items():
        print(f"PIN {name} {sha}")
    for h in (1, 5, 22):
        fr = frame(h)
        print(f"h{h}: строк {len(fr)}, бумаг {fr['ticker'].nunique()}, date {fr['date'].min().date()}…{fr['date'].max().date()}, tp ≤ {fr['tp'].max().date()}; столбцы {list(fr.columns)}")
    print("OK: sha единиц и ключи совпали")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
