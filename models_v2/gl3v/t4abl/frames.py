"""Р8-ABL, лист ABL-1: кадры абляции гибрида R11 по h = 1, 5, 22 — кадры цикла 12 (`t4c12.kadr12`, full — `full12.frame_full`, PIN sha256 прежние) плюс ln-ряды компонент опоры HH½ и калибровок.
Живой FIX не читается (классы № 146, 222 (б)); ряды HH½ — единица C8 h1 и full-ряд C8 h1 (sha зашиты ниже); данные ≥ 2026-03-02 не читаются. Ничего не пишет.

Добавляется к кадру:
- h1: `lb0` (ln B0 = D1 над L), `llin` (ln LIN), `f2f` (ln L = LightGBM F2f), `lk` (ln HAR-J FINAL + КЛ1) — опоры вариантов A_*; тождество HH½ = ½ lb0 + ½ llin (допуск 1e-12) проверяется;
- h5, h22: компоненты HH½ на строках кадра (h5), F⁰ с КЛ1 и без (`f0`, `f0raw` = ln F⁰ − ln c КЛ1), L[S4.S1] с КЛ1 и без (`l4`, `l4raw`); NaN там, где у кадра нет строки h5 (4 строки full у h22) — варианты берут тогда значение базы."""
from __future__ import annotations

import dataclasses
import hashlib
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import full12 as FU, kadr12 as K, r9in
from models_v2.gl3v.t4c7 import inputs as c7in

T4 = reestr.ROOT / "data/regen/gl3v/T4"
PIN = {  # sha256 входов абляции вне PIN цикла 12; пути от data/regen/gl3v/T4/
    "T4C8H1.unit_h1_O.pkl": "922a6c1e7fc82d02ea92fe9b99ccc675b17d5fcc46b4f93e902f027b2259ead6",
    "T4C8H1.F.full_h1.parquet": "fdc425f90202a87af1bced624fcbd7e780f5b9dfc53a1a6b87216a1ab12055f3",
}
TOL = 1e-12


class NotFrozen(Exception):
    """sha256 входа абляции не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи или тождество компонент не сошлись."""


def pinned(name: str) -> bytes:
    raw = (T4 / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN[name]}: файл подменён или пересчитан; счёт отказан")
    return raw


def pin_check() -> None:
    for n in PIN:
        pinned(n)


def _on(key: pd.DataFrame, tab: pd.DataFrame, col: str) -> np.ndarray:
    """Столбец `col` таблицы на строках ключа по (date, ticker); нет строки — NaN."""
    t = tab[["date", "ticker", col]].assign(date=lambda x: pd.to_datetime(x["date"]))
    return key[["date", "ticker"]].merge(t, on=["date", "ticker"], how="left", validate="one_to_one")[col].to_numpy(float)


@lru_cache(maxsize=2)
def base_frame(h: int, scope: str) -> dict:
    return FU.frame_full(h) if scope == "full" else K.frame(h, "dev")


@lru_cache(maxsize=2)
def h1_table(scope: str) -> pd.DataFrame:
    """date, ticker, lb0, llin, f2f, lk, hh на ключе кадра h1 (dev — единица C8 h1 с PIN, full — full-ряд C8 h1 с PIN); тождество HH½ проверяется."""
    fr = base_frame(1, scope)
    key = fr["key"][["date", "ticker"]].reset_index(drop=True)
    if scope == "dev":
        o = pickle.loads(pinned("T4C8H1.unit_h1_O.pkl"))
        u = o["u"] if "u" in o else o
        k = u["key"][["date", "ticker"]].assign(date=lambda x: pd.to_datetime(x["date"])).reset_index(drop=True)
        if not (k["date"].to_numpy() == key["date"].to_numpy()).all() or not (k["ticker"].to_numpy() == key["ticker"].to_numpy()).all():
            raise SpecMismatch("единица C8 h1: ключ не совпал с кадром")
        t = key.assign(lb0=np.asarray(u["col"]["lb0"], float), llin=np.asarray(u["col"]["llin"], float))
    else:
        import io  # noqa: PLC0415

        d = pd.read_parquet(io.BytesIO(pinned("T4C8H1.F.full_h1.parquet")), columns=["date", "ticker", "lb0", "llin"])
        t = key.assign(lb0=_on(key, d, "lb0"), llin=_on(key, d, "llin"))
    t = t.assign(f2f=fr["f2f"], lk=fr["lk"], hh=fr["b0"])
    ok = t["lb0"].notna().to_numpy()
    if np.abs(0.5 * t.loc[ok, "lb0"].to_numpy() + 0.5 * t.loc[ok, "llin"].to_numpy() - t.loc[ok, "hh"].to_numpy()).max() > TOL:
        raise SpecMismatch(f"h1 {scope}: HH½ ≠ ½ ln B0 + ½ ln LIN")
    return t


def frame1(scope: str = "dev") -> dict:
    fr = dict(base_frame(1, scope))
    t = h1_table(scope)
    fr.update(lb0=t["lb0"].to_numpy(float), llin=t["llin"].to_numpy(float))
    if np.isnan(fr["lb0"]).any():
        raise SpecMismatch(f"h1 {scope}: у {int(np.isnan(fr['lb0']).sum())} строк нет B0 и LIN")
    return fr


@lru_cache(maxsize=2)
def l4_raw(scope: str) -> pd.DataFrame:
    """L[S4.S1] без КЛ (исходные зёрна, КЛ0): date, ticker, lf."""
    s = dataclasses.replace(r9in.L5S4, kind="raw", kl="KL0")
    r9in.verify(s)
    d = c7in.read_series(s, 5, scope, c7in.keys(c7in.END[scope], (5,)))
    return d[["date", "ticker", "lf"]]


def _h5_tab(scope: str) -> pd.DataFrame:
    """Таблица h5: date, ticker, f0 (КЛ1), f0raw (без КЛ), l4 (КЛ1), l4raw (без КЛ) на ключе кадра C7 h5."""
    c = K.c7(5, scope)
    s4 = K.s4(scope)
    key = c[["date", "ticker"]]
    return key.assign(f0=c["lk"].to_numpy(float), f0raw=(c["lk"] - c["lc"]).to_numpy(float), l4=_on(key, s4, "lf"), l4raw=_on(key, l4_raw(scope), "lf"))


def _extra(fr: dict, scope: str, hh: bool) -> dict:
    t = _h5_tab(scope)
    for c in ("f0", "f0raw", "l4", "l4raw"):
        fr[c] = _on(fr["key"], t, c)
    if hh:
        t1 = h1_table(scope)
        for c in ("lb0", "llin", "f2f", "lk"):
            fr["h1_" + c] = _on(fr["key"], t1, c)
    return fr


def frame5(scope: str = "dev") -> dict:
    b = base_frame(5, scope)
    fr = _extra(dict(b), scope, True)
    ok = ~np.isnan(fr["h1_lb0"])
    if np.abs(0.5 * fr["h1_lb0"][ok] + 0.5 * fr["h1_llin"][ok] - fr["hh"][ok]).max() > TOL:
        raise SpecMismatch(f"h5 {scope}: HH½ кадра ≠ ½ ln B0 + ½ ln LIN")
    if np.isnan(fr["f0"]).any() or np.isnan(fr["l4"]).any() or not (np.array_equal(fr["f0"], b["f0"]) and np.array_equal(fr["l4"], b["l4"])):
        raise SpecMismatch(f"h5 {scope}: F⁰ или L[S4.S1] таблицы не совпали с кадром C12 (не побитно) или есть пропуски")
    if np.abs(fr["l4"] - fr["l4raw"]).max() < 1e-9:
        raise SpecMismatch(f"h5 {scope}: КЛ1 не меняет L[S4.S1] — проверка КЛ-варианта бессмысленна")
    fr["n_hh_missing"] = int((~ok).sum())
    return fr


def frame22(scope: str = "dev") -> dict:
    fr = _extra(dict(FU.frame_full(22) if scope == "full" else base_frame(22, scope)), scope, False)
    ok = ~np.isnan(fr["l4"]) & ~np.isnan(fr["f0"])
    if np.abs(0.5 * fr["f0"][ok] + 0.5 * fr["l4"][ok] - fr["p5s"][ok]).max() > TOL:
        raise SpecMismatch(f"h22 {scope}: P5½s кадра ≠ ½ ln F⁰ + ½ ln L[S4.S1]")
    fr["n_p5s_missing"] = int((~ok).sum())
    return fr


FRAME = {1: frame1, 5: frame5, 22: frame22}


def frame(h: int, scope: str = "dev") -> dict:
    if h not in FRAME or scope not in ("dev", "full"):
        raise ValueError(f"h = {h}, scope = {scope!r}")
    return FRAME[h](scope)
