"""Р7-C12, K12-0: кадры цикла 12 (C12) по h = 1, 5, 22 — замороженные входы с PIN sha256 (карточка `C12_CARD.md`, разд. 1, 8). Ничего не пишет.

- h1: кадр C10 (`kadr10.frame`: HH½ = опора, признаки `feat10`), ℓ5 = ln P5½(d) − ln HH½(d); P5½(d) — ряд F единицы `T4C8H5` по (date, ticker) — строка ТОГО ЖЕ d, не по t⁺ (М1); на последних датах dev у единицы h5
  строк нет (её t⁺ за 2021): правило ❓ 2, (128) — столбец прогноза `lnf` из `T4C8H5.F.full_h5.parquet`, только date, ticker, lnf, даты ≤ 2021-12-31 (цели y и t⁺ не читаются); на общих строках побитно = единице (иначе отказ).
  База B0 = HG C10 (`T4C10H1.unit_h1_O.pkl`, ряд F, PIN); F2f = ln `T3c5.F2f` (ядро + ℓ_L кадра C10).
- h5: P5½ (опора C8), HH½(d) (C8 h1), F⁰ (HAR-C КЛ1) и L[R2] из кадра C7, L[S4.S1] — R9 (`r9in`), B0 = F5c C9 = ⅔ ln P5½ + ⅓ ln HH½(d), PIN единицы `T4C9H5`.
- h22: M22 (C8), P5½(d), X[K3], L[F3] — кадр C7, X[Kc] — R9, P5½s(d) = ½ ln F⁰ + ½ ln L[S4.S1] на строке d; B0 = HS22 C9 = ⅔ ln M22 + ⅓ ln P5½(d), PIN `T4C9H22`.
Кадр dev: даты и t⁺ ≤ 2021-12-31 (сторож — иначе отказ); данные ≥ 2026-03-02 не читаются."""
from __future__ import annotations

import argparse
import hashlib
import io
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4c10 import feat10 as FE, kadr10 as K10
from models_v2.gl3v.t4c12 import r9in
from models_v2.gl3v.t4c7 import inputs as c7in
from models_v2.gl3v.t4c9 import kadr9 as K9, stupeni as ST

T4 = K9.T4
END = {"dev": pd.Timestamp("2021-12-31"), "full": pd.Timestamp("2025-12-31")}
PIN = {  # sha256 единиц базы цикла (C9, C10); единицы и full-ряд C8 — `kadr9.PIN`
    "T4C10H1.unit_h1_O.pkl": "94cd0e2dcba301693bd0bdc718c583cb600327f2acaf1e968e6bb9762c69fae8",
    "T4C9H5.unit_h5_O.pkl": "e15e72f17ec7a57b550cac5aa538970fb23f70cadfec4ebb279aa68ad78af3b9",
    "T4C9H22.unit_h22_O.pkl": "fe31c178d6b756ce3a4aad67ada118728f2641d6054d50ea688c1dcf445fb40d",
}
EXPECT = {  # карточка разд. 1 и ARH12 разд. 1–2: М17 dev на ключах гибрида, 5 знаков
    (1, "HG"): 0.26337, (1, "HH½"): 0.26955, (5, "P5½"): 0.36513, (5, "F5c"): 0.36094, (5, "L[S4.S1]"): 0.36849, (5, "L[R2]"): 0.36779, (22, "HS22"): 0.49577, (22, "M22"): 0.51090, (22, "X[Kc]"): 0.53489,
    (22, "X[K3]"): 0.53578, (22, "L[F3]"): 0.52647,
}


class NotFrozen(Exception):
    """sha256 входа не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи, длина, границы окна, тождество каналов или общие строки не сошлись."""


def pinned(name: str) -> bytes:
    if name not in PIN:
        raise NotFrozen(f"{name}: нет в PIN цикла 12")
    raw = (T4 / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN[name]}: файл подменён или пересчитан; счёт отказан")
    return raw


def pin_check() -> None:
    for n in PIN:
        pinned(n)
    for n in K9.PIN:
        K9.pinned(n)
    for n in K10.PIN:
        K10.pinned(n)
    for s in (r9in.L5S4, r9in.X22KC):
        r9in.verify(s)


def unit_of(name: str) -> dict:
    """Единица цикла 9/10 с PIN: key (date, ticker, y, tp), series (ln); строки за границей dev — отказ."""
    o = pickle.loads(pinned(name))
    u = o["u"] if "u" in o else o
    k = u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    if k["date"].max() > END["dev"] or k["tp"].max() > END["dev"]:
        raise SpecMismatch(f"{name}: строки за границей dev 2021-12-31")
    return dict(key=k, series={s: np.asarray(v, float) for s, v in u["series"].items()})


def _same_key(key: pd.DataFrame, u: dict, what: str) -> None:
    k = u["key"]
    if len(k) != len(key) or not (k["date"].to_numpy() == key["date"].to_numpy()).all() or not (k["ticker"].to_numpy() == key["ticker"].to_numpy()).all() \
            or not np.allclose(k["y"], key["y"], rtol=1e-12, atol=0):
        raise SpecMismatch(f"{what}: ключ единицы не совпал с кадром")


def _bits(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


def _al(key: pd.DataFrame, tab: pd.DataFrame, col: str, what: str) -> np.ndarray:
    t = tab.assign(date=pd.to_datetime(tab["date"]))
    return K10._aligned(key, t, [col], what)[col].to_numpy(float)


@lru_cache(maxsize=2)
def full5(scope: str) -> pd.DataFrame:
    """Столбец прогноза P5½ из full-ряда C8 h5: ТОЛЬКО date, ticker, lnf (y и t⁺ не читаются), даты ≤ границы окна (dev — 2021-12-31)."""
    d = pq.read_table(io.BytesIO(K9.pinned(K9.FULLF[5])), columns=["date", "ticker", "lnf"]).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] <= END[scope]].reset_index(drop=True)
    if d.duplicated(["date", "ticker"]).any():
        raise SpecMismatch("T4C8H5.F.full_h5: дубли ключа")
    return d


def p5_on(key: pd.DataFrame, scope: str = "dev") -> tuple:
    """ln P5½(d) на строках `key` по (date, ticker): единица dev C8 h5, где строки нет — full-ряд (до границы окна); общие строки обязаны совпасть побитно. -> (значения, маска «из единицы dev»)."""
    u = K9.unit(5)
    v, ok = K9.join_key(key, u["key"], u["series"]["F"], np.nan)
    f = key[["date", "ticker"]].merge(full5(scope), on=["date", "ticker"], how="left", validate="one_to_one")["lnf"].to_numpy(float)
    if ok.any() and not np.array_equal(_bits(v[ok]), _bits(f[ok])):
        raise SpecMismatch("P5½ единицы dev ≠ T4C8H5.F.full_h5 на общих строках (не побитно)")
    return np.where(ok, v, f), ok


def _guard(fr: dict) -> dict:
    if fr["scope"] == "dev" and (fr["key"]["date"].max() > END["dev"] or fr["key"]["tp"].max() > END["dev"]):
        raise SpecMismatch(f"h{fr['h']} dev: строки за границей окна")
    return fr


def frame1(scope: str = "dev") -> dict:
    """Кадр h1: поля кадра C10 + p5, l5 (ℓ5), n_fill (строк ℓ5 из full-ряда), x13, f2f, hg (B0 = HG, dev)."""
    fr = _guard(K10.frame(1, scope))
    fr["p5"], ok = p5_on(fr["key"], scope)
    fr["l5"], fr["n_fill"] = fr["p5"] - fr["b0"], int((~ok).sum())
    fr["x13"] = fr["X"][:, [fr["cols"].index(c) for c in FE.HG_COLS]]
    fr["f2f"] = fr["lk"] + fr["X"][:, fr["cols"].index("ellL")]
    if scope == "dev":
        u = unit_of("T4C10H1.unit_h1_O.pkl")
        _same_key(fr["key"], u, "T4C10H1")
        fr["hg"] = u["series"]["F"]
    return fr


@lru_cache(maxsize=2)
def c7(h: int, scope: str) -> pd.DataFrame:
    return c7in.frame(h, scope)


@lru_cache(maxsize=2)
def s4(scope: str) -> pd.DataFrame:
    return r9in.series(r9in.L5S4, 5, scope)


def frame5(scope: str = "dev") -> dict:
    """Кадр h5: поля `kadr9.frame_*` + p5 (P5½), hh (HH½(d)), f0 (HAR-C КЛ1), lr2 (L[R2]), l4 (L[S4.S1]); b0 = F5c."""
    base = K9.frame_dev(5) if scope == "dev" else K9.frame_full(5)
    key, c = base["key"], c7(5, scope)
    fr = _guard(dict(h=5, scope=scope, key=key, tk=base["tk"], d=base["d"], tp=base["tp"], y=base["y"], n_in=base["n_in"], p5=base["b0"], hh=base["hh"]))
    if not np.allclose(_al(key, c, "y", "C7 y"), fr["y"], rtol=1e-9, atol=0):
        raise SpecMismatch("h5: факт C7 ≠ ключу")
    fr["f0"], fr["lr2"], fr["l4"] = _al(key, c, "lk", "HAR-C КЛ1"), _al(key, c, "ll", "L[R2]"), _al(key, s4(scope).assign(date=lambda x: pd.to_datetime(x["date"])), "lf", "L[S4.S1]")
    if np.abs(fr["p5"] - 0.5 * (fr["f0"] + fr["lr2"])).max() > 1e-12:
        raise SpecMismatch("h5: P5½ C8 ≠ ½ ln F⁰ + ½ ln L[R2]")
    fr["b0"] = ST.f5c(fr["p5"], fr["hh"])
    if scope == "dev":
        u = unit_of("T4C9H5.unit_h5_O.pkl")
        _same_key(key, u, "T4C9H5")
        if not np.array_equal(_bits(u["series"]["F"]), _bits(fr["b0"])):
            raise SpecMismatch("h5: F5c кадра ≠ ряду F единицы T4C9H5 (не побитно)")
    return fr


def p5s_table(scope: str = "dev") -> pd.DataFrame:
    """P5½s(d) = ½ ln F⁰ + ½ ln L[S4.S1] на строках кадра C7 h5: date, ticker, v."""
    c = c7(5, scope)
    m = c[["date", "ticker", "lk"]].merge(s4(scope)[["date", "ticker", "lf"]], on=["date", "ticker"], how="left", validate="one_to_one")
    if m["lf"].isna().any():
        raise SpecMismatch("P5½s: L[S4.S1] есть не у всех строк кадра C7 h5")
    return m[["date", "ticker"]].assign(v=0.5 * m["lk"].to_numpy() + 0.5 * m["lf"].to_numpy())


def frame22(scope: str = "dev") -> dict:
    """Кадр h22: поля `kadr9.frame_*` + m22, p5 (P5½(d)), p5s (P5½s(d)), xk3, xkc, lf3; b0 = HS22."""
    base = K9.frame_dev(22) if scope == "dev" else K9.frame_full(22)
    key, c = base["key"], c7(22, scope)
    fr = _guard(dict(h=22, scope=scope, key=key, tk=base["tk"], d=base["d"], tp=base["tp"], y=base["y"], n_in=base["n_in"], m22=base["b0"], p5=base["p5"]))
    if not np.allclose(_al(key, c, "y", "C7 y"), fr["y"], rtol=1e-9, atol=0):
        raise SpecMismatch("h22: факт C7 ≠ ключу")
    fr["xk3"], fr["lf3"] = _al(key, c, "lx", "X[K3]"), _al(key, c, "ll", "L[F3]")
    fr["xkc"] = _al(key, r9in.series(r9in.X22KC, 22, scope), "lf", "X[Kc]")
    fr["p5s"] = _al(key, p5s_table(scope), "v", "P5½s(d)")
    if np.abs(fr["m22"] - 0.5 * (fr["xk3"] + fr["lf3"])).max() > 1e-12:
        raise SpecMismatch("h22: M22 C8 ≠ ½ ln X[K3] + ½ ln L[F3]")
    fr["b0"] = ST.hs22({"b0": fr["m22"], "p5": fr["p5"]})
    if scope == "dev":
        u = unit_of("T4C9H22.unit_h22_O.pkl")
        _same_key(key, u, "T4C9H22")
        if not np.array_equal(_bits(u["series"]["F"]), _bits(fr["b0"])):
            raise SpecMismatch("h22: HS22 кадра ≠ ряду F единицы T4C9H22 (не побитно)")
    return fr


FRAME = {1: frame1, 5: frame5, 22: frame22}


def frame(h: int, scope: str = "dev") -> dict:
    if h not in FRAME or scope not in END:
        raise ValueError(f"h = {h}, scope = {scope!r}: допустимы {tuple(FRAME)} и {tuple(END)}")
    return FRAME[h](scope)


def check() -> int:
    pin_check()
    print(f"PIN: единиц цикла {len(PIN)}, C8 {len(K9.PIN)}, C10 {len(K10.PIN)}, версий R9 {len(r9in.PIN)}: совпали")
    bad = 0
    for h in (1, 5, 22):
        fr = frame(h, "dev")
        print(f"h{h} dev: строк {len(fr['key'])}, бумаг {fr['key']['ticker'].nunique()}, date {fr['key']['date'].min().date()}…{fr['key']['date'].max().date()}, tp ≤ {fr['key']['tp'].max().date()}")
        vals = (lambda: {"HG": fr["hg"], "HH½": fr["b0"]}) if h == 1 else (lambda: {"P5½": fr["p5"], "F5c": fr["b0"], "L[S4.S1]": fr["l4"], "L[R2]": fr["lr2"]}) if h == 5 else \
            (lambda: {"HS22": fr["b0"], "M22": fr["m22"], "X[Kc]": fr["xkc"], "X[K3]": fr["xk3"], "L[F3]": fr["lf3"]})
        vals = vals()
        for nm, v in vals.items():
            m = K10.m17_of(fr, v)
            exp = EXPECT.get((h, nm))
            ok = exp is None or abs(round(m, 5) - exp) < 1.5e-5
            bad += not ok
            print(f"  h{h} {nm}: М17 dev {m:.5f}" + ("" if exp is None else f" (карточка {exp:.5f}) " + ("совпало" if ok else "РАСХОЖДЕНИЕ")))
        if h == 1:
            nn = int(np.isnan(fr["l5"]).sum())
            bad += nn > 0
            print(f"  ℓ5: NaN {nn}; среднее {np.nanmean(fr['l5']):+.4f}; sd {np.nanstd(fr['l5']):.4f}; строк из full-ряда C8 h5 (даты ≤ 2021-12-31): {fr['n_fill']}; на общих строках побитно")
    print("OK" if not bad else f"расхождений: {bad}")
    return int(bad > 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="только чтение: sha входов против PIN, кадры, просмотренные точки карточки, ℓ5")
    if not ap.parse_args(argv).check:
        ap.error("нужен --check (модуль ничего не записывает)")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
