"""Р7-K10, K10-0: кадры цикла 10 (C10) по h = 1 и 22 — замороженные входы с PIN sha256, признаки и ядро (карточки `C10_CARD_h{1,22}.md`, разд. 1; h5 — отказ, кадра нет).

Входы (классы № 146, 222 (б): живой FIX не читается, sha зашиты ниже):
- HH½ (h1) — ряд F единицы C8 (PIN `t4c9.kadr9`); HS22 (h22) = ⅔ ln M22 + ⅓ ln P5½(d) (формула без параметров на рядах C8 с PIN, `t4c9.stupeni.hs22`; равен ряду HS22 единицы C9 — проверяет тест);
- ядро K — HAR-J FINAL `T1-FULL-FINAL`: h1 + КЛ1 (ln f_s0), h22 + КЛ0 (ln f_s0/c_s0), файлы KAL с PIN; каналы ML ℓ_L, ℓ_X (h1) — `t4c7.inputs.frame` (C7, геометрический ансамбль зёрен), ℓ = ln F канала − ln F_K;
- признаки G2, G4, G5, G11 — `feat10` по панели `common.data.load(·, "mix")` и складу M10 (`C1_m10_tables.full.parquet`; столбец xWs взят из `C1_m10_tables.r2.parquet`: в full-складе W-состояния выключены (xWs ≡ NaN), на датах ≤ 2021-12-30
  остальные столбцы обоих складов совпадают побитно, поэтому dev-часть full-кадра равна dev-кадру; для дат 2022+ xWs = NaN → 0 после стандартизации — нейтрально, ↺ раскрыто в отчёте);
- DIR22 (h22) — `dir22.forecast` по той же панели.
Кадр dev: даты и t⁺ ≤ 2021-12-31 (иначе отказ), строки в порядке ключа единицы C8; full — ключи FIX = снимок C8 (39488 строк), даты ≤ 2025-12-31, ≥ 2026-03-02 не читаются. Ничего не пишет."""
from __future__ import annotations

import argparse
import hashlib
import io
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t4c10 import dir22 as DI, feat10 as FE
from models_v2.gl3v.t4c7 import inputs as c7in
from models_v2.gl3v.t4c9 import kadr9 as K9, stupeni as ST

ROOT = reestr.ROOT
R = ROOT / "data/regen/gl3v"
DEV_END, FULL_END, STOP = pd.Timestamp("2021-12-31"), pd.Timestamp("2025-12-31"), pd.Timestamp("2026-03-02")
END = {"dev": DEV_END, "full": FULL_END}
HS = (1, 22)
PIN = {  # sha256 файлов рабочей копии (ссылки на основную: перезаписывать нельзя); пути от data/regen/gl3v/
    "KAL/KAL.HARJ.KL1.dev.h1.parquet": "e9f6858d15e0d746eed0dad3514b3a08d26ff9e20d5b220d21347a3a145197ae",
    "KAL/KAL.HARJ.KL1.full.h1.parquet": "97911614021f12c67566f41a0ef6cd02fdf95924107e86a785338159a91c8e06",
    "KAL/KAL.HARJ.KL1.dev.h22.parquet": "efd630717a94a17844937d14960b109c1a4c5717450da46f1ad56f665ce280ce",
    "KAL/KAL.HARJ.KL1.full.h22.parquet": "c91cbcbc53e6739bceccc7c292b87e865545d8c05efe811c3a7822f2e55299f8",
    "T4/C1_m10_tables.r2.parquet": "659f978c2f4b032080f141245266f1e006420577f13590f1adbc432a148b73d8",
    "T4/C1_m10_tables.full.parquet": "bf6c9bdc5f1cb97f321a693f3389ad68d61fe40694504ee4f23be6175d15d671",
}
EXPECT = {  # просмотр ARH10 (`T4/C10/diag`): М17 dev на 21454 (h1) и 21097 (h22) строках, 5 знаков
    (1, "K"): 0.28361, (1, "B0"): 0.26955, (22, "K"): 0.53632, (22, "M22"): 0.51090, (22, "B0"): 0.49577, (22, "DIR22"): 0.49960,
}


class NotFrozen(Exception):
    """sha256 входа не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи, t⁺ или границы окна не сошлись."""


def pinned(rel: str) -> bytes:
    raw = (R / rel).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN[rel]:
        raise NotFrozen(f"{rel}: sha256 {got} не совпал с PIN {PIN[rel]}: файл подменён или пересчитан; счёт отказан")
    return raw


def _pq(rel: str) -> pd.DataFrame:
    return pq.read_table(io.BytesIO(pinned(rel))).to_pandas()


def kal_core(h: int, scope: str) -> pd.DataFrame:
    """Ядро HAR-J FINAL: date, ticker, tp, y, lk (h1 — КЛ1: ln f_s0; h22 — КЛ0: ln f_s0/c_s0); строки не позже границы окна."""
    d = _pq(f"KAL/KAL.HARJ.KL1.{scope}.h{h}.parquet")
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = d[(d["date"] <= END[scope]) & (d["tp"] < STOP)].copy()
    d["lk"] = np.log(d["f_s0"].to_numpy()) if h == 1 else np.log(d["f_s0"].to_numpy() / d["c_s0"].to_numpy())
    return d.rename(columns={"rv": "y"})[["date", "ticker", "tp", "y", "lk"]].reset_index(drop=True)


def m10_table(end: pd.Timestamp) -> pd.DataFrame:
    t = _pq("T4/C1_m10_tables.full.parquet").drop(columns="xWs")
    w = _pq("T4/C1_m10_tables.r2.parquet")[["date", "ticker", "xWs"]]
    for x in (t, w):
        x["date"] = pd.to_datetime(x["date"])
    t = t.merge(w, on=["date", "ticker"], how="left", validate="one_to_one")
    return t[t["date"] <= end].reset_index(drop=True)


@lru_cache(maxsize=2)
def panel(scope: str) -> pd.DataFrame:
    p = data.load(scope, features="mix")
    p = p[p["date"] <= END[scope]].reset_index(drop=True)
    if p["date"].max() > END[scope]:
        raise SpecMismatch(f"панель {scope}: дата за границей окна")
    return p


def _aligned(key: pd.DataFrame, other: pd.DataFrame, cols: list, what: str) -> pd.DataFrame:
    m = key[["date", "ticker"]].merge(other[["date", "ticker"] + cols], on=["date", "ticker"], how="left", validate="one_to_one")
    if m[cols[0]].isna().any():
        raise SpecMismatch(f"{what}: нет строк у {int(m[cols[0]].isna().sum())} из {len(key)} строк ключа")
    return m


def _same_key(key: pd.DataFrame, core: pd.DataFrame, what: str) -> pd.DataFrame:
    m = _aligned(key, core, ["y", "tp", "lk"], what)
    if not np.allclose(m["y"], key["y"], rtol=1e-9, atol=0) or not (m["tp"].to_numpy() == key["tp"].to_numpy()).all():
        raise SpecMismatch(f"{what}: факт или t⁺ не совпали с ключом единицы C8")
    return m


def frame(h: int, scope: str = "dev") -> dict:
    """Кадр: key (date, ticker, y, tp), tk, d, tp, y (datetime64[ns]), b0 = ln B0 (h1 — HH½, h22 — HS22), lk = ln F ядра, c1k (dev), n_in; h1: X (n × 23, порядок `feat10.INT_COLS`), cols, nan_share;
    h22: m22, p5, dir (ln DIR22)."""
    if h not in HS or scope not in END:
        raise ValueError(f"h = {h}, scope = {scope!r}: допустимы {HS} и {tuple(END)}")
    base = K9.frame_dev(h) if scope == "dev" else K9.frame_full(h)
    key = base["key"].reset_index(drop=True)
    if key["date"].max() > END[scope] or key["tp"].max() >= STOP or (scope == "dev" and key["tp"].max() > DEV_END):
        raise SpecMismatch(f"h{h} {scope}: строки за границей окна")
    fr = dict(h=h, scope=scope, key=key, tk=base["tk"], d=base["d"], tp=base["tp"], y=base["y"], n_in=base["n_in"], c1k=base.get("c1k") if scope == "dev" else None)
    fr["lk"] = _same_key(key, kal_core(h, scope), f"ядро KAL h{h}")["lk"].to_numpy(float)
    if h == 1:
        fr["b0"] = np.asarray(base["b0"], float)
        c7 = c7in.frame(1, scope)
        m = _aligned(key, c7.assign(date=pd.to_datetime(c7["date"])), ["lk", "lx", "ll"], "каналы C7 h1")
        lk_diff = float(np.abs(m["lk"].to_numpy() - fr["lk"]).max())
        if lk_diff > 1e-12:
            raise SpecMismatch(f"ядро C7 ≠ ядру KAL (max |Δ| {lk_diff:.2e})")
        f = _aligned(key, FE.build(panel(scope), m10_table(END[scope])), FE.NEW, "признаки")
        f["ellL"], f["ellX"] = m["ll"].to_numpy() - fr["lk"], m["lx"].to_numpy() - fr["lk"]
        fr["cols"] = list(FE.INT_COLS)
        fr["X"] = f[fr["cols"]].to_numpy(float)
        fr["nan_share"] = {c: float(np.isnan(fr["X"][:, j]).mean()) for j, c in enumerate(fr["cols"])}
    else:
        fr["m22"], fr["p5"] = np.asarray(base["b0"], float), np.asarray(base["p5"], float)
        fr["b0"] = ST.hs22({"b0": fr["m22"], "p5": fr["p5"], "tk": fr["tk"], "d": fr["d"]})
        yrs = range(2017, END[scope].year + 1)
        fr["dir"] = _aligned(key, DI.forecast(panel(scope), yrs), ["dir"], "DIR22")["dir"].to_numpy(float)
    return fr


def m17_of(fr: dict, lnf) -> float:
    return ST.m17_of(fr["tk"], fr["y"], np.asarray(lnf, float))


def check() -> int:
    for rel in PIN:
        pinned(rel)
        print(f"PIN {rel} {PIN[rel][:12]}")
    bad = 0
    for h in HS:
        for sc in ("dev", "full"):
            fr = frame(h, sc)
            line = f"h{h} {sc}: строк {len(fr['key'])}, бумаг {fr['key']['ticker'].nunique()}, date {fr['key']['date'].min().date()}…{fr['key']['date'].max().date()}, tp ≤ {fr['key']['tp'].max().date()}, вход {fr['n_in']} из {len(fr['key'])}"
            print(line)
            if h == 1:
                print("  доля NaN по признакам:", {c: round(v, 3) for c, v in fr["nan_share"].items() if v > 0})
            else:
                print(f"  DIR22 без значения: {int(np.isnan(fr['dir']).sum())} строк")
            if sc != "dev":
                continue
            vals = {"K": fr["lk"], "B0": fr["b0"]} | ({"M22": fr["m22"], "DIR22": fr["dir"]} if h == 22 else {})
            for nm, v in vals.items():
                m, exp = m17_of(fr, v), EXPECT.get((h, nm))
                ok = exp is None or abs(round(m, 5) - exp) < 1.5e-5
                bad += not ok
                print(f"  h{h} {nm}: М17 dev {m:.5f}" + ("" if exp is None else f" (ARH10 {exp:.5f}) " + ("совпало" if ok else "РАСХОЖДЕНИЕ")))
    print("OK" if not bad else f"расхождений: {bad}")
    return int(bad > 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="только чтение: sha входов против PIN, кадры, просмотренные точки ARH10")
    if not ap.parse_args(argv).check:
        ap.error("нужен --check (модуль ничего не записывает)")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
