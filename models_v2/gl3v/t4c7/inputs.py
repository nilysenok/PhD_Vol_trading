"""Р5-C7A, K7-1: кадры цикла 7 (C7) по h = 1, 5, 22 — ядро, каналы X и L, разрыв ℓ; закрытые пары t⁺ < D. Только чтение, QLIKE не считается.

Ядро — по явному id и пути с проверкой sha256 (не по «текущей роли» живого FIX, толкование (101)): h1 — HAR-J FINAL `T1-FULL-FINAL` + КЛ1 (блок скачков К0),
h5 — HAR-C `T1-C3B-HARC-F` + КЛ1, h22 — HAR-C h22 `T1c9.HARC22`, КЛ0. Каналы — по id карточки C7: X = XGBoost (`T2-FULL`, `T2U.Kv.r2`, `T2S2.K3`),
L = LightGBM (`T3c5.F2f`, `T3S2.R2` + КЛ1, `T3c3.F3`). Канал = среднее ln F по зёрнам (геометрический ансамбль, ARH7 1.3).
Кадр: date, ticker, tp, y, lk (ln F⁰ = ядро с КЛ), lc (ln c_K — КЛ ядра), lx, ll, ell = ln√(X·L) − ln F⁰. dev: даты и t⁺ ≤ 2021-12-31; full: даты ≤ 2025-12-31.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import data
from models_v2.gl3v.kal import calc as kcalc, spec as kspec
from models_v2.gl3v.t1s3 import s3_spec as S3

ROOT, R = data.ROOT, "data/regen/gl3v/"
DEV_END, FULL_END, MIN_POOL = pd.Timestamp("2021-12-31"), pd.Timestamp("2025-12-31"), 252
FIX = ROOT / "docs/otchety/gl3v/FIX"
END = {"dev": DEV_END, "full": FULL_END}
PIN = {  # sha256 файлов рядов: FIX fix-h-1, коммит fa467fc5 (пути от data/regen/gl3v/)
    "KAL/KAL.HARJ.KL1.dev.h1.parquet": "e9f6858d15e0d746eed0dad3514b3a08d26ff9e20d5b220d21347a3a145197ae",
    "KAL/KAL.HARJ.KL1.full.h1.parquet": "97911614021f12c67566f41a0ef6cd02fdf95924107e86a785338159a91c8e06",
    "T1/T1-FULL-FINAL_h1.parquet": "395d0763967fa10712ef427cfb55a5e6b8eba60afc14111bb2fae075c9944a08",
    "KAL/KAL.XGB.KL2.dev.h1.parquet": "cce4b11c7a87795cbc0599d0465afb71d24a7116d6f4e0f6e65a94e22cdc6553",
    "KAL/KAL.XGB.KL2.full.h1.parquet": "d2596bdd00c257ae23f5049b96c75b4d7a31bc051e7c18f4850bd136e6ea9413",
    "T3/T3c5.F2f.full.h1.s0.parquet": "529ac003203da207c68e02ca8aba32a1c7d3d2a8d5fb1a87ba1d5097edc38f30",
    "KAL/KAL.HARC.KL1.dev.h5.parquet": "0d506428ed1443a55093ecfe4379ace741385bdbb47da40e6ccd9b6484d5bd9c",
    "KAL/KAL.HARC.KL1.full.h5.parquet": "095667fc930eb5646819fbb8dc1dcd8c41d1ac7ae8d90b6ade5a76e66fefdb3f",
    "T1/T1-C3B-HARC-F_h5.parquet": "77d5ac9f96c24721ac104e48eb258032280c2ce9c28d9a654ca64d45001a7748",
    "KAL/KAL.XGBU.KL1.dev.h5.parquet": "12a93483b0bae22a81c209f942762bd91a5642ef2b84b9cab4aed8ecd5ab7368",
    "KAL/KAL.XGBU.KL1.full.h5.parquet": "54ea466321fbc82729a1457184d5ae35ece17c49afcafe0a6712245b74dbb838",
    "T3/T3S2.R2.h5.s42.parquet": "b006d06170ef7af27bbae4b7cd5c5671a2ee0fb348e04e02aa8f0d673241aab9",
    "T3/T3S2.R2.h5.s43.parquet": "cd748d8cf0769fea94d5ef020992327e923509865524de6eb7bd056e888b386e",
    "T3/T3S2.R2.h5.s44.parquet": "53baaece1b88663bd535be15f88acac5004406c637cf89dfb43cdb67c55b3e33",
    "T3/T3S2.R2.full.h5.s42.parquet": "2f12adce830fd5a09a4c734013c8a26c12365c3fde8e5ed6addf85bcf4406d5f",
    "T3/T3S2.R2.full.h5.s43.parquet": "3293bc2ac482b8c6e55238652d129fae4ee2fe5a2625ab1ccd0052855f88f100",
    "T3/T3S2.R2.full.h5.s44.parquet": "c032cf7d0c5cbd74931259178ebd3431d73078697d2fdf309a638fc728bc2df2",
    "T1/T1c9.HARC22.full.h22.parquet": "698208ddd3bccefdb47da7226a79d490a7b299bea3e21d94780956b543aa0fe0",
    "U/T2S2/K3_h22_s42.parquet": "22cc44574333150c97406d7500872d95d9649112cb86ebe88ec4024894ba75f9",
    "U/T2S2/K3_h22_s43.parquet": "bffe02d157e3e802d7ce82a4b754b33eb6241815b2281d48e3101f2b97e9ce92",
    "U/T2S2/K3_h22_s44.parquet": "9fcd320eab497dff0a128297a20ff68e99a12579abdf0ce956b9d77afa2ef83c",
    "T3/T3c3.F3.full.h22.s0.parquet": "5204cca832e8ff7dd52e1165a7b842121b9cd8ee02f945e7eaa1d6ecd5a6e695",
}


class NotFrozen(Exception):
    """sha256 файла ряда не совпал с зафиксированным или с живым FIX."""


class NoJumpBlock(Exception):
    """Роль ядра без блока скачков (HAR-RV под видом HAR-J), толкование (101)."""


class SpecMismatch(Exception):
    """Ключи, факт или t⁺ канала не совпали с ядром; кадр вне границы окна."""


@dataclass(frozen=True)
class Ser:
    sid: str
    kind: str  # kal — калиброванный файл KAL (dev/full), raw — исходные файлы зёрен (КЛ0), rawcal — исходные зёрна + КЛ по закрытым парам
    model: str
    kl: str
    files: dict  # окно -> список групп по зёрнам (kal: [[путь]]; rawcal full: группа = dev + добавка 2022–2025, склеиваются по строкам)
    n_inputs: int = 0
    warm: str = ""  # исходный файл ядра без КЛ (может содержать 2016 — прогрев)


def _one(p: str) -> dict:
    return {"dev": [[p]], "full": [[p]]}


CORE = {
    1: Ser("T1-FULL-FINAL", "kal", "HAR-J", "KL1", {"dev": [["KAL/KAL.HARJ.KL1.dev.h1.parquet"]], "full": [["KAL/KAL.HARJ.KL1.full.h1.parquet"]]}, 25,
           "T1/T1-FULL-FINAL_h1.parquet"),
    5: Ser("T1-C3B-HARC-F", "kal", "HAR-C", "KL1", {"dev": [["KAL/KAL.HARC.KL1.dev.h5.parquet"]], "full": [["KAL/KAL.HARC.KL1.full.h5.parquet"]]}, 20,
           "T1/T1-C3B-HARC-F_h5.parquet"),
    22: Ser("T1c9.HARC22", "raw", "HAR-C", "KL0", _one("T1/T1c9.HARC22.full.h22.parquet")),
}
_K3 = [[f"U/T2S2/K3_h22_s{s}.parquet"] for s in (42, 43, 44)]
_R2 = {"dev": [[f"T3/T3S2.R2.h5.s{s}.parquet"] for s in (42, 43, 44)],
       "full": [[f"T3/T3S2.R2.h5.s{s}.parquet", f"T3/T3S2.R2.full.h5.s{s}.parquet"] for s in (42, 43, 44)]}
CHAN = {
    1: {"X": Ser("T2-FULL", "kal", "XGBoost", "KL2", {"dev": [["KAL/KAL.XGB.KL2.dev.h1.parquet"]], "full": [["KAL/KAL.XGB.KL2.full.h1.parquet"]]}),
        "L": Ser("T3c5.F2f", "raw", "LightGBM", "KL0", _one("T3/T3c5.F2f.full.h1.s0.parquet"))},
    5: {"X": Ser("T2U.Kv.r2", "kal", "XGBoost", "KL1", {"dev": [["KAL/KAL.XGBU.KL1.dev.h5.parquet"]], "full": [["KAL/KAL.XGBU.KL1.full.h5.parquet"]]}),
        "L": Ser("T3S2.R2", "rawcal", "LightGBM", "KL1", _R2)},
    22: {"X": Ser("T2S2.K3", "raw", "XGBoost", "KL0", {"dev": _K3, "full": _K3}),
         "L": Ser("T3c3.F3", "raw", "LightGBM", "KL0", _one("T3/T3c3.F3.full.h22.s0.parquet"))},
}
HAR_RV = ("T1S.S1", "T1S2.R1", "T1U.K6x0", "T1-U5-K6x0")  # без скачков: контроль, не ядро
REGS = {"T1-FULL-FINAL": S3.FINAL_REGS, "T1-C3B-HARC-F": ("lnC_d", "lnC_w", "lnC_m"), "T1c9.HARC22": ("lnC_d", "lnC_w", "lnC_m")}


def sha_file(rel: str) -> str:
    return hashlib.sha256((ROOT / R / rel).read_bytes()).hexdigest()


def _files(s: Ser) -> list:
    return sorted({p for w in s.files.values() for g in w for p in g} | ({s.warm} if s.warm else set()))


def verify(s: Ser, live: dict | None = None) -> None:
    """sha всех файлов ряда с диска против PIN; плюс против живого FIX, если там есть версия с тем же id и КЛ (`live` — версии FIX)."""
    for p in _files(s):
        if p not in PIN or sha_file(p) != PIN[p]:
            raise NotFrozen(f"{p}: sha256 не совпал с зафиксированным")
    for v in (live or []):
        if v["series_id"] == s.sid and v["kl"] == s.kl:
            for rel, sha in v["series"].items():
                if rel.replace(R, "") in PIN and PIN[rel.replace(R, "")] != sha:
                    raise NotFrozen(f"{rel}: sha ряда не совпал с живым FIX ({s.sid})")


def live_versions(h: int) -> list:
    p = FIX / f"FIX_h{h}.json"
    return json.loads(p.read_text(encoding="utf-8"))["versions"] if p.exists() else []


def check_core(s: Ser, live: list | None = None) -> None:
    """Роль ядра обязана иметь блок скачков (101): HAR-J — регрессоры J0…J4; HAR-C — разложение C = RV − J. HAR-RV (4 роли FIX) — отказ."""
    regs = REGS.get(s.sid)
    if s.sid in HAR_RV or regs is None:
        raise NoJumpBlock(f"{s.sid}: нет блока скачков (HAR-RV или неизвестный id) — не ядро C7")
    if s.model == "HAR-J" and not any(r.startswith("J") for r in regs):
        raise NoJumpBlock(f"{s.sid}: HAR-J без регрессоров скачков")
    for v in (live or []):
        if v["series_id"] == s.sid and v["kl"] == s.kl and s.n_inputs and int(v["n_inputs"]) != s.n_inputs:
            raise NoJumpBlock(f"{s.sid}: n_inputs {v['n_inputs']} в живом FIX, ожидается {s.n_inputs}")


def keys(end: pd.Timestamp, hs: tuple = (1, 5, 22)) -> pd.DataFrame:
    """Лёгкая панель шкалы О: date, ticker, rv, bv, jump и цели y{h}, tp{h} как `data._add_targets`; читается ≤ границы окна (full — до `data.CUT`)."""
    lim = DEV_END if end <= DEV_END else data.CUT["full"]
    d = pd.read_parquet(data.FEATURES_DISS, columns=["date", "ticker", "rv", "bv", "jump"], filters=[("date", "<=", lim)])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    by = d.groupby("ticker", sort=False)
    for h in hs:
        d[f"y{h}"], d[f"tp{h}"] = by["rv"].shift(-h), by["date"].shift(-h)
    return d[d["date"] <= end].reset_index(drop=True)


def _read(rel: str, end: pd.Timestamp) -> pd.DataFrame:
    names = pq.read_schema(ROOT / R / rel).names
    rv, f = next(c for c in ("rv", "y") if c in names), next(c for c in ("f_s0", "f", "F") if c in names)
    d = pd.read_parquet(ROOT / R / rel, columns=["date", "ticker", rv, f], filters=[("date", "<=", end)]).rename(columns={rv: "rv", f: "f"})
    d["date"] = pd.to_datetime(d["date"])
    return d[d["date"].dt.year >= 2017].reset_index(drop=True)


def _with_tp(d: pd.DataFrame, K: pd.DataFrame, h: int, who: str) -> pd.DataFrame:
    m = d.merge(K[["date", "ticker", f"y{h}", f"tp{h}"]], on=["date", "ticker"], how="left")
    ok = m[f"tp{h}"].notna()
    if not np.allclose(m.loc[ok, "rv"], m.loc[ok, f"y{h}"], rtol=1e-9):
        raise SpecMismatch(f"{who} h={h}: факт не совпал с панелью")
    return m[ok].rename(columns={f"tp{h}": "tp"}).drop(columns=f"y{h}").reset_index(drop=True)


def _seed_frames(s: Ser, h: int, scope: str, K: pd.DataFrame) -> list:
    end, out = END[scope], []
    for grp in s.files[scope]:
        d = pd.concat([_read(p, end) for p in grp], ignore_index=True)
        d = _with_tp(d, K, h, s.sid).sort_values(["date", "ticker"]).reset_index(drop=True)
        if s.kind == "rawcal":
            cell = kspec.Cell("BASE", "BASE", h, "BASE", False, kspec.NO5, ())
            d = kcalc.calibrate(d, s.kl, cell)[["date", "ticker", "rv", "f", "tp"]]
        out.append(d)
    return out


def read_series(s: Ser, h: int, scope: str, K: pd.DataFrame) -> pd.DataFrame:
    """Ряд роли: date, ticker, rv, tp, lf (среднее ln F по зёрнам), lc (ln c_K: у kal — из `c_s0`, иначе 0), t⁺ ≤ границы окна."""
    end = END[scope]
    if s.kind == "kal":
        d = pd.read_parquet(ROOT / R / s.files[scope][0][0])
        d["date"] = pd.to_datetime(d["date"])
        d = d[d["date"] <= end].sort_values(["date", "ticker"]).reset_index(drop=True)
        sc = sorted(c for c in d.columns if c.startswith("f_s") and c[3:].isdigit())
        out = d[["date", "ticker", "rv", "tp"]].assign(lf=np.log(d[sc].to_numpy(float)).mean(axis=1), lc=np.log(d["c_s0"].to_numpy(float)))
        out.attrs["n_seeds"] = len(sc)
    else:
        fr = _seed_frames(s, h, scope, K)
        if any(len(f) != len(fr[0]) or not (f["date"].values == fr[0]["date"].values).all() or not (f["ticker"].values == fr[0]["ticker"].values).all() for f in fr):
            raise SpecMismatch(f"{s.sid} h={h}: зёрна с разными ключами")
        out = fr[0][["date", "ticker", "rv", "tp"]].assign(lf=np.log(np.vstack([f["f"].to_numpy(float) for f in fr])).mean(axis=0), lc=0.0)
        out.attrs["n_seeds"] = len(fr)
    out = out[out["tp"] <= (DEV_END if scope == "dev" else pd.Timestamp("2026-02-27"))].reset_index(drop=True)
    if scope == "dev" and (out["tp"].max() > DEV_END or out["date"].max() > DEV_END):
        raise SpecMismatch(f"{s.sid} h={h}: строки за границей dev")
    return out


def frame(h: int, scope: str = "dev") -> pd.DataFrame:
    """Кадр C7: ключи, t⁺ и факт ядра и обоих каналов обязаны совпасть; y > 0."""
    K = keys(END[scope], (h,))
    core = CORE[h]
    check_core(core, live_versions(h))
    for s in (core, CHAN[h]["X"], CHAN[h]["L"]):
        verify(s, live_versions(h))
    rd = {"K": read_series(core, h, scope, K), "X": read_series(CHAN[h]["X"], h, scope, K), "L": read_series(CHAN[h]["L"], h, scope, K)}
    b = rd["K"]
    for r in ("X", "L"):
        d = rd[r]
        if len(d) != len(b) or not (d["date"].values == b["date"].values).all() or not (d["ticker"].values == b["ticker"].values).all() \
                or not (d["tp"].values == b["tp"].values).all() or not np.allclose(d["rv"], b["rv"], rtol=1e-9, atol=0):
            raise SpecMismatch(f"h={h} канал {r}: ключи, t⁺ или факт не совпали с ядром")
    out = b[["date", "ticker", "tp"]].assign(y=b["rv"].to_numpy(float), lk=b["lf"].to_numpy(float), lc=b["lc"].to_numpy(float),
                                             lx=rd["X"]["lf"].to_numpy(float), ll=rd["L"]["lf"].to_numpy(float))
    out["ell"] = 0.5 * (out["lx"] + out["ll"]) - out["lk"]
    out = out[out["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    out.attrs = {"h": h, "scope": scope, "n_seeds": {r: rd[r].attrs["n_seeds"] for r in rd}}
    return out


def month_starts(dates) -> pd.DatetimeIndex:
    """Первый торговый день D каждого календарного месяца (по датам кадра)."""
    s = pd.Series(pd.DatetimeIndex(sorted(set(pd.to_datetime(dates)))))
    return pd.DatetimeIndex(s.groupby([s.dt.year, s.dt.month]).min().to_numpy())


def closed(fr: pd.DataFrame, D: pd.Timestamp) -> pd.DataFrame:
    """Закрытые пары пула месяца с первым торговым днём D: t⁺ < D (строго; «закрыто + 1» запрещено)."""
    return fr[fr["tp"] < D]


def pool_table(fr: pd.DataFrame, min_pool: int = MIN_POOL) -> pd.DataFrame:
    """По месяцам: D, число закрытых пар и закрытых дат (различных d) пула, строка активна при ≥ `min_pool` датах."""
    rows = []
    for D in month_starts(fr["date"]):
        c = closed(fr, D)
        rows.append({"D": D, "n_pairs": len(c), "n_dates": int(c["date"].nunique()), "active": bool(c["date"].nunique() >= min_pool)})
    return pd.DataFrame(rows)
